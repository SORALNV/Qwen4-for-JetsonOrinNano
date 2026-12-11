#pragma once

#include "mini_json.hpp"
#include "tokenizer.hpp"

#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cctype>
#include <cstdio>

namespace orin {

// ============================================================================
// Exact Qwen4 Chat Template Renderer + Streaming <think> / <tool_call> Parser
// Matches Qwen4-35B-A3B GGUF tokenizer.chat_template verbatim, with anti-injection
// (template control tokens emitted by ID; message text encoded with allow_special=false).
// ============================================================================

struct RenderedPrompt {
    std::vector<int32_t> tokens;
    int                  sys_prefix_len = -1; // token boundary after initial system+tools block(s)
    std::string          effort;              // resolved: "off" | "low" | "high" | "xhigh"
};

struct Qwen4SpecialIds {
    int32_t im_start   = 248045;
    int32_t im_end     = 248046;
    int32_t endoftext  = 248044;
    int32_t think_open = 248068;
    int32_t think_close = 248069;
    int32_t tc_open    = 248058;
    int32_t tc_close   = 248059;

    void resolve(const BpeTokenizer& tok) {
        auto lookup = [&](const char* s, int32_t def) {
            int32_t id = tok.find_token(s);
            return (id >= 0) ? id : def;
        };
        im_start    = lookup("<|im_start|>",  im_start);
        im_end      = lookup("<|im_end|>",    im_end);
        endoftext   = lookup("<|endoftext|>", endoftext);
        think_open  = lookup("<think>",       think_open);
        think_close = lookup("</think>",      think_close);
        tc_open     = lookup("<tool_call>",   tc_open);
        tc_close    = lookup("</tool_call>",  tc_close);
    }
};

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

inline std::string extract_openai_content_text(const Json* content) {
    if (!content || content->is_null()) return "";
    if (content->is_string()) return content->sval;
    if (content->is_array()) {
        std::string out;
        for (const auto& item : content->arr) {
            if (item.is_string()) {
                out.append(item.sval);
            } else if (item.is_object()) {
                const Json* t = item.get("type");
                if (!t || t->is_null() || (t->is_string() && t->sval == "text")) {
                    const Json* txt = item.get("text");
                    if (txt && txt->is_string()) out.append(txt->sval);
                }
            }
        }
        return out;
    }
    return content->dump();
}

inline std::string resolve_qwen4_effort(const Json& req, const std::string& default_effort) {
    std::string effort = default_effort;
    // Check chat_template_kwargs.enable_thinking / top-level enable_thinking / reasoning_effort / reasoning.effort
    bool has_enable = false;
    bool enable_thinking = true;
    if (const Json* et = req.get("enable_thinking"); et && et->is_bool()) {
        has_enable = true;
        enable_thinking = et->bval;
    }
    if (const Json* ctk = req.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const Json* et = ctk->get("enable_thinking"); et && et->is_bool()) {
            has_enable = true;
            enable_thinking = et->bval;
        }
        if (const Json* re = ctk->get("reasoning_effort"); re && re->is_string()) {
            effort = re->sval;
        }
    }
    if (const Json* re = req.get("reasoning_effort"); re && re->is_string()) {
        effort = re->sval;
    } else if (const Json* r = req.get("reasoning"); r && r->is_object()) {
        if (const Json* re2 = r->get("effort"); re2 && re2->is_string()) {
            effort = re2->sval;
        }
    }

    // Normalize OpenAI/Pi effort levels onto Qwen4's supported set: off | low | high | xhigh
    if (effort == "none" || effort == "off") effort = "off";
    else if (effort == "minimal" || effort == "low" || effort == "medium") effort = "low";
    else if (effort == "high") effort = "high";
    else if (effort == "xhigh" || effort == "max") effort = "xhigh";
    else effort = default_effort;

    if (has_enable && !enable_thinking) effort = "off";
    return effort;
}

inline std::string render_tools_block(const Json& tools) {
    std::string s = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& tool : tools.arr) {
        if (!tool.is_object()) continue;
        const Json* t = tool.get("type");
        const Json* fn = tool.get("function");
        if (t && t->is_string() && t->sval == "function" && fn) {
            s.append(tool.dump());
        } else if (fn) {
            Json wrap = Json::make_object();
            wrap.set("type", Json::make_string("function"));
            wrap.set("function", *fn);
            s.append(wrap.dump());
        } else {
            Json wrap = Json::make_object();
            wrap.set("type", Json::make_string("function"));
            wrap.set("function", tool);
            s.append(wrap.dump());
        }
        s.push_back('\n');
    }
    s.append("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
             "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
             "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return s;
}

// Canonical replay key for an assistant turn (reasoning, content, tool_calls)
// so exact generated token IDs are spliced back on Turn 2+ for 100% live KV/SSM prefix hits!
inline std::string make_assistant_replay_key(
    const std::string& effort,
    const std::string& reasoning_trimmed,
    const std::string& content_trimmed,
    const std::vector<std::pair<std::string, std::string>>& tc_name_args)
{
    std::string k = effort;
    k.push_back('\x1f');
    k.append(reasoning_trimmed);
    k.push_back('\x1f');
    k.append(content_trimmed);
    for (const auto& kv : tc_name_args) {
        k.push_back('\x1e');
        k.append(kv.first);
        k.push_back('=');
        k.append(kv.second);
    }
    return k;
}

inline RenderedPrompt render_qwen4_chat_prompt(
    const BpeTokenizer& tok,
    const Qwen4SpecialIds& sp,
    const Json& req,
    const std::string& default_effort,
    const std::unordered_map<std::string, std::vector<int32_t>>* assistant_tok_cache = nullptr)
{
    RenderedPrompt res;
    res.effort = resolve_qwen4_effort(req, default_effort);

    bool preserve_thinking = true;
    if (const Json* ctk = req.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const Json* pt = ctk->get("preserve_thinking"); pt && pt->is_bool()) {
            preserve_thinking = pt->bval;
        }
    }

    auto push_text = [&](const std::string& txt) {
        if (txt.empty()) return;
        auto ids = tok.encode(txt, false /* anti-injection: never parse special tokens in text! */);
        res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
    };
    auto push_sp = [&](int32_t id) {
        res.tokens.push_back(id);
    };

    // 1. Always emit Qwen4 system header (+ # Tools if present)
    push_sp(sp.im_start);
    push_text("system\nReasoning effort is set to " + res.effort + ".");
    const Json* tools = req.get("tools");
    if (tools && tools->is_array() && !tools->arr.empty()) {
        push_text("\n\n" + render_tools_block(*tools));
    }
    push_sp(sp.im_end);
    push_text("\n");

    // 2. Collect and reorder contiguous tool-result runs by preceding assistant's tool_calls[].id
    std::vector<const Json*> ordered_msgs;
    if (const Json* msgs = req.get("messages"); msgs && msgs->is_array()) {
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; const Json* msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;

        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
            }
            for (const auto& it : pending) ordered_msgs.push_back(it.msg);
            pending.clear();
            unresolved = false;
        };

        for (const auto& m : msgs->arr) {
            if (!m.is_object()) continue;
            const Json* r = m.get("role");
            std::string role = (r && r->is_string()) ? r->sval : "";
            if (role != "tool") {
                flush_pending();
                if (role == "assistant") {
                    call_ids.clear();
                    if (const Json* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                        for (const auto& tc : tcs->arr) {
                            if (const Json* id = tc.get("id"); id && id->is_string()) {
                                call_ids.push_back(id->sval);
                            }
                        }
                    }
                }
                ordered_msgs.push_back(&m);
            } else {
                const Json* cid = m.get("tool_call_id");
                int match_pos = -1;
                if (cid && cid->is_string()) {
                    for (size_t k = 0; k < call_ids.size(); ++k) {
                        if (call_ids[k] == cid->sval) { match_pos = (int)k; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, &m});
            }
        }
        flush_pending();
    }

    int last_user = -1;
    if (!preserve_thinking) {
        for (size_t i = 0; i < ordered_msgs.size(); ++i) {
            const Json* r = ordered_msgs[i]->get("role");
            if (r && r->is_string() && r->sval == "user") last_user = (int)i;
        }
    }

    // Track end of leading system/developer messages so we snapshot Pi's full system prompt + tools!
    bool seen_non_system = false;
    res.sys_prefix_len = (int)res.tokens.size();

    for (size_t idx = 0; idx < ordered_msgs.size(); ++idx) {
        const Json& m = *ordered_msgs[idx];
        const Json* r = m.get("role");
        std::string role = (r && r->is_string()) ? r->sval : "user";
        if (role == "developer") role = "system";

        if (role == "system" || role == "user") {
            if (role != "system" && !seen_non_system) {
                res.sys_prefix_len = (int)res.tokens.size();
                seen_non_system = true;
            }
            push_sp(sp.im_start);
            push_text(role + "\n" + extract_openai_content_text(m.get("content")));
            push_sp(sp.im_end);
            push_text("\n");
            if (role == "system" && !seen_non_system) {
                res.sys_prefix_len = (int)res.tokens.size();
            }
        } else if (role == "assistant") {
            if (!seen_non_system) { res.sys_prefix_len = (int)res.tokens.size(); seen_non_system = true; }
            std::string reasoning;
            if (preserve_thinking || (int)idx >= last_user) {
                if (const Json* rc = m.get("reasoning_content"); rc && !rc->is_null()) {
                    reasoning = trim_ws(extract_openai_content_text(rc));
                } else if (const Json* rc2 = m.get("reasoning"); rc2 && !rc2->is_null()) {
                    reasoning = trim_ws(extract_openai_content_text(rc2));
                }
            }
            std::string content = trim_ws(extract_openai_content_text(m.get("content")));

            // Collect normalized tool_calls for both cache lookup and fallback rendering
            struct NormTc { std::string name; Json args_obj; bool has_obj = false; std::string args_canon; };
            std::vector<NormTc> norm_tcs;
            std::vector<std::pair<std::string, std::string>> tc_key_pairs;
            if (const Json* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->arr) {
                    if (!tc.is_object()) continue;
                    NormTc ntc;
                    const Json* fn = tc.get("function");
                    const Json* args_node = nullptr;
                    if (fn && fn->is_object()) {
                        if (const Json* n = fn->get("name"); n && n->is_string()) ntc.name = n->sval;
                        args_node = fn->get("arguments");
                    } else {
                        if (const Json* n = tc.get("name"); n && n->is_string()) ntc.name = n->sval;
                        args_node = tc.get("arguments");
                    }
                    if (args_node && args_node->is_object()) {
                        ntc.args_obj = *args_node;
                        ntc.has_obj = true;
                        ntc.args_canon = ntc.args_obj.dump();
                    } else if (args_node && args_node->is_string() && !args_node->sval.empty()) {
                        if (Json::parse(args_node->sval, ntc.args_obj) && ntc.args_obj.is_object()) {
                            ntc.has_obj = true;
                            ntc.args_canon = ntc.args_obj.dump();
                        } else {
                            ntc.args_canon = args_node->sval;
                        }
                    } else {
                        ntc.args_canon = "{}";
                    }
                    tc_key_pairs.emplace_back(ntc.name, ntc.args_canon);
                    norm_tcs.push_back(std::move(ntc));
                }
            }

            push_sp(sp.im_start);
            push_text("assistant\n");
            push_sp(sp.think_open);
            if (res.effort == "off" && reasoning.empty()) {
                push_sp(sp.think_close);
            }

            // If we generated this exact assistant turn earlier, splice its exact original token IDs!
            bool replayed_exact = false;
            if (assistant_tok_cache) {
                std::string rkey = make_assistant_replay_key(res.effort, reasoning, content, tc_key_pairs);
                auto it = assistant_tok_cache->find(rkey);
                if (it != assistant_tok_cache->end()) {
                    res.tokens.insert(res.tokens.end(), it->second.begin(), it->second.end());
                    replayed_exact = true;
                }
            }

            if (!replayed_exact) {
                if (!(res.effort == "off" && reasoning.empty())) {
                    if (!reasoning.empty()) push_text(reasoning);
                    push_sp(sp.think_close);
                }
                if (!content.empty()) push_text(content);
                for (const auto& ntc : norm_tcs) {
                    push_sp(sp.tc_open);
                    push_text("\n<function=" + ntc.name + ">\n");
                    if (ntc.has_obj) {
                        for (const auto& kv : ntc.args_obj.obj) {
                            push_text("<parameter=" + kv.first + ">\n");
                            if (kv.second.is_string()) push_text(kv.second.sval);
                            else push_text(kv.second.dump());
                            push_text("\n</parameter>\n");
                        }
                    }
                    push_text("</function>\n");
                    push_sp(sp.tc_close);
                }
            }
            push_sp(sp.im_end);
            push_text("\n");
        } else if (role == "tool") {
            if (!seen_non_system) { res.sys_prefix_len = (int)res.tokens.size(); seen_non_system = true; }
            push_sp(sp.im_start);
            push_text("tool\n" + extract_openai_content_text(m.get("content")) + "\n");
            push_sp(sp.im_end);
            push_text("\n");
        }
    }

    // 3. Generation prompt
    push_sp(sp.im_start);
    push_text("assistant\n");
    push_sp(sp.think_open);
    if (res.effort == "off") {
        push_sp(sp.think_close);
    }
    return res;
}

// ============================================================================
// Tool Schema Lookup + Qwen4 <tool_call> XML Parser + Streaming UTF-8 Splitter
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // valid JSON object string
};

struct StreamDeltaEvent {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ParsedToolCall> tool_calls;
};

class Qwen4StreamParser {
public:
    enum State { IN_THINK, IN_CONTENT, IN_TOOL_CALL };

    State state = IN_THINK;
    const Json* tools_schema = nullptr; // optional OpenAI tools[] for schema-aware type coercion
    uint64_t req_id = 0;
    int next_call_seq = 0;

    // Buffers for incomplete UTF-8 bytes & partial tag detection
    std::string utf8_pending;
    std::string tag_buf;
    std::string tc_accum;

    void reset(const std::string& effort, const Json* tools, uint64_t request_id = 0) {
        state = (effort == "off") ? IN_CONTENT : IN_THINK;
        tools_schema = tools;
        req_id = request_id;
        next_call_seq = 0;
        utf8_pending.clear();
        tag_buf.clear();
        tc_accum.clear();
    }

    // Feed raw decoded bytes for one generated token (or special token ID directly)
    StreamDeltaEvent feed_token(int32_t tok_id, const std::string& piece, const Qwen4SpecialIds& sp) {
        StreamDeltaEvent ev;

        // Direct special token transitions (fast & exact!)
        if (tok_id == sp.think_close) {
            flush_utf8(ev);
            flush_tag_buf_as_current(ev);
            if (state == IN_THINK) state = IN_CONTENT;
            return ev;
        }
        if (tok_id == sp.think_open) {
            return ev;
        }
        if (tok_id == sp.tc_open) {
            flush_utf8(ev);
            flush_tag_buf_as_current(ev);
            state = IN_TOOL_CALL;
            tc_accum.clear();
            return ev;
        }
        if (tok_id == sp.tc_close) {
            flush_utf8(ev);
            if (state == IN_TOOL_CALL) {
                emit_parsed_tool_call(tc_accum, ev);
                tc_accum.clear();
                state = IN_CONTENT;
            }
            return ev;
        }

        // Accumulate bytes and extract only complete valid UTF-8 sequences
        utf8_pending.append(piece);
        std::string valid = take_complete_utf8(utf8_pending);
        if (!valid.empty()) {
            process_text(valid, ev);
        }
        return ev;
    }

    StreamDeltaEvent finish() {
        StreamDeltaEvent ev;
        flush_utf8(ev);
        if (state == IN_TOOL_CALL) {
            if (!tc_accum.empty()) {
                // Attempt parse if model hit max_tokens right after </function>
                if (tc_accum.find("</function>") != std::string::npos) {
                    emit_parsed_tool_call(tc_accum, ev);
                } else {
                    ev.content_delta.append("<tool_call>" + tc_accum);
                }
                tc_accum.clear();
            }
            state = IN_CONTENT;
        } else {
            flush_tag_buf_as_current(ev);
        }
        return ev;
    }

private:
    static std::string take_complete_utf8(std::string& buf) {
        size_t n = buf.size();
        if (n == 0) return "";
        // Inspect trailing 1..3 bytes for an incomplete multibyte UTF-8 lead sequence
        size_t valid_end = n;
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            unsigned char c = (unsigned char)buf[n - back];
            if ((c & 0x80) == 0) {
                break; // ASCII byte -> everything up to here is complete
            }
            if ((c & 0xC0) == 0xC0) {
                size_t expected = ((c & 0xE0) == 0xC0) ? 2 :
                                  ((c & 0xF0) == 0xE0) ? 3 :
                                  ((c & 0xF8) == 0xF0) ? 4 : 1;
                if (back < expected) {
                    valid_end = n - back;
                }
                break;
            }
        }
        std::string out = buf.substr(0, valid_end);
        buf.erase(0, valid_end);
        return out;
    }

    void flush_utf8(StreamDeltaEvent& ev) {
        if (!utf8_pending.empty()) {
            std::string rem;
            rem.swap(utf8_pending);
            process_text(rem, ev);
        }
    }

    void flush_tag_buf_as_current(StreamDeltaEvent& ev) {
        if (tag_buf.empty()) return;
        if (state == IN_THINK) ev.reasoning_delta.append(tag_buf);
        else if (state == IN_CONTENT) ev.content_delta.append(tag_buf);
        else tc_accum.append(tag_buf);
        tag_buf.clear();
    }

    // Check if `s` ends with a strict non-empty prefix of `tag`, returning that suffix length
    static size_t partial_suffix_len(const std::string& s, const std::string& tag) {
        size_t max_k = std::min(s.size(), tag.size() - 1);
        for (size_t k = max_k; k >= 1; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        }
        return 0;
    }

    void process_text(const std::string& chunk, StreamDeltaEvent& ev) {
        tag_buf.append(chunk);
        while (!tag_buf.empty()) {
            if (state == IN_THINK) {
                static const std::string kEndThink = "</think>";
                size_t p = tag_buf.find(kEndThink);
                if (p != std::string::npos) {
                    if (p > 0) ev.reasoning_delta.append(tag_buf, 0, p);
                    tag_buf.erase(0, p + kEndThink.size());
                    state = IN_CONTENT;
                    continue;
                }
                size_t keep = partial_suffix_len(tag_buf, kEndThink);
                if (tag_buf.size() > keep) {
                    ev.reasoning_delta.append(tag_buf, 0, tag_buf.size() - keep);
                    tag_buf.erase(0, tag_buf.size() - keep);
                }
                break;
            } else if (state == IN_CONTENT) {
                static const std::string kStartTc = "<tool_call>";
                size_t p = tag_buf.find(kStartTc);
                if (p != std::string::npos) {
                    if (p > 0) ev.content_delta.append(tag_buf, 0, p);
                    tag_buf.erase(0, p + kStartTc.size());
                    state = IN_TOOL_CALL;
                    tc_accum.clear();
                    continue;
                }
                size_t keep = partial_suffix_len(tag_buf, kStartTc);
                if (tag_buf.size() > keep) {
                    ev.content_delta.append(tag_buf, 0, tag_buf.size() - keep);
                    tag_buf.erase(0, tag_buf.size() - keep);
                }
                break;
            } else { // IN_TOOL_CALL
                static const std::string kEndTc = "</tool_call>";
                size_t p = tag_buf.find(kEndTc);
                if (p != std::string::npos) {
                    tc_accum.append(tag_buf, 0, p);
                    tag_buf.erase(0, p + kEndTc.size());
                    emit_parsed_tool_call(tc_accum, ev);
                    tc_accum.clear();
                    state = IN_CONTENT;
                    continue;
                }
                size_t keep = partial_suffix_len(tag_buf, kEndTc);
                if (tag_buf.size() > keep) {
                    tc_accum.append(tag_buf, 0, tag_buf.size() - keep);
                    tag_buf.erase(0, tag_buf.size() - keep);
                }
                break;
            }
        }
    }

    // Lookup JSON schema expected type for (tool_name, param_name)
    std::string find_param_schema_type(const std::string& tool_name, const std::string& param_name) const {
        if (!tools_schema || !tools_schema->is_array()) return "";
        for (const auto& t : tools_schema->arr) {
            const Json* fn = t.get("function");
            if (!fn) fn = &t;
            const Json* n = fn->get("name");
            if (!n || !n->is_string() || n->sval != tool_name) continue;
            const Json* params = fn->get("parameters");
            if (!params) continue;
            const Json* props = params->get("properties");
            if (!props) continue;
            const Json* prop = props->get(param_name);
            if (!prop) continue;
            const Json* ty = prop->get("type");
            if (ty && ty->is_string()) return ty->sval;
        }
        return "";
    }

    Json coerce_param_value(const std::string& tool_name, const std::string& param_name, const std::string& raw) const {
        std::string stype = find_param_schema_type(tool_name, param_name);
        if (stype == "string") {
            return Json::make_string(raw);
        }
        std::string trimmed = trim_ws(raw);
        if (stype == "integer" || stype == "number") {
            Json parsed;
            if (Json::parse(trimmed, parsed) && parsed.is_number()) return parsed;
            return Json::make_string(raw);
        }
        if (stype == "boolean") {
            if (trimmed == "true")  return Json::make_bool(true);
            if (trimmed == "false") return Json::make_bool(false);
            return Json::make_string(raw);
        }
        if (stype == "array" || stype == "object") {
            Json parsed;
            if (Json::parse(trimmed, parsed) && (parsed.is_array() || parsed.is_object())) return parsed;
            return Json::make_string(raw);
        }
        // Unknown schema type: parse obvious JSON containers/booleans/null, keep text as string
        if (trimmed == "true")  return Json::make_bool(true);
        if (trimmed == "false") return Json::make_bool(false);
        if (trimmed == "null")  return Json::make_null();
        if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
            Json parsed;
            if (Json::parse(trimmed, parsed)) return parsed;
        }
        return Json::make_string(raw);
    }

    void emit_parsed_tool_call(const std::string& body, StreamDeltaEvent& ev) {
        std::string fn_name;
        Json args = Json::make_object();

        size_t fn_pos = body.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_gt = body.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                fn_name = trim_ws(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
                size_t fn_end = body.find("</function>", fn_gt + 1);
                if (fn_end == std::string::npos) fn_end = body.size();

                size_t cur = fn_gt + 1;
                while (cur < fn_end) {
                    size_t p_open = body.find("<parameter=", cur);
                    if (p_open == std::string::npos || p_open >= fn_end) break;
                    size_t p_gt = body.find('>', p_open + 11);
                    if (p_gt == std::string::npos || p_gt >= fn_end) break;
                    std::string pname = trim_ws(body.substr(p_open + 11, p_gt - (p_open + 11)));
                    size_t v_start = p_gt + 1;
                    // Strip exactly ONE leading newline after <parameter=NAME> per Qwen4 template!
                    if (v_start < fn_end && body[v_start] == '\r') v_start++;
                    if (v_start < fn_end && body[v_start] == '\n') v_start++;

                    size_t p_close = body.find("</parameter>", v_start);
                    if (p_close == std::string::npos || p_close > fn_end) p_close = fn_end;
                    size_t v_end = p_close;
                    // Strip exactly ONE trailing newline before </parameter> per Qwen4 template!
                    if (v_end > v_start && body[v_end - 1] == '\n') v_end--;
                    if (v_end > v_start && body[v_end - 1] == '\r') v_end--;

                    std::string raw_val = body.substr(v_start, v_end - v_start);
                    args.set(pname, coerce_param_value(fn_name, pname, raw_val));
                    cur = (p_close < fn_end) ? (p_close + 12) : fn_end;
                }
            }
        } else {
            // Fallback: JSON {"name": "...", "arguments": {...}} inside <tool_call>...</tool_call>
            Json j;
            if (Json::parse(trim_ws(body), j) && j.is_object()) {
                if (const Json* n = j.get("name"); n && n->is_string()) fn_name = n->sval;
                if (const Json* a = j.get("arguments"); a && a->is_object()) args = *a;
            }
        }

        if (fn_name.empty()) {
            // Couldn't parse -> emit raw text so nothing is silently lost
            ev.content_delta.append("<tool_call>" + body + "</tool_call>");
            return;
        }

        char idbuf[48];
        snprintf(idbuf, sizeof(idbuf), "call_orin_%llu_%d", (unsigned long long)req_id, ++next_call_seq);
        ParsedToolCall tc;
        tc.id = idbuf;
        tc.name = fn_name;
        tc.arguments_json = args.dump();
        ev.tool_calls.push_back(std::move(tc));
    }
};

} // namespace orin
