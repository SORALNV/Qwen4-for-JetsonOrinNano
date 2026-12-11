// ============================================================================
// orin-server — Standalone OpenAI-Compatible HTTP/SSE Server for orin-qwen4
//
// Zero external dependencies (POSIX sockets + mini_json.hpp + qwen4_chat.hpp).
// Designed for Pi coding agent (@earendil-works/pi-coding-agent) running
// directly on Jetson Orin Nano Super 8GB:
//   - GET  /health
//   - GET  /v1/models
//   - POST /v1/chat/completions (SSE stream:true & non-streaming stream:false)
//   - Exact Qwen4 chat template + anti-injection tokenization
//   - Streaming <think> -> reasoning_content & <tool_call> -> tool_calls JSON
//   - 16K context + Batched Prefill (B=512) + Live Prefix Reuse & Snapshots
// ============================================================================

#include "engine.cu"
#include "mini_json.hpp"
#include "qwen4_chat.hpp"

#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <signal.h>
#include <unistd.h>
#include <errno.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

using namespace orin;

static std::atomic<bool> g_stop_server{false};

// Snapshot of the last completed request's timing/usage, served by GET /metrics.
struct LastReqMetrics {
    std::mutex mu;
    uint64_t req_id = 0;
    int prompt_tokens = 0, cached_tokens = 0, new_prefill = 0;
    int gen_tokens = 0;
    double ttft_ms = 0, pp_sec = 0, pp_tps = 0, gen_sec = 0, gen_tps = 0, cache_hit_pct = 0;
    int ctx_max = 0, ctx_used = 0, gpu_slots = 0;
    int64_t ts_ms = 0;
};
static LastReqMetrics g_last_metrics;

static void handle_sigint(int) {
    g_stop_server.store(true);
}

// ============================================================================
// Socket I/O Helpers
// ============================================================================
static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t rn = raw.find("\r\n", pos);
        if (rn == std::string::npos) return false;
        std::string sz_str = raw.substr(pos, rn - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str.resize(semi);
        size_t chunk_sz = (size_t)strtoull(sz_str.c_str(), nullptr, 16);
        pos = rn + 2;
        if (chunk_sz == 0) return true;
        if (pos + chunk_sz + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
    return false;
}

static bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 64 * 1024 && header_end == std::string::npos) return false;
    }

    std::string hdr = buf.substr(0, header_end);
    size_t first_rn = hdr.find("\r\n");
    std::string req_line = (first_rn == std::string::npos) ? hdr : hdr.substr(0, first_rn);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);

    size_t content_length = 0;
    bool is_chunked = false;
    size_t pos = (first_rn == std::string::npos) ? hdr.size() : first_rn + 2;
    while (pos < hdr.size()) {
        size_t rn = hdr.find("\r\n", pos);
        std::string line = (rn == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, rn - pos);
        pos = (rn == std::string::npos) ? hdr.size() : rn + 2;
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = to_lower_ascii(trim_ws(line.substr(0, col)));
        std::string v = trim_ws(line.substr(col + 1));
        if (k == "content-length") {
            content_length = (size_t)strtoull(v.c_str(), nullptr, 10);
        } else if (k == "transfer-encoding" && to_lower_ascii(v).find("chunked") != std::string::npos) {
            is_chunked = true;
        }
    }

    std::string body_raw = buf.substr(header_end + 4);
    if (is_chunked) {
        while (body_raw.find("0\r\n\r\n") == std::string::npos) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body_raw.append(tmp, (size_t)n);
            if (body_raw.size() > 16 * 1024 * 1024) return false;
        }
        if (!decode_chunked_body(body_raw, req.body)) req.body = body_raw;
    } else {
        if (content_length > 16 * 1024 * 1024) return false;
        while (body_raw.size() < content_length) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) break;
            body_raw.append(tmp, (size_t)n);
        }
        req.body = body_raw.substr(0, content_length);
    }
    return true;
}

static void send_json_response(int fd, int status, const char* status_text, const std::string& json_body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, json_body.size());
    send_all(fd, hdr, (size_t)n);
    send_all(fd, json_body.data(), json_body.size());
}

static void send_error_json(int fd, int status, const char* status_text, const std::string& msg) {
    Json err = Json::make_object();
    Json inner = Json::make_object();
    inner.set("message", Json::make_string(msg));
    inner.set("type", Json::make_string("invalid_request_error"));
    err.set("error", std::move(inner));
    send_json_response(fd, status, status_text, err.dump());
}

static bool send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, strlen(hdr));
}

static bool send_sse_data(int fd, const std::string& json_line) {
    std::string frame = "data: " + json_line + "\n\n";
    return send_str(fd, frame);
}

// ============================================================================
// Server Configuration & Chat Completions Handler
// ============================================================================
struct ServerConfig {
    std::string model_prefix;
    std::string model_id       = "qwen4-35b-q4";
    std::string host           = "127.0.0.1";
    int         port           = 8082;
    int         max_ctx        = 16384;
    int         max_slots      = 0;
    int         reserve_mb     = 1150;
    std::string default_effort = "low";
    float       default_temp   = 0.6f;
    int         default_top_k  = 20;
    float       default_top_p  = 0.95f;
    int         default_max_tokens = 4096;
    bool        verbose        = true;
};

static std::mutex g_engine_mtx;
static uint64_t   g_req_counter = 0;
static std::unordered_map<std::string, std::vector<int32_t>> g_assistant_tok_cache;

static Json make_usage_json(int prompt_tokens, int cached_tokens, int completion_tokens) {
    Json u = Json::make_object();
    u.set("prompt_tokens", Json::make_int(prompt_tokens));
    u.set("completion_tokens", Json::make_int(completion_tokens));
    u.set("total_tokens", Json::make_int(prompt_tokens + completion_tokens));
    Json details = Json::make_object();
    details.set("cached_tokens", Json::make_int(cached_tokens));
    u.set("prompt_tokens_details", std::move(details));
    return u;
}

static void handle_chat_completions(
    int client_fd,
    const HttpRequest& http_req,
    OrinEngine& eng,
    const Qwen4SpecialIds& sp,
    const ServerConfig& cfg)
{
    const auto t_req0 = std::chrono::steady_clock::now();
    Json req;
    if (!Json::parse(http_req.body, req) || !req.is_object()) {
        send_error_json(client_fd, 400, "Bad Request", "Invalid JSON body");
        return;
    }

    const Json* msgs = req.get("messages");
    if (!msgs || !msgs->is_array()) {
        send_error_json(client_fd, 400, "Bad Request", "Missing 'messages' array");
        return;
    }

    bool  stream = false;
    if (const Json* s = req.get("stream"); s && s->is_bool()) stream = s->bval;

    float temp  = cfg.default_temp;
    int   top_k = cfg.default_top_k;
    float top_p = cfg.default_top_p;
    if (const Json* t = req.get("temperature"); t && t->is_number()) temp = (float)t->as_double(temp);
    if (const Json* k = req.get("top_k"); k && k->is_number()) top_k = (int)k->as_int(top_k);
    if (const Json* p = req.get("top_p"); p && p->is_number()) top_p = (float)p->as_double(top_p);

    int max_tokens = cfg.default_max_tokens;
    if (const Json* mt = req.get("max_completion_tokens"); mt && mt->is_number()) max_tokens = (int)mt->as_int(max_tokens);
    else if (const Json* mt2 = req.get("max_tokens"); mt2 && mt2->is_number()) max_tokens = (int)mt2->as_int(max_tokens);
    if (max_tokens <= 0) max_tokens = cfg.default_max_tokens;

    std::string req_model = cfg.model_id;
    if (const Json* m = req.get("model"); m && m->is_string() && !m->sval.empty()) req_model = m->sval;

    // Optional stop sequences
    std::vector<std::string> stop_seqs;
    if (const Json* st = req.get("stop")) {
        if (st->is_string() && !st->sval.empty()) stop_seqs.push_back(st->sval);
        else if (st->is_array()) {
            for (const auto& item : st->arr) {
                if (item.is_string() && !item.sval.empty()) stop_seqs.push_back(item.sval);
            }
        }
    }

    // Serialize inference across requests (single Orin GPU)
    std::lock_guard<std::mutex> lock(g_engine_mtx);

    uint64_t req_id_num = ++g_req_counter;
    int64_t  created_ts = (int64_t)std::time(nullptr);
    char comp_id[64];
    snprintf(comp_id, sizeof(comp_id), "chatcmpl-orin-%llu", (unsigned long long)req_id_num);

    // 1. Render Qwen4 chat prompt + anti-injection tokenize (replaying exact prior assistant tokens!)
    RenderedPrompt prompt = render_qwen4_chat_prompt(eng.tokenizer, sp, req, cfg.default_effort, &g_assistant_tok_cache);
    int n_prompt = (int)prompt.tokens.size();
    if (n_prompt <= 0) {
        send_error_json(client_fd, 400, "Bad Request", "Empty prompt after templating");
        return;
    }
    if (n_prompt >= eng.max_ctx_ - 8) {
        char ebuf[160];
        snprintf(ebuf, sizeof(ebuf), "Prompt length (%d tokens) exceeds server context window (%d)", n_prompt, eng.max_ctx_);
        send_error_json(client_fd, 400, "Bad Request", ebuf);
        return;
    }
    int max_gen = std::min(max_tokens, eng.max_ctx_ - n_prompt - 1);
    if (max_gen < 1) max_gen = 1;

    // 2. Prefix state reuse (live history OR recurrent snapshot)
    int cached_prefix = eng.prepare_prefix(prompt.tokens);
    int n_new_prefill = n_prompt - cached_prefix;
    if (cfg.verbose) {
        fprintf(stderr, "[req #%llu START] effort=%s prompt=%d (cached=%d, new=%d, sys_snap_pos=%d, max_gen=%d)\n",
                (unsigned long long)req_id_num, prompt.effort.c_str(),
                n_prompt, cached_prefix, n_new_prefill, prompt.sys_prefix_len, max_gen);
        fflush(stderr);
    }

    auto t_pp0 = std::chrono::steady_clock::now();
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL ^ (req_id_num * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)created_ts << 16);
    if (const Json* seed = req.get("seed"); seed && seed->is_number()) {
        rng_state = (uint64_t)seed->as_int() ^ 0x9E3779B97F4A7C15ULL;
        if (rng_state == 0) rng_state = 1;
    }

    // Start SSE headers immediately so client doesn't time out during cold prefill!
    if (stream) {
        if (!send_sse_headers(client_fd)) return;
        // Send an initial role chunk right away (keeps HTTP connection warm during prefill)
        Json init_chunk = Json::make_object();
        init_chunk.set("id", Json::make_string(comp_id));
        init_chunk.set("object", Json::make_string("chat.completion.chunk"));
        init_chunk.set("created", Json::make_int(created_ts));
        init_chunk.set("model", Json::make_string(req_model));
        Json choices = Json::make_array();
        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        Json delta = Json::make_object();
        delta.set("role", Json::make_string("assistant"));
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", Json::make_null());
        choices.push(std::move(ch));
        init_chunk.set("choices", std::move(choices));
        if (!send_sse_data(client_fd, init_chunk.dump())) return;
    }

    // 3. Batched prefill for all uncached suffix tokens
    bool greedy = (temp <= 0.0f);
    int32_t next_tok = eng.prefill_tokens(
        prompt.tokens.data() + cached_prefix,
        n_new_prefill,
        true /* compute logits on last prompt token */,
        greedy,
        prompt.sys_prefix_len);
    if (!greedy) {
        next_tok = eng.sample_logits(temp, top_k, top_p, rng_state);
    }
    // Save rolling turn snapshot right after prefill (only ~1.5 ms, protects retries / template diffs!)
    eng.save_snapshot(eng.turn_snap_);
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

    // 4. Decode loop with streaming <think> & <tool_call> parser
    Qwen4StreamParser parser;
    parser.reset(prompt.effort, req.get("tools"), req_id_num);

    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> all_tool_calls;
    std::vector<int32_t> generated_toks;
    generated_toks.reserve(256);
    int streamed_tc_index = 0;

    auto emit_sse_delta = [&](const StreamDeltaEvent& ev) -> bool {
        full_reasoning.append(ev.reasoning_delta);
        full_content.append(ev.content_delta);
        if (!stream) {
            for (const auto& tc : ev.tool_calls) all_tool_calls.push_back(tc);
            return true;
        }
        if (ev.reasoning_delta.empty() && ev.content_delta.empty() && ev.tool_calls.empty()) {
            return true;
        }
        Json chunk = Json::make_object();
        chunk.set("id", Json::make_string(comp_id));
        chunk.set("object", Json::make_string("chat.completion.chunk"));
        chunk.set("created", Json::make_int(created_ts));
        chunk.set("model", Json::make_string(req_model));
        Json choices = Json::make_array();
        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        Json delta = Json::make_object();
        if (!ev.reasoning_delta.empty()) {
            delta.set("reasoning_content", Json::make_string(ev.reasoning_delta));
        }
        if (!ev.content_delta.empty()) {
            delta.set("content", Json::make_string(ev.content_delta));
        }
        if (!ev.tool_calls.empty()) {
            Json tcs = Json::make_array();
            for (const auto& tc : ev.tool_calls) {
                all_tool_calls.push_back(tc);
                Json item = Json::make_object();
                item.set("index", Json::make_int(streamed_tc_index++));
                item.set("id", Json::make_string(tc.id));
                item.set("type", Json::make_string("function"));
                Json fn = Json::make_object();
                fn.set("name", Json::make_string(tc.name));
                fn.set("arguments", Json::make_string(tc.arguments_json));
                item.set("function", std::move(fn));
                tcs.push(std::move(item));
            }
            delta.set("tool_calls", std::move(tcs));
        }
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", Json::make_null());
        choices.push(std::move(ch));
        chunk.set("choices", std::move(choices));
        return send_sse_data(client_fd, chunk.dump());
    };

    auto t_gen0 = std::chrono::steady_clock::now();
    auto t_first_tok = t_req0; // overwritten on the first emitted token (TTFT)
    eng.cache.reset_stats();
    int n_gen = 0;
    std::string finish_reason = "length";
    bool client_alive = true;
    std::string content_tail;

    for (int g = 0; g < max_gen; ++g) {
        if (next_tok == sp.im_end || next_tok == sp.endoftext ||
            (uint32_t)next_tok == eng.hdr.eos_token_id ||
            (uint32_t)next_tok == eng.hdr.ple_eos_token_id) {
            finish_reason = "stop";
            break;
        }

        n_gen++;
        if (n_gen == 1) t_first_tok = std::chrono::steady_clock::now();
        generated_toks.push_back(next_tok);
        std::string piece = eng.tokenizer.decode_token(next_tok);
        StreamDeltaEvent ev = parser.feed_token(next_tok, piece, sp);

        // Optional client stop-sequence check on content stream
        bool hit_stop = false;
        if (!stop_seqs.empty() && !ev.content_delta.empty()) {
            content_tail.append(ev.content_delta);
            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
            for (const auto& ss : stop_seqs) {
                size_t p = content_tail.find(ss);
                if (p != std::string::npos) {
                    hit_stop = true;
                    break;
                }
            }
        }

        if (!emit_sse_delta(ev)) {
            client_alive = false;
            break;
        }
        if (hit_stop) {
            finish_reason = "stop";
            break;
        }

        if (g + 1 >= max_gen) {
            finish_reason = "length";
            break;
        }

        // Advance engine by 1 generated token (keeps history_tokens_ live for Turn 2 prefix reuse!)
        next_tok = eng.forward_token(next_tok, true, greedy);
        if (!greedy) {
            next_tok = eng.sample_logits(temp, top_k, top_p, rng_state);
        }
    }

    // Flush any remaining buffered bytes/tags from parser
    if (client_alive) {
        StreamDeltaEvent fin_ev = parser.finish();
        client_alive = emit_sse_delta(fin_ev);
    }

    // Record exact generated token IDs for 100% Turn 2+ live KV/SSM prefix cache hits!
    if (client_alive && !generated_toks.empty()) {
        std::vector<std::pair<std::string, std::string>> tc_pairs;
        tc_pairs.reserve(all_tool_calls.size());
        for (const auto& tc : all_tool_calls) {
            tc_pairs.emplace_back(tc.name, tc.arguments_json);
        }
        std::string rkey = make_assistant_replay_key(prompt.effort, trim_ws(full_reasoning), trim_ws(full_content), tc_pairs);
        if (g_assistant_tok_cache.size() > 64) g_assistant_tok_cache.clear();
        g_assistant_tok_cache[std::move(rkey)] = generated_toks;
    }

    auto t_gen1 = std::chrono::steady_clock::now();
    double gen_sec = std::chrono::duration<double>(t_gen1 - t_gen0).count();
    double gen_tps = (n_gen > 1 && gen_sec > 1e-6) ? ((n_gen - 1) / gen_sec) : 0.0;
    double pp_tps  = (n_new_prefill > 0 && pp_ms > 1e-3) ? (n_new_prefill / (pp_ms / 1000.0)) : 0.0;
    double ttft_ms = std::chrono::duration<double, std::milli>(t_first_tok - t_req0).count();

    // Publish the last request's metrics for GET /metrics (Pi status display).
    {
        const auto& st = eng.cache.stats();
        double hit_pct = st.total_lookups ? (100.0 * st.total_hits / st.total_lookups) : 0.0;
        std::lock_guard<std::mutex> ml(g_last_metrics.mu);
        g_last_metrics.req_id = req_id_num;
        g_last_metrics.prompt_tokens = n_prompt;
        g_last_metrics.cached_tokens = cached_prefix;
        g_last_metrics.new_prefill = n_new_prefill;
        g_last_metrics.gen_tokens = n_gen;
        g_last_metrics.ttft_ms = ttft_ms;
        g_last_metrics.pp_sec = pp_ms / 1000.0;
        g_last_metrics.pp_tps = pp_tps;
        g_last_metrics.gen_sec = gen_sec;
        g_last_metrics.gen_tps = gen_tps;
        g_last_metrics.cache_hit_pct = hit_pct;
        g_last_metrics.ctx_max = eng.max_ctx_;
        g_last_metrics.ctx_used = n_prompt + n_gen;
        g_last_metrics.gpu_slots = eng.cache.num_slots();
        g_last_metrics.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    if (!all_tool_calls.empty() && finish_reason == "stop") {
        finish_reason = "tool_calls";
    }

    if (cfg.verbose) {
        const auto& st = eng.cache.stats();
        double hit_pct = st.total_lookups ? (100.0 * st.total_hits / st.total_lookups) : 0.0;
        fprintf(stderr,
                "[req #%llu] effort=%s | prompt=%d (cached=%d, new=%d in %.2fs = %.1f t/s) | "
                "gen=%d in %.2fs (%.2f t/s, cache=%.1f%%) | tools=%zu | finish=%s%s\n",
                (unsigned long long)req_id_num, prompt.effort.c_str(),
                n_prompt, cached_prefix, n_new_prefill, pp_ms / 1000.0, pp_tps,
                n_gen, gen_sec, gen_tps, hit_pct,
                all_tool_calls.size(), finish_reason.c_str(),
                client_alive ? "" : " [ABORTED]");
        fflush(stderr);
    }

    if (!client_alive) return;

    if (stream) {
        // Final chunk with finish_reason + usage (required by Pi!)
        Json end_chunk = Json::make_object();
        end_chunk.set("id", Json::make_string(comp_id));
        end_chunk.set("object", Json::make_string("chat.completion.chunk"));
        end_chunk.set("created", Json::make_int(created_ts));
        end_chunk.set("model", Json::make_string(req_model));
        Json choices = Json::make_array();
        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        ch.set("delta", Json::make_object());
        ch.set("finish_reason", Json::make_string(finish_reason));
        choices.push(std::move(ch));
        end_chunk.set("choices", std::move(choices));
        end_chunk.set("usage", make_usage_json(n_prompt, cached_prefix, n_gen));
        send_sse_data(client_fd, end_chunk.dump());
        send_str(client_fd, "data: [DONE]\n\n");
    } else {
        Json resp = Json::make_object();
        resp.set("id", Json::make_string(comp_id));
        resp.set("object", Json::make_string("chat.completion"));
        resp.set("created", Json::make_int(created_ts));
        resp.set("model", Json::make_string(req_model));
        Json choices = Json::make_array();
        Json ch = Json::make_object();
        ch.set("index", Json::make_int(0));
        Json msg = Json::make_object();
        msg.set("role", Json::make_string("assistant"));
        if (!full_content.empty() || all_tool_calls.empty()) {
            msg.set("content", Json::make_string(full_content));
        } else {
            msg.set("content", Json::make_null());
        }
        if (!full_reasoning.empty()) {
            msg.set("reasoning_content", Json::make_string(full_reasoning));
        }
        if (!all_tool_calls.empty()) {
            Json tcs = Json::make_array();
            for (const auto& tc : all_tool_calls) {
                Json item = Json::make_object();
                item.set("id", Json::make_string(tc.id));
                item.set("type", Json::make_string("function"));
                Json fn = Json::make_object();
                fn.set("name", Json::make_string(tc.name));
                fn.set("arguments", Json::make_string(tc.arguments_json));
                item.set("function", std::move(fn));
                tcs.push(std::move(item));
            }
            msg.set("tool_calls", std::move(tcs));
        }
        ch.set("message", std::move(msg));
        ch.set("finish_reason", Json::make_string(finish_reason));
        choices.push(std::move(ch));
        resp.set("choices", std::move(choices));
        resp.set("usage", make_usage_json(n_prompt, cached_prefix, n_gen));
        send_json_response(client_fd, 200, "OK", resp.dump());
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  handle_sigint);
    signal(SIGTERM, handle_sigint);

    ServerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_prefix = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) cfg.model_id = argv[++i];
        else if (a == "--host" && i + 1 < argc) cfg.host = argv[++i];
        else if ((a == "-p" || a == "--port") && i + 1 < argc) cfg.port = atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) cfg.max_ctx = atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) cfg.max_slots = atoi(argv[++i]);
        else if (a == "--reserve-mb" && i + 1 < argc) cfg.reserve_mb = atoi(argv[++i]);
        else if (a == "--effort" && i + 1 < argc) cfg.default_effort = argv[++i];
        else if (a == "--temp" && i + 1 < argc) cfg.default_temp = (float)atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) cfg.default_top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) cfg.default_top_p = (float)atof(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) cfg.default_max_tokens = atoi(argv[++i]);
        else if (a == "--quiet") cfg.verbose = false;
        else if (a == "-h" || a == "--help") {
            printf("Usage: %s -m <model_prefix> [--host 127.0.0.1] [--port 8082] [--ctx 16384] "
                   "[--reserve-mb 1150] [--effort low|high|off] [--model-id qwen4-35b-q4] [--temp 0.6]\n", argv[0]);
            return 0;
        }
    }

    if (cfg.model_prefix.empty()) {
        fprintf(stderr, "Error: -m <model_prefix> is required\n");
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    OrinEngine eng;
    eng.use_graphs_ = true;
    eng.prefetch_k_ = 0;
    eng.enable_prefix_cache_ = true;
    if (!eng.init(cfg.model_prefix, cfg.max_ctx, cfg.max_slots, cfg.reserve_mb)) {
        fprintf(stderr, "FATAL: OrinEngine init failed\n");
        return 1;
    }
    Qwen4SpecialIds sp;
    sp.resolve(eng.tokenizer);
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr,
            "[orin-server] Ready in %.2f s | model=%s | ctx=%d | effort=%s | GPU cache=%d slots (%.2f GiB) | "
            "specials=[im_start=%d, im_end=%d, think=%d/%d, tool=%d/%d]\n",
            std::chrono::duration<double>(t1 - t0).count(),
            cfg.model_id.c_str(), cfg.max_ctx, cfg.default_effort.c_str(),
            eng.cache.num_slots(), eng.cache.pool_bytes() / (1024.0 * 1024.0 * 1024.0),
            sp.im_start, sp.im_end, sp.think_open, sp.think_close, sp.tc_open, sp.tc_close);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg.port);
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        fprintf(stderr, "Invalid host address: %s\n", cfg.host.c_str());
        return 1;
    }
    if (bind(srv_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(srv_fd);
        return 1;
    }
    if (listen(srv_fd, 16) < 0) {
        perror("listen");
        close(srv_fd);
        return 1;
    }
    fprintf(stderr, "[orin-server] Listening on http://%s:%d\n", cfg.host.c_str(), cfg.port);

    while (!g_stop_server.load()) {
        struct timeval tv{1, 0};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv_fd, &rfds);
        int sel = select(srv_fd + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;

        struct sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = accept(srv_fd, (struct sockaddr*)&caddr, &clen);
        if (cfd < 0) continue;

        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        struct timeval rcv_tv{10, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));

        HttpRequest hreq;
        if (read_http_request(cfd, hreq)) {
            if (hreq.method == "OPTIONS") {
                send_json_response(cfd, 200, "OK", "{}");
            } else if (hreq.method == "GET" && (hreq.path == "/health" || hreq.path == "/")) {
                Json h = Json::make_object();
                h.set("status", Json::make_string("ok"));
                h.set("model", Json::make_string(cfg.model_id));
                h.set("ctx", Json::make_int(cfg.max_ctx));
                h.set("slots", Json::make_int(eng.cache.num_slots()));
                send_json_response(cfd, 200, "OK", h.dump());
            } else if (hreq.method == "GET" && hreq.path == "/metrics") {
                Json m = Json::make_object();
                int64_t ts; uint64_t rid; int pt, ct, np, gt, cm, cu, gs;
                double ttft, pps, ppt, gs_sec, gtp, hit;
                {
                    std::lock_guard<std::mutex> ml(g_last_metrics.mu);
                    rid  = g_last_metrics.req_id;
                    pt   = g_last_metrics.prompt_tokens;
                    ct   = g_last_metrics.cached_tokens;
                    np   = g_last_metrics.new_prefill;
                    gt   = g_last_metrics.gen_tokens;
                    ttft = g_last_metrics.ttft_ms;
                    pps  = g_last_metrics.pp_sec;
                    ppt  = g_last_metrics.pp_tps;
                    gs_sec = g_last_metrics.gen_sec;
                    gtp  = g_last_metrics.gen_tps;
                    hit  = g_last_metrics.cache_hit_pct;
                    cm   = g_last_metrics.ctx_max;
                    cu   = g_last_metrics.ctx_used;
                    gs   = g_last_metrics.gpu_slots;
                    ts   = g_last_metrics.ts_ms;
                }
                m.set("req_id", Json::make_int((int64_t)rid));
                m.set("prompt_tokens", Json::make_int(pt));
                m.set("cached_tokens", Json::make_int(ct));
                m.set("new_prefill_tokens", Json::make_int(np));
                m.set("gen_tokens", Json::make_int(gt));
                m.set("ttft_ms", Json::make_double(ttft));
                m.set("prefill_sec", Json::make_double(pps));
                m.set("prefill_tps", Json::make_double(ppt));
                m.set("gen_sec", Json::make_double(gs_sec));
                m.set("gen_tps", Json::make_double(gtp));
                m.set("cache_hit_pct", Json::make_double(hit));
                m.set("ctx_max", Json::make_int(cm));
                m.set("ctx_used", Json::make_int(cu));
                m.set("gpu_slots", Json::make_int(gs));
                m.set("ts_ms", Json::make_int(ts));
                send_json_response(cfd, 200, "OK", m.dump());
            } else if (hreq.method == "GET" && (hreq.path == "/v1/models" || hreq.path == "/models")) {
                Json list = Json::make_object();
                list.set("object", Json::make_string("list"));
                Json data = Json::make_array();
                Json m = Json::make_object();
                m.set("id", Json::make_string(cfg.model_id));
                m.set("object", Json::make_string("model"));
                m.set("owned_by", Json::make_string("orin-qwen4"));
                data.push(std::move(m));
                list.set("data", std::move(data));
                send_json_response(cfd, 200, "OK", list.dump());
            } else if (hreq.method == "POST" && (hreq.path == "/v1/chat/completions" || hreq.path == "/chat/completions")) {
                handle_chat_completions(cfd, hreq, eng, sp, cfg);
            } else {
                send_error_json(cfd, 404, "Not Found", "Unknown endpoint: " + hreq.path);
            }
        }
        close(cfd);
    }

    fprintf(stderr, "[orin-server] Shutting down cleanly...\n");
    close(srv_fd);
    eng.destroy();
    return 0;
}
