#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <queue>
#include <stdexcept>

#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#include <cstdio>

namespace orin {

// Lightweight GPT-2 / Qwen Byte-Level BPE Tokenizer loaded from .orin_dense vocab section
class BpeTokenizer {
public:
    std::vector<std::string> vocab;
    std::vector<uint8_t>     token_types;
    std::unordered_map<std::string, int32_t> tok_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::vector<std::pair<std::string, int32_t>> special_tokens;

    // GPT-2 byte <-> unicode UTF-8 string tables
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    BpeTokenizer() { init_byte_tables(); }

    void init_byte_tables() {
        auto is_direct = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back((char)cp);
            } else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct(b) ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
            utf8_to_byte[byte_to_utf8[b]] = (uint8_t)b;
        }
    }

    bool load_from_buffer(const uint8_t* data, size_t len) {
        size_t pos = 0;
        auto rd_u32 = [&]() -> uint32_t {
            if (pos + 4 > len) return 0;
            uint32_t v; std::memcpy(&v, data + pos, 4); pos += 4;
            return v;
        };
        uint32_t n_tok = rd_u32();
        vocab.resize(n_tok);
        token_types.resize(n_tok);
        tok_to_id.reserve(n_tok * 2);
        for (uint32_t i = 0; i < n_tok; ++i) {
            uint32_t slen = rd_u32();
            uint8_t tt = (pos < len) ? data[pos++] : 1;
            token_types[i] = tt;
            if (pos + slen > len) return false;
            vocab[i].assign((const char*)(data + pos), slen);
            pos += slen;
            tok_to_id[vocab[i]] = (int32_t)i;
            // Control/special tokens (type == 3 or 4 in GGUF)
            if ((tt == 3 || tt == 4) && !vocab[i].empty()) {
                special_tokens.push_back({vocab[i], (int32_t)i});
            }
        }
        uint32_t n_merges = rd_u32();
        merge_ranks.reserve(n_merges * 2);
        for (uint32_t i = 0; i < n_merges; ++i) {
            uint32_t slen = rd_u32();
            if (pos + slen > len) return false;
            std::string m((const char*)(data + pos), slen);
            pos += slen;
            merge_ranks[std::move(m)] = (int32_t)i;
        }
        return true;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= vocab.size()) return "";
        if (token_types[id] == 3 || token_types[id] == 4) return vocab[id];
        const std::string& s = vocab[id];
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t clen = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
            if (i + clen > s.size()) clen = s.size() - i;
            std::string ch = s.substr(i, clen);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) out.push_back((char)it->second);
            else out.append(ch);
            i += clen;
        }
        return out;
    }

    void bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        // Qwen4 uses a vocabulary match for a complete pre-token before applying merges.
        std::string word;
        word.reserve(chunk.size());
        for (unsigned char byte : chunk) word += byte_to_utf8[byte];
        int32_t id = find_token(word);
        if (id >= 0 && token_types[id] != 3 && token_types[id] != 4) {
            out.push_back(id);
            return;
        }

        // Only the two neighbors of a merged pair can acquire a new rank. A heap
        // keeps long runs of letters or punctuation from needing quadratic rescans.
        struct Symbol { std::string text; int prev, next; };
        struct Pair {
            int rank, left, right;
            size_t bytes;
            bool operator<(const Pair& other) const {
                if (rank != other.rank) return rank > other.rank;
                return left > other.left;
            }
        };
        std::vector<Symbol> symbols;
        symbols.reserve(chunk.size());
        for (unsigned char byte : chunk) {
            int i = static_cast<int>(symbols.size());
            symbols.push_back({byte_to_utf8[byte], i - 1, i + 1});
        }
        symbols.back().next = -1;
        std::priority_queue<Pair> candidates;
        auto enqueue_pair = [&](int left, int right) {
            if (left < 0 || right < 0) return;
            const auto& a = symbols[left].text;
            const auto& b = symbols[right].text;
            auto it = merge_ranks.find(a + " " + b);
            if (it != merge_ranks.end()) candidates.push({it->second, left, right, a.size() + b.size()});
        };
        for (size_t i = 1; i < symbols.size(); ++i) enqueue_pair(i - 1, i);
        while (!candidates.empty()) {
            Pair pair = candidates.top();
            candidates.pop();
            auto& left = symbols[pair.left];
            auto& right = symbols[pair.right];
            if (left.text.empty() || right.text.empty() || left.next != pair.right ||
                left.text.size() + right.text.size() != pair.bytes) continue;
            left.text += right.text;
            right.text.clear();
            left.next = right.next;
            if (left.next >= 0) symbols[left.next].prev = pair.left;
            enqueue_pair(left.prev, pair.left);
            enqueue_pair(pair.left, left.next);
        }
        for (int i = 0; i >= 0; i = symbols[i].next) {
            id = find_token(symbols[i].text);
            if (id >= 0) out.push_back(id);
        }
    }

    void encode_text(const std::string& text, std::vector<int32_t>& out) const {
        if (text.empty()) return;
        // tokenizer.ggml.pre=qwen4 uses individual digits and keeps combining
        // marks with letters. The model's split is defined on Unicode codepoints.
        static const std::unique_ptr<pcre2_code_8, decltype(&pcre2_code_free_8)> pattern([] {
            static constexpr char re[] = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
            int error;
            PCRE2_SIZE offset;
            auto* code = pcre2_compile_8(reinterpret_cast<PCRE2_SPTR8>(re), PCRE2_ZERO_TERMINATED,
                                         PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr);
            if (!code) throw std::runtime_error("Invalid Qwen4 pre-tokenizer pattern");
            return code;
        }(), pcre2_code_free_8);
        std::unique_ptr<pcre2_match_data_8, decltype(&pcre2_match_data_free_8)> match(
            pcre2_match_data_create_from_pattern_8(pattern.get(), nullptr), pcre2_match_data_free_8);
        if (!match) throw std::bad_alloc();
        size_t pos = 0;
        while (pos < text.size()) {
            // The first call validates the entire subject. Later matches continue
            // from a known codepoint boundary in the same immutable string.
            int rc = pcre2_match_8(pattern.get(), reinterpret_cast<PCRE2_SPTR8>(text.data()),
                                   text.size(), pos, PCRE2_ANCHORED | (pos ? PCRE2_NO_UTF_CHECK : 0),
                                   match.get(), nullptr);
            if (rc < 0) {
                // A CLI caller may supply non-UTF-8 bytes. Preserve them through byte BPE.
                bpe_encode_chunk(text.substr(pos), out);
                break;
            }
            size_t end = pcre2_get_ovector_pointer_8(match.get())[1];
            bpe_encode_chunk(text.substr(pos, end - pos), out);
            pos = end;
        }
    }

    int32_t find_token(const std::string& s) const {
        auto it = tok_to_id.find(s);
        return (it != tok_to_id.end()) ? it->second : -1;
    }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> out;
        if (!allow_special) {
            encode_text(text, out);
            return out;
        }
        size_t pos = 0, text_start = 0;
        while (pos < text.size()) {
            int32_t sp_id = -1;
            size_t  sp_len = 0;
            if (text[pos] == '<') {
                for (const auto& kv : special_tokens) {
                    if (kv.first.size() > sp_len &&
                        pos + kv.first.size() <= text.size() &&
                        text.compare(pos, kv.first.size(), kv.first) == 0) {
                        sp_len = kv.first.size();
                        sp_id  = kv.second;
                    }
                }
            }
            if (sp_id >= 0) {
                encode_text(text.substr(text_start, pos - text_start), out);
                out.push_back(sp_id);
                pos += sp_len;
                text_start = pos;
            } else {
                ++pos;
            }
        }
        encode_text(text.substr(text_start), out);
        return out;
    }
};

} // namespace orin
