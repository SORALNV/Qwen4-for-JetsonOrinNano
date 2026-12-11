#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <limits>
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
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char b : chunk) syms.push_back(byte_to_utf8[b]);

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t  best_idx  = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks.find(pair);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_rank == std::numeric_limits<int32_t>::max()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto& s : syms) {
            auto it = tok_to_id.find(s);
            if (it != tok_to_id.end()) out.push_back(it->second);
        }
    }

    int32_t find_token(const std::string& s) const {
        auto it = tok_to_id.find(s);
        return (it != tok_to_id.end()) ? it->second : -1;
    }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> out;
        // Split on special tokens first (longest match at current pos), then word/newline chunks
        size_t pos = 0;
        std::string buf;
        auto flush_buf = [&]() {
            if (buf.empty()) return;
            // Simple Qwen-like pre-split on newlines & ASCII word boundaries before BPE
            // Cap non-ASCII / long chunks to 48 bytes (UTF-8 char aligned) to prevent O(N^2) BPE blowups
            size_t i = 0;
            while (i < buf.size()) {
                if (buf[i] == '\n' || buf[i] == '\r') {
                    bpe_encode_chunk(buf.substr(i, 1), out);
                    i++;
                } else {
                    size_t j = i + 1;
                    // Group leading space + word, or non-ASCII UTF-8 sequence
                    auto is_ascii_alnum = [](unsigned char c) {
                        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
                    };
                    unsigned char c0 = (unsigned char)buf[i];
                    if (c0 == ' ' && j < buf.size() && is_ascii_alnum((unsigned char)buf[j])) {
                        while (j < buf.size() && (j - i) < 48 && is_ascii_alnum((unsigned char)buf[j])) j++;
                    } else if (is_ascii_alnum(c0)) {
                        while (j < buf.size() && (j - i) < 48 && is_ascii_alnum((unsigned char)buf[j])) j++;
                    } else if (c0 >= 0x80) {
                        // Advance by whole UTF-8 codepoints up to ~48 bytes
                        size_t k = i;
                        while (k < buf.size() && (unsigned char)buf[k] >= 0x80) {
                            unsigned char ch = (unsigned char)buf[k];
                            size_t clen = ((ch & 0xE0) == 0xC0) ? 2 : ((ch & 0xF0) == 0xE0) ? 3 : ((ch & 0xF8) == 0xF0) ? 4 : 1;
                            if (k + clen > buf.size()) clen = buf.size() - k;
                            if (k > i && (k + clen - i) > 48) break;
                            k += clen;
                        }
                        j = (k > i) ? k : (i + 1);
                    } else if (c0 == ' ') {
                        while (j < buf.size() && (j - i) < 32 && buf[j] == ' ') j++;
                    }
                    bpe_encode_chunk(buf.substr(i, j - i), out);
                    i = j;
                }
            }
            buf.clear();
        };

        while (pos < text.size()) {
            int32_t sp_id = -1;
            size_t  sp_len = 0;
            if (allow_special && text[pos] == '<') {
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
                flush_buf();
                out.push_back(sp_id);
                pos += sp_len;
            } else {
                buf.push_back(text[pos++]);
            }
        }
        flush_buf();
        return out;
    }
};

} // namespace orin
