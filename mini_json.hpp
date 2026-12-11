#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <utility>

namespace orin {

// Minimal, zero-dependency, insertion-order-preserving JSON value/parser/serializer.
// Preserving object key insertion order guarantees exact Qwen4 <parameter=k> replay
// for 100% multi-turn KV/SSM prefix cache hits!
struct Json {
    enum Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    Json() = default;
    static Json make_null() { return Json{}; }
    static Json make_bool(bool b) { Json j; j.type = Bool; j.bval = b; return j; }
    static Json make_int(int64_t v) { Json j; j.type = Int; j.ival = v; j.dval = (double)v; return j; }
    static Json make_double(double v) { Json j; j.type = Double; j.dval = v; return j; }
    static Json make_string(std::string s) { Json j; j.type = String; j.sval = std::move(s); return j; }
    static Json make_array() { Json j; j.type = Array; return j; }
    static Json make_object() { Json j; j.type = Object; return j; }

    bool is_null()   const { return type == Null; }
    bool is_bool()   const { return type == Bool; }
    bool is_number() const { return type == Int || type == Double; }
    bool is_string() const { return type == String; }
    bool is_array()  const { return type == Array; }
    bool is_object() const { return type == Object; }

    double as_double(double def = 0.0) const {
        if (type == Double) return dval;
        if (type == Int)    return (double)ival;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Int)    return ival;
        if (type == Double) return (int64_t)dval;
        return def;
    }
    bool as_bool(bool def = false) const {
        return (type == Bool) ? bval : def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return (type == String) ? sval : empty;
    }

    const Json* get(const std::string& key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    Json* get_mut(const std::string& key) {
        if (type != Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    void set(const std::string& key, Json val) {
        if (type != Object) { type = Object; obj.clear(); }
        for (auto& kv : obj) {
            if (kv.first == key) { kv.second = std::move(val); return; }
        }
        obj.emplace_back(key, std::move(val));
    }
    void push(Json val) {
        if (type != Array) { type = Array; arr.clear(); }
        arr.push_back(std::move(val));
    }

    static void append_escaped(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\b': out.append("\\b");  break;
                case '\f': out.append("\\f");  break;
                case '\n': out.append("\\n");  break;
                case '\r': out.append("\\r");  break;
                case '\t': out.append("\\t");  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out.append(buf);
                    } else {
                        out.push_back((char)c);
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        switch (type) {
            case Null:   out.append("null"); break;
            case Bool:   out.append(bval ? "true" : "false"); break;
            case Int: {
                char buf[32];
                snprintf(buf, sizeof(buf), "%lld", (long long)ival);
                out.append(buf);
                break;
            }
            case Double: {
                if (!std::isfinite(dval)) {
                    out.append("null");
                } else {
                    char buf[64];
                    snprintf(buf, sizeof(buf), "%.17g", dval);
                    out.append(buf);
                }
                break;
            }
            case String:
                append_escaped(out, sval);
                break;
            case Array:
                out.push_back('[');
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    arr[i].dump_to(out);
                }
                out.push_back(']');
                break;
            case Object:
                out.push_back('{');
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    append_escaped(out, obj[i].first);
                    out.push_back(':');
                    obj[i].second.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(64);
        dump_to(out);
        return out;
    }

    // ---- Recursive-descent parser ----
    struct Parser {
        const char* s;
        size_t      len;
        size_t      pos = 0;
        int         depth = 0;

        void skip_ws() {
            while (pos < len) {
                char c = s[pos];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') pos++;
                else break;
            }
        }

        static bool hex_digit(char c, uint32_t& v) {
            if (c >= '0' && c <= '9') { v = (uint32_t)(c - '0'); return true; }
            if (c >= 'a' && c <= 'f') { v = (uint32_t)(10 + c - 'a'); return true; }
            if (c >= 'A' && c <= 'F') { v = (uint32_t)(10 + c - 'A'); return true; }
            return false;
        }

        bool parse_hex4(uint32_t& out) {
            if (pos + 4 > len) return false;
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                uint32_t d = 0;
                if (!hex_digit(s[pos + i], d)) return false;
                v = (v << 4) | d;
            }
            pos += 4;
            out = v;
            return true;
        }

        static void append_utf8(std::string& out, uint32_t cp) {
            if (cp < 0x80) {
                out.push_back((char)cp);
            } else if (cp < 0x800) {
                out.push_back((char)(0xC0 | (cp >> 6)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back((char)(0xE0 | (cp >> 12)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                out.push_back((char)(0xF0 | (cp >> 18)));
                out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            }
        }

        bool parse_string_raw(std::string& out) {
            if (pos >= len || s[pos] != '"') return false;
            pos++;
            out.clear();
            while (pos < len) {
                char c = s[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= len) return false;
                    char e = s[pos++];
                    switch (e) {
                        case '"':  out.push_back('"');  break;
                        case '\\': out.push_back('\\'); break;
                        case '/':  out.push_back('/');  break;
                        case 'b':  out.push_back('\b'); break;
                        case 'f':  out.push_back('\f'); break;
                        case 'n':  out.push_back('\n'); break;
                        case 'r':  out.push_back('\r'); break;
                        case 't':  out.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return false;
                            if (cp >= 0xD800 && cp <= 0xDBFF) {
                                // UTF-16 surrogate pair
                                if (pos + 2 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                                    pos += 2;
                                    uint32_t lo = 0;
                                    if (!parse_hex4(lo)) return false;
                                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    }
                                }
                            }
                            append_utf8(out, cp);
                            break;
                        }
                        default: return false;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }

        bool parse_value(Json& out) {
            if (++depth > 128) return false;
            skip_ws();
            if (pos >= len) { depth--; return false; }
            char c = s[pos];
            bool ok = false;
            if (c == 'n') {
                if (pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) {
                    pos += 4; out = Json::make_null(); ok = true;
                }
            } else if (c == 't') {
                if (pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) {
                    pos += 4; out = Json::make_bool(true); ok = true;
                }
            } else if (c == 'f') {
                if (pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) {
                    pos += 5; out = Json::make_bool(false); ok = true;
                }
            } else if (c == '"') {
                out = Json{};
                out.type = String;
                ok = parse_string_raw(out.sval);
            } else if (c == '[') {
                pos++;
                out = Json::make_array();
                skip_ws();
                if (pos < len && s[pos] == ']') { pos++; ok = true; }
                else {
                    while (true) {
                        Json elem;
                        if (!parse_value(elem)) { ok = false; break; }
                        out.arr.push_back(std::move(elem));
                        skip_ws();
                        if (pos < len && s[pos] == ',') { pos++; continue; }
                        if (pos < len && s[pos] == ']') { pos++; ok = true; break; }
                        ok = false; break;
                    }
                }
            } else if (c == '{') {
                pos++;
                out = Json::make_object();
                skip_ws();
                if (pos < len && s[pos] == '}') { pos++; ok = true; }
                else {
                    while (true) {
                        skip_ws();
                        std::string k;
                        if (!parse_string_raw(k)) { ok = false; break; }
                        skip_ws();
                        if (pos >= len || s[pos] != ':') { ok = false; break; }
                        pos++;
                        Json v;
                        if (!parse_value(v)) { ok = false; break; }
                        out.obj.emplace_back(std::move(k), std::move(v));
                        skip_ws();
                        if (pos < len && s[pos] == ',') { pos++; continue; }
                        if (pos < len && s[pos] == '}') { pos++; ok = true; break; }
                        ok = false; break;
                    }
                }
            } else if (c == '-' || (c >= '0' && c <= '9')) {
                size_t start = pos;
                if (s[pos] == '-') pos++;
                if (pos >= len || s[pos] < '0' || s[pos] > '9') { depth--; return false; }
                while (pos < len && s[pos] >= '0' && s[pos] <= '9') pos++;
                bool is_float = false;
                if (pos < len && s[pos] == '.') {
                    is_float = true;
                    pos++;
                    if (pos >= len || s[pos] < '0' || s[pos] > '9') { depth--; return false; }
                    while (pos < len && s[pos] >= '0' && s[pos] <= '9') pos++;
                }
                if (pos < len && (s[pos] == 'e' || s[pos] == 'E')) {
                    is_float = true;
                    pos++;
                    if (pos < len && (s[pos] == '+' || s[pos] == '-')) pos++;
                    if (pos >= len || s[pos] < '0' || s[pos] > '9') { depth--; return false; }
                    while (pos < len && s[pos] >= '0' && s[pos] <= '9') pos++;
                }
                std::string num(s + start, pos - start);
                if (!is_float) {
                    char* endp = nullptr;
                    errno = 0;
                    long long iv = std::strtoll(num.c_str(), &endp, 10);
                    if (errno == 0 && endp && *endp == '\0') {
                        out = Json::make_int((int64_t)iv);
                        ok = true;
                    } else {
                        out = Json::make_double(std::strtod(num.c_str(), nullptr));
                        ok = true;
                    }
                } else {
                    out = Json::make_double(std::strtod(num.c_str(), nullptr));
                    ok = true;
                }
            }
            depth--;
            return ok;
        }
    };

    static bool parse(const std::string& text, Json& out) {
        Parser p{text.data(), text.size(), 0, 0};
        if (!p.parse_value(out)) return false;
        p.skip_ws();
        return p.pos == p.len;
    }
};

} // namespace orin
