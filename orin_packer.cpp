// Standalone GGUF -> Jetson Orin Native Packed Model Converter (orin-pack)
// Supports both single-file GGUF (expQ3.gguf) and multi-part split GGUF (Q4_K_M-00001-of-00003.gguf).
// Produces:
//   <out_prefix>.orin_dense : header + 256B-aligned resident dense weights + embedded BPE vocab
//   <out_prefix>.orin_exp   : 40*256 experts, each 4KB-aligned, row-interleaved [gate|up] + [down]

#include "orin_types.hpp"
#include "orin_q6toq4.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <limits.h>

using namespace orin;

enum GgufType : uint32_t {
    GGUF_T_UINT8   = 0,
    GGUF_T_INT8    = 1,
    GGUF_T_UINT16  = 2,
    GGUF_T_INT16   = 3,
    GGUF_T_UINT32  = 4,
    GGUF_T_INT32   = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL    = 7,
    GGUF_T_STRING  = 8,
    GGUF_T_ARRAY   = 9,
    GGUF_T_UINT64  = 10,
    GGUF_T_INT64   = 11,
    GGUF_T_FLOAT64 = 12,
};

struct TensorLoc {
    std::string name;
    int         part_idx;
    uint64_t    abs_offset;
    uint64_t    nbytes;
    uint32_t    qtype;
    uint32_t    n_dims;
    uint64_t    ne[4];
};

struct GgufMeta {
    uint32_t alignment = 32;
    uint32_t eos_token_id = 248046;
    uint32_t bos_token_id = 0;
    uint32_t ple_eos_token_id = 248044;
    uint32_t ple_image_token_id = 248056;
    uint64_t ple_multipliers[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    uint32_t ple_head_offsets[16] = {};
    uint32_t ple_head_vocab_sizes[16] = {};
    std::vector<std::string> tokens;
    std::vector<int32_t>     token_types;
    std::vector<std::string> merges;
};

static uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

static uint16_t float_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = 14 - exp;
        uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return (uint16_t)(sign | half_m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    return (uint16_t)(h + round_bit);
}



struct FileReader {
    FILE* f = nullptr;
    bool open(const std::string& path) {
        f = fopen(path.c_str(), "rb");
        return f != nullptr;
    }
    ~FileReader() { if (f) fclose(f); }
    template <typename T>
    T read_pod() {
        T v{};
        if (fread(&v, sizeof(T), 1, f) != 1) {
            fprintf(stderr, "Unexpected EOF reading POD\n");
            exit(1);
        }
        return v;
    }
    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        std::string s(len, '\0');
        if (len > 0 && fread(&s[0], 1, len, f) != len) {
            fprintf(stderr, "Unexpected EOF reading string len=%llu\n", (unsigned long long)len);
            exit(1);
        }
        return s;
    }
    void skip_val(uint32_t vtype) {
        switch (vtype) {
            case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: fseeko(f, 1, SEEK_CUR); break;
            case GGUF_T_UINT16: case GGUF_T_INT16: fseeko(f, 2, SEEK_CUR); break;
            case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: fseeko(f, 4, SEEK_CUR); break;
            case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: fseeko(f, 8, SEEK_CUR); break;
            case GGUF_T_STRING: { uint64_t n = read_pod<uint64_t>(); fseeko(f, (off_t)n, SEEK_CUR); break; }
            case GGUF_T_ARRAY: {
                uint32_t at = read_pod<uint32_t>();
                uint64_t cnt = read_pod<uint64_t>();
                if (at == GGUF_T_STRING || at == GGUF_T_ARRAY) {
                    for (uint64_t i = 0; i < cnt; ++i) skip_val(at);
                } else {
                    size_t esz = (at <= 1 || at == 7) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
                    fseeko(f, (off_t)(cnt * esz), SEEK_CUR);
                }
                break;
            }
            default: fprintf(stderr, "Unknown GGUF type %u\n", vtype); exit(1);
        }
    }
    uint64_t read_u64_any(uint32_t vt) {
        switch (vt) {
            case GGUF_T_UINT32: return read_pod<uint32_t>();
            case GGUF_T_INT32:  return (uint64_t)read_pod<int32_t>();
            case GGUF_T_UINT64: return read_pod<uint64_t>();
            case GGUF_T_INT64:  return (uint64_t)read_pod<int64_t>();
            default: fprintf(stderr, "Expected int type, got %u\n", vt); exit(1);
        }
    }
};

static void parse_gguf_part(
    const std::string& path,
    int part_idx,
    bool read_meta,
    GgufMeta& meta,
    std::unordered_map<std::string, TensorLoc>& tensors)
{
    FileReader fr;
    if (!fr.open(path)) {
        fprintf(stderr, "Failed to open GGUF: %s\n", path.c_str());
        exit(1);
    }
    uint32_t magic = fr.read_pod<uint32_t>();
    if (magic != 0x46554747u) {
        fprintf(stderr, "Bad GGUF magic in %s: %08x\n", path.c_str(), magic);
        exit(1);
    }
    uint32_t version = fr.read_pod<uint32_t>();
    uint64_t n_tensors = fr.read_pod<uint64_t>();
    uint64_t n_kv = fr.read_pod<uint64_t>();
    printf("Parsing %s (v%u, %llu tensors, %llu kv)\n",
           path.c_str(), version, (unsigned long long)n_tensors, (unsigned long long)n_kv);

    uint32_t part_align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = fr.read_str();
        uint32_t vt = fr.read_pod<uint32_t>();
        if (key == "general.alignment") {
            part_align = (uint32_t)fr.read_u64_any(vt);
            if (read_meta) meta.alignment = part_align;
        } else if (read_meta && key == "tokenizer.ggml.eos_token_id") {
            meta.eos_token_id = (uint32_t)fr.read_u64_any(vt);
        } else if (read_meta && key == "tokenizer.ggml.bos_token_id") {
            meta.bos_token_id = (uint32_t)fr.read_u64_any(vt);
        } else if (read_meta && key == "qwen4exp.ple.eos_token_id") {
            meta.ple_eos_token_id = (uint32_t)fr.read_u64_any(vt);
        } else if (read_meta && key == "qwen4exp.ple.image_token_id") {
            meta.ple_image_token_id = (uint32_t)fr.read_u64_any(vt);
        } else if (read_meta && key == "qwen4exp.ple.layer_multipliers" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = fr.read_u64_any(at);
                if (j < 3) meta.ple_multipliers[j] = v;
            }
        } else if (read_meta && key == "qwen4exp.ple.head_offsets" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = fr.read_u64_any(at);
                if (j < 16) meta.ple_head_offsets[j] = (uint32_t)v;
            }
        } else if (read_meta && key == "qwen4exp.ple.head_vocab_sizes" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = fr.read_u64_any(at);
                if (j < 16) meta.ple_head_vocab_sizes[j] = (uint32_t)v;
            }
        } else if (read_meta && key == "tokenizer.ggml.tokens" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            if (at != GGUF_T_STRING) { fprintf(stderr, "tokens not string array\n"); exit(1); }
            meta.tokens.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) meta.tokens[j] = fr.read_str();
        } else if (read_meta && key == "tokenizer.ggml.token_type" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            meta.token_types.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) meta.token_types[j] = (int32_t)fr.read_u64_any(at);
        } else if (read_meta && key == "tokenizer.ggml.merges" && vt == GGUF_T_ARRAY) {
            uint32_t at = fr.read_pod<uint32_t>();
            uint64_t cnt = fr.read_pod<uint64_t>();
            if (at != GGUF_T_STRING) { fprintf(stderr, "merges not string array\n"); exit(1); }
            meta.merges.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) meta.merges[j] = fr.read_str();
        } else {
            fr.skip_val(vt);
        }
    }

    std::vector<TensorLoc> part_tensors;
    part_tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorLoc tl{};
        tl.name = fr.read_str();
        tl.part_idx = part_idx;
        tl.n_dims = fr.read_pod<uint32_t>();
        for (uint32_t d = 0; d < 4; ++d) tl.ne[d] = (d < tl.n_dims) ? fr.read_pod<uint64_t>() : 1;
        tl.qtype = fr.read_pod<uint32_t>();
        tl.abs_offset = fr.read_pod<uint64_t>(); // temporary relative offset
        uint64_t ne_total = tl.ne[0] * tl.ne[1] * tl.ne[2] * tl.ne[3];
        size_t be = qt_block_elems((QuantType)tl.qtype);
        size_t bb = qt_block_bytes((QuantType)tl.qtype);
        if (be == 0) {
            fprintf(stderr, "Unsupported quant type %u for tensor %s\n", tl.qtype, tl.name.c_str());
            exit(1);
        }
        tl.nbytes = (ne_total / be) * bb;
        part_tensors.push_back(std::move(tl));
    }

    uint64_t cur_pos = (uint64_t)ftello(fr.f);
    uint64_t data_base = align_up(cur_pos, part_align);
    for (auto& tl : part_tensors) {
        tl.abs_offset += data_base;
        tensors[tl.name] = std::move(tl);
    }
}

static std::vector<std::string> discover_gguf_parts(const std::string& first_path) {
    // Check if filename ends with -00001-of-0000N.gguf
    size_t pos = first_path.rfind("-00001-of-");
    if (pos == std::string::npos) {
        return { first_path };
    }
    int n_parts = atoi(first_path.c_str() + pos + 10);
    if (n_parts <= 1 || n_parts > 64) return { first_path };
    std::string prefix = first_path.substr(0, pos);
    std::vector<std::string> parts;
    for (int i = 1; i <= n_parts; ++i) {
        char buf[64];
        snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, n_parts);
        parts.push_back(prefix + buf);
    }
    return parts;
}

static void pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) { perror("pread"); exit(1); }
        done += (size_t)r;
    }
}

static void write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w <= 0) { perror("write"); exit(1); }
        done += (size_t)w;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.gguf> <out_prefix> [--no-exp] [--f32-router] [--head-q4k]\n", argv[0]);
        return 1;
    }
    std::string in_path = argv[1];
    std::string out_prefix = argv[2];
    bool pack_exp = true;
    bool fp16_router = true;
    bool head_q4k = false;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--no-exp") == 0) pack_exp = false;
        if (strcmp(argv[i], "--f32-router") == 0) fp16_router = false;
        if (strcmp(argv[i], "--head-q4k") == 0) head_q4k = true;
    }

    auto parts = discover_gguf_parts(in_path);
    GgufMeta meta;
    std::unordered_map<std::string, TensorLoc> tensors;
    for (size_t i = 0; i < parts.size(); ++i) {
        parse_gguf_part(parts[i], (int)i, i == 0, meta, tensors);
    }
    printf("Total tensors indexed: %zu, vocab=%zu, merges=%zu\n",
           tensors.size(), meta.tokens.size(), meta.merges.size());

    std::vector<int> fds(parts.size(), -1);
    for (size_t i = 0; i < parts.size(); ++i) {
        fds[i] = open(parts[i].c_str(), O_RDONLY);
        if (fds[i] < 0) { perror("open input"); return 1; }
    }

    auto get_t = [&](const std::string& name) -> const TensorLoc& {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "Missing required tensor: %s\n", name.c_str());
            exit(1);
        }
        return it->second;
    };

    OrinDenseHeader hdr{};
    hdr.magic = ORIN_MAGIC;
    hdr.version = ORIN_VERSION;
    hdr.n_layers = Q4_N_LAYERS;
    hdr.n_vocab = Q4_N_VOCAB;
    hdr.bos_token_id = meta.bos_token_id;
    hdr.eos_token_id = meta.eos_token_id;

    // External O_DIRECT tensors (kept in original GGUF file, NOT loaded into RAM!)
    {
        const auto& te = get_t("token_embd.weight");
        char realp[PATH_MAX];
        const char* rp = realpath(parts[te.part_idx].c_str(), realp) ? realp : parts[te.part_idx].c_str();
        snprintf(hdr.tok_embd_path, sizeof(hdr.tok_embd_path), "%s", rp);
        hdr.tok_embd_offset    = te.abs_offset;
        hdr.tok_embd_qtype     = te.qtype;
        hdr.tok_embd_row_bytes = (uint32_t)qt_row_bytes((QuantType)te.qtype, Q4_N_EMBD);

        const auto& ple = get_t("per_layer_token_embd.weight");
        char realp2[PATH_MAX];
        const char* rp2 = realpath(parts[ple.part_idx].c_str(), realp2) ? realp2 : parts[ple.part_idx].c_str();
        snprintf(hdr.ple_path, sizeof(hdr.ple_path), "%s", rp2);
        hdr.ple_offset         = ple.abs_offset;
        hdr.ple_qtype          = ple.qtype;
        hdr.ple_row_bytes      = (uint32_t)qt_row_bytes((QuantType)ple.qtype, Q4_PLE_HEAD_DIM);
        hdr.ple_scale          = 1.0f;
        auto sit = tensors.find("per_layer_token_embd.scale");
        if (sit != tensors.end()) {
            pread_exact(fds[sit->second.part_idx], &hdr.ple_scale, 4, sit->second.abs_offset);
        }
        hdr.ple_eos_token_id   = meta.ple_eos_token_id;
        hdr.ple_image_token_id = meta.ple_image_token_id;
        for (int i = 0; i < 3; ++i) hdr.ple_multipliers[i] = meta.ple_multipliers[i];
        for (int i = 0; i < 16; ++i) {
            hdr.ple_head_offsets[i] = meta.ple_head_offsets[i];
            hdr.ple_head_vocab_sizes[i] = meta.ple_head_vocab_sizes[i];
        }
    }

    // Expert pack sizing
    const auto& g0 = get_t("blk.0.ffn_gate_exps.weight");
    QuantType exp_qt = (QuantType)g0.qtype;
    uint32_t gu_row_bytes   = (uint32_t)qt_row_bytes(exp_qt, Q4_N_EMBD);
    uint32_t down_row_bytes = (uint32_t)qt_row_bytes(exp_qt, Q4_N_FF_EXP);
    hdr.exp_qtype         = (uint32_t)exp_qt;
    hdr.exp_gate_up_bytes = Q4_N_FF_EXP * 2 * gu_row_bytes;
    hdr.exp_down_bytes    = Q4_N_EMBD * down_row_bytes;
    hdr.exp_stride_bytes  = (uint32_t)align_up(hdr.exp_gate_up_bytes + hdr.exp_down_bytes, 4096);
    printf("Expert format: qtype=%u, gate_up=%u B, down=%u B, stride=%u B (%.3f MiB/exp, total %.2f GiB)\n",
           hdr.exp_qtype, hdr.exp_gate_up_bytes, hdr.exp_down_bytes, hdr.exp_stride_bytes,
           hdr.exp_stride_bytes / (1024.0 * 1024.0),
           (double)hdr.exp_stride_bytes * Q4_N_LAYERS * Q4_N_EXPERT / (1024.0 * 1024.0 * 1024.0));

    // Collect dense weights into a single aligned vector (or write directly to file)
    std::string dense_path = out_prefix + ".orin_dense";
    int dfd = open(dense_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dfd < 0) { perror("open dense out"); return 1; }

    hdr.dense_data_offset = align_up(sizeof(OrinDenseHeader), 4096);
    std::vector<uint8_t> zeros(4096, 0);
    // Reserve header space
    lseek(dfd, (off_t)hdr.dense_data_offset, SEEK_SET);
    uint64_t cur_off = 0;

    std::vector<uint8_t> tmp_buf;
    auto pack_weight = [&](const std::string& name, bool convert_f32_to_f16 = false) -> WeightRef {
        const auto& tl = get_t(name);
        uint64_t aligned = align_up(cur_off, 256);
        if (aligned > cur_off) {
            write_exact(dfd, zeros.data(), aligned - cur_off);
            cur_off = aligned;
        }
        WeightRef ref{};
        ref.offset = cur_off;
        ref.cols   = (uint32_t)tl.ne[0];
        ref.rows   = (uint32_t)(tl.n_dims >= 2 ? tl.ne[1] : 1);

        tmp_buf.resize(tl.nbytes);
        pread_exact(fds[tl.part_idx], tmp_buf.data(), tl.nbytes, tl.abs_offset);

        if (convert_f32_to_f16 && tl.qtype == QT_F32) {
            size_t n_elem = tl.nbytes / 4;
            const float* src = (const float*)tmp_buf.data();
            std::vector<uint16_t> hbuf(n_elem);
            for (size_t i = 0; i < n_elem; ++i) hbuf[i] = float_to_fp16(src[i]);
            ref.qtype  = QT_F16;
            ref.nbytes = n_elem * 2;
            write_exact(dfd, hbuf.data(), ref.nbytes);
        } else if (head_q4k && name == "output.weight" && tl.qtype == QT_Q6_K) {
            // Requantize the output head Q6_K -> Q4_K row by row (exact ggml refs).
            const size_t rows = tl.n_dims >= 2 ? tl.ne[1] : 1;
            const size_t cols = tl.ne[0];
            const size_t k_blocks = cols / 256;   // Q6_K blocks per row
            const size_t src_rb = 210 * k_blocks;
            const size_t dst_rb = 144 * k_blocks;
            std::vector<uint8_t> dst_buf(dst_rb);
            float xf[8 * 256];
            std::vector<float> xbig;
            float* xrow = xf;
            if (k_blocks > 8) { xbig.resize((size_t)k_blocks * 256); xrow = xbig.data(); }
            printf("Requantizing output.weight Q6_K -> Q4_K (%zu rows x %zu cols)\n",
                   rows, cols);
            for (size_t r = 0; r < rows; ++r) {
                const uint8_t* src_row = tmp_buf.data() + r * src_rb;
                uint8_t* dst_row = dst_buf.data();
                for (size_t b = 0; b < k_blocks; ++b) {
                    q6k_dequant_block(src_row + 210 * b, xrow + 256 * b);
                }
                for (size_t b = 0; b < k_blocks; ++b) {
                    q4k_quant_block(xrow + 256 * b, dst_row + 144 * b);
                }
                write_exact(dfd, dst_row, dst_rb);
            }
            ref.qtype  = QT_Q4_K;
            ref.nbytes = rows * dst_rb;
        } else {
            ref.qtype  = tl.qtype;
            ref.nbytes = tl.nbytes;
            write_exact(dfd, tmp_buf.data(), ref.nbytes);
        }
        cur_off += ref.nbytes;
        return ref;
    };

    printf("Packing resident dense weights into %s...\n", dense_path.c_str());
    hdr.hc_head_norm  = pack_weight("output_hc_norm.weight");
    hdr.hc_head_down  = pack_weight("output_hc_down.weight");
    hdr.hc_head_up    = pack_weight("output_hc_up.weight");
    hdr.output_weight = pack_weight("output.weight");

    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        auto& L = hdr.layers[il];
        std::string p = "blk." + std::to_string(il) + ".";

        L.hc_attn_norm        = pack_weight(p + "hc_attn_norm.weight");
        L.hc_attn_down_inject = pack_weight(p + "hc_attn_down_inject.weight");
        L.hc_attn_up          = pack_weight(p + "hc_attn_up.weight");
        L.hc_ffn_norm         = pack_weight(p + "hc_ffn_norm.weight");
        L.hc_ffn_down_inject  = pack_weight(p + "hc_ffn_down_inject.weight");
        L.hc_ffn_up           = pack_weight(p + "hc_ffn_up.weight");

        if (!is_full_attn_layer(il)) {
            L.wqkv_z         = pack_weight(p + "attn_qkv_gate.weight");
            L.ssm_beta_alpha = pack_weight(p + "ssm_beta_alpha.weight");
            L.ssm_conv1d     = pack_weight(p + "ssm_conv1d.weight");
            L.ssm_dt         = pack_weight(p + "ssm_dt.bias");
            L.ssm_a          = pack_weight(p + "ssm_a");
            L.ssm_norm       = pack_weight(p + "ssm_norm.weight");
            L.ssm_out        = pack_weight(p + "ssm_out.weight");
        } else {
            L.wq          = pack_weight(p + "attn_q.weight");
            L.wk          = pack_weight(p + "attn_k.weight");
            L.wv          = pack_weight(p + "attn_v.weight");
            L.wo          = pack_weight(p + "attn_output.weight");
            L.attn_q_norm = pack_weight(p + "attn_q_norm.weight");
            L.attn_k_norm = pack_weight(p + "attn_k_norm.weight");
            L.idx_q_proj  = pack_weight(p + "indexer.q_proj.weight");
            L.idx_k_proj  = pack_weight(p + "indexer.k_proj.weight");
            L.idx_q_norm  = pack_weight(p + "indexer.q_norm.weight");
            L.idx_k_norm  = pack_weight(p + "indexer.k_norm.weight");
        }

        if (il == Q4_PLE_LAYER) {
            L.ple_key        = pack_weight(p + "ple_key.weight");
            L.ple_value      = pack_weight(p + "ple_value.weight");
            L.ple_norm_key   = pack_weight(p + "ple_norm_key.weight");
            L.ple_norm_query = pack_weight(p + "ple_norm_query.weight");
            L.ple_norm_conv  = pack_weight(p + "ple_norm_conv.weight");
            L.ple_conv1d     = pack_weight(p + "ple_conv1d.weight");
        }

        L.ffn_gate_inp       = pack_weight(p + "ffn_gate_inp.weight", fp16_router);
        L.ffn_gate_inp_shexp = pack_weight(p + "ffn_gate_inp_shexp.weight");
        L.ffn_gate_shexp     = pack_weight(p + "ffn_gate_shexp.weight");
        L.ffn_up_shexp       = pack_weight(p + "ffn_up_shexp.weight");
        L.ffn_down_shexp     = pack_weight(p + "ffn_down_shexp.weight");
    }

    // Pad dense arena to 4096 bytes
    uint64_t aligned_dense = align_up(cur_off, 4096);
    if (aligned_dense > cur_off) {
        write_exact(dfd, zeros.data(), aligned_dense - cur_off);
        cur_off = aligned_dense;
    }
    hdr.dense_data_bytes = cur_off;

    // Write embedded compact BPE tokenizer section
    hdr.vocab_offset = hdr.dense_data_offset + hdr.dense_data_bytes;
    std::vector<uint8_t> vbuf;
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4);
        vbuf.insert(vbuf.end(), b, b + 4);
    };
    push_u32((uint32_t)meta.tokens.size());
    for (size_t i = 0; i < meta.tokens.size(); ++i) {
        uint32_t len = (uint32_t)meta.tokens[i].size();
        uint8_t  tt  = (i < meta.token_types.size()) ? (uint8_t)meta.token_types[i] : 1;
        push_u32(len);
        vbuf.push_back(tt);
        vbuf.insert(vbuf.end(), meta.tokens[i].begin(), meta.tokens[i].end());
    }
    push_u32((uint32_t)meta.merges.size());
    for (const auto& m : meta.merges) {
        uint32_t len = (uint32_t)m.size();
        push_u32(len);
        vbuf.insert(vbuf.end(), m.begin(), m.end());
    }
    hdr.vocab_bytes = vbuf.size();
    write_exact(dfd, vbuf.data(), vbuf.size());

    // Rewrite header at offset 0
    lseek(dfd, 0, SEEK_SET);
    write_exact(dfd, &hdr, sizeof(hdr));
    close(dfd);
    printf("Wrote %s: dense=%.2f MiB (%.3f GiB), vocab=%.2f MiB\n",
           dense_path.c_str(), hdr.dense_data_bytes / (1024.0*1024.0),
           hdr.dense_data_bytes / (1024.0*1024.0*1024.0),
           hdr.vocab_bytes / (1024.0*1024.0));

    // Pack all 40 * 256 experts into .orin_exp (streaming layer by layer to stay < 400 MiB RAM!)
    if (pack_exp) {
        std::string exp_path = out_prefix + ".orin_exp";
        int efd = open(exp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (efd < 0) { perror("open exp out"); return 1; }

        size_t one_gate_bytes = (size_t)Q4_N_FF_EXP * gu_row_bytes;
        size_t one_down_bytes = (size_t)Q4_N_EMBD   * down_row_bytes;
        std::vector<uint8_t> gate_layer(one_gate_bytes * Q4_N_EXPERT);
        std::vector<uint8_t> up_layer(one_gate_bytes * Q4_N_EXPERT);
        std::vector<uint8_t> down_layer(one_down_bytes * Q4_N_EXPERT);
        std::vector<uint8_t> exp_blob(hdr.exp_stride_bytes, 0);

        printf("Packing 40 layers x 256 experts into %s...\n", exp_path.c_str());
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            const auto& tg = get_t(p + "ffn_gate_exps.weight");
            const auto& tu = get_t(p + "ffn_up_exps.weight");
            const auto& td = get_t(p + "ffn_down_exps.weight");
            if (tg.qtype != hdr.exp_qtype || tu.qtype != hdr.exp_qtype || td.qtype != hdr.exp_qtype) {
                fprintf(stderr, "Layer %d expert qtype mismatch!\n", il);
                return 1;
            }
            pread_exact(fds[tg.part_idx], gate_layer.data(), gate_layer.size(), tg.abs_offset);
            pread_exact(fds[tu.part_idx], up_layer.data(),   up_layer.size(),   tu.abs_offset);
            pread_exact(fds[td.part_idx], down_layer.data(), down_layer.size(), td.abs_offset);

            for (int e = 0; e < Q4_N_EXPERT; ++e) {
                const uint8_t* g_e = gate_layer.data() + (size_t)e * one_gate_bytes;
                const uint8_t* u_e = up_layer.data()   + (size_t)e * one_gate_bytes;
                const uint8_t* d_e = down_layer.data() + (size_t)e * one_down_bytes;

                // Row-interleave W_gate[r] and W_up[r] for contiguous single-pass fused SwiGLU!
                uint8_t* dst = exp_blob.data();
                for (int r = 0; r < Q4_N_FF_EXP; ++r) {
                    std::memcpy(dst, g_e + (size_t)r * gu_row_bytes, gu_row_bytes);
                    dst += gu_row_bytes;
                    std::memcpy(dst, u_e + (size_t)r * gu_row_bytes, gu_row_bytes);
                    dst += gu_row_bytes;
                }
                std::memcpy(dst, d_e, one_down_bytes);
                // Any tail up to exp_stride_bytes stays zero
                write_exact(efd, exp_blob.data(), hdr.exp_stride_bytes);
            }
            if ((il + 1) % 8 == 0 || il == Q4_N_LAYERS - 1) {
                printf("  Packed layer %2d / %d\n", il + 1, Q4_N_LAYERS);
                fflush(stdout);
            }
        }
        close(efd);
        printf("Done packing %s!\n", exp_path.c_str());
    }

    for (int fd : fds) if (fd >= 0) close(fd);
    return 0;
}
