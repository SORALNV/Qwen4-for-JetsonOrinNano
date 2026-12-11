#pragma once

#include <cstdint>
#include <cstddef>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __half  orin_half;
typedef __half2 orin_half2;
#else
#include <cstring>
struct orin_half  { uint16_t bits; };
struct orin_half2 { uint16_t lo; uint16_t hi; };
#endif

namespace orin {

// ============================================================================
// Fixed Qwen4-35B-A3B (qwen4exp) Architectural Constants — Jetson Orin Nano 8GB
// ============================================================================
static constexpr int Q4_N_LAYERS         = 40;
static constexpr int Q4_N_EMBD           = 2048;
static constexpr int Q4_HC_MULT          = 4;
static constexpr int Q4_HC_DIM           = Q4_N_EMBD * Q4_HC_MULT; // 8192
static constexpr int Q4_HC_LOW_RANK      = 256;
static constexpr int Q4_N_HEAD           = 16;
static constexpr int Q4_N_HEAD_KV        = 2;
static constexpr int Q4_HEAD_DIM         = 256;
static constexpr int Q4_ROPE_DIM         = 64;
static constexpr float Q4_ROPE_FREQ_BASE = 10000000.0f;
static constexpr float Q4_RMS_EPS        = 1e-6f;

// Linear Attention (GDN) — layers where (il + 1) % 4 != 0 (30 layers)
static constexpr int Q4_SSM_CONV_K       = 4;
static constexpr int Q4_SSM_D_STATE      = 128;
static constexpr int Q4_SSM_N_K_HEADS    = 16;
static constexpr int Q4_SSM_N_V_HEADS    = 32;
static constexpr int Q4_SSM_D_INNER      = 4096; // 32 * 128
static constexpr int Q4_SSM_CONV_DIM     = 8192; // 16*128*2 + 32*128
static constexpr int Q4_SSM_QKVZ_DIM     = 12288; // 8192 + 4096

// Full Attention (QSA) — layers 3, 7, 11, ..., 39 (10 layers)
static constexpr int Q4_IDX_N_HEAD       = 4;
static constexpr int Q4_IDX_HEAD_DIM     = 128;
static constexpr int Q4_IDX_TOP_K        = 2048;
static constexpr int Q4_IDX_KPOOL        = 4;

// MoE FFN
static constexpr int Q4_N_EXPERT         = 256;
static constexpr int Q4_N_EXPERT_USED    = 8;
static constexpr int Q4_N_FF_EXP         = 512;
static constexpr int Q4_N_FF_SHEXP       = 512;

// PLE (Per-Layer N-Gram Embedding at layer 1 only)
static constexpr int Q4_PLE_LAYER        = 1;
static constexpr int Q4_PLE_NGRAM        = 3;
static constexpr int Q4_PLE_HEADS_PER_NG = 8;
static constexpr int Q4_PLE_N_HEADS      = 16;   // (3-1)*8
static constexpr int Q4_PLE_HEAD_DIM     = 128;
static constexpr int Q4_PLE_CONV_K       = 4;
static constexpr int Q4_PLE_HIST         = 9;    // (4-1)*3

static constexpr int Q4_N_VOCAB          = 248320;

static inline bool is_full_attn_layer(int il) {
    return ((il + 1) % 4) == 0;
}

static inline int full_attn_layer_idx(int il) {
    return il / 4; // 0..9 for il = 3, 7, ..., 39
}

static inline int gdn_layer_idx(int il) {
    return il - (il / 4); // 0..29 for recurrent layers
}

// ============================================================================
// GGML-Compatible Quantization Type Enum & Exact Block Layouts
// ============================================================================
enum QuantType : uint32_t {
    QT_F32    = 0,
    QT_F16    = 1,
    QT_Q4_0   = 2,
    QT_Q5_0   = 6,
    QT_Q8_0   = 8,
    QT_Q8_1   = 9,
    QT_Q2_K   = 10,
    QT_Q3_K   = 11,
    QT_Q4_K   = 12,
    QT_Q5_K   = 13,
    QT_Q6_K   = 14,
    QT_IQ4_NL = 20,
    QT_BF16   = 30,
};

static constexpr int QK_K = 256;
static constexpr int K_SCALE_SIZE = 12;

#pragma pack(push, 1)
struct block_q4_0 {
    orin_half d;
    uint8_t   qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 size");

struct block_q5_0 {
    orin_half d;
    uint8_t   qh[4];
    uint8_t   qs[16];
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 size");

struct block_iq4_nl {
    orin_half d;
    uint8_t   qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size");

struct block_q8_0 {
    orin_half d;
    int8_t    qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

// Orin-specialized internal activation block (40 B, 8-byte aligned):
// Exact FP32 scale `d` + exact 16-element integer sums `sum_lo` (0..15) and `sum_hi` (16..31).
// Eliminates ALL dp4a(0x01010101), __vsub4, and FP16->FP32 scale conversions in K-quant dot products.
struct alignas(8) block_q8_1 {
    float   d;       // 4B: exact FP32 scale = amax / 127.0f
    int16_t sum_lo;  // 2B: exact integer sum(qs[0..15])
    int16_t sum_hi;  // 2B: exact integer sum(qs[16..31])
    int8_t  qs[32];  // 32B: 8-byte aligned
};
static_assert(sizeof(block_q8_1) == 40, "block_q8_1 size");

struct block_q2_K {
    uint8_t    scales[16]; // low 4 bits: scale, high 4 bits: min
    uint8_t    qs[64];     // 2-bit quants
    orin_half2 dm;         // .x = d, .y = dmin
};
static_assert(sizeof(block_q2_K) == 84, "block_q2_K size");

struct block_q3_K {
    uint8_t   hmask[32];   // high bit of 3-bit quants
    uint8_t   qs[64];      // low 2 bits of 3-bit quants
    uint8_t   scales[12];  // 16 x 6-bit signed scales (offset by 32)
    orin_half d;
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K size");

struct block_q4_K {
    orin_half2 dm;         // .x = d, .y = dmin
    uint8_t    scales[12]; // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t    qs[128];    // 4-bit quants
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct block_q6_K {
    uint8_t   ql[128];     // lower 4 bits
    uint8_t   qh[64];      // upper 2 bits
    int8_t    scales[16];  // 8-bit signed scales
    orin_half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");
#pragma pack(pop)

static inline size_t qt_block_elems(QuantType t) {
    switch (t) {
        case QT_F32:    return 1;
        case QT_F16:    return 1;
        case QT_BF16:   return 1;
        case QT_Q4_0:   return 32;
        case QT_Q5_0:   return 32;
        case QT_IQ4_NL: return 32;
        case QT_Q8_0:   return 32;
        case QT_Q8_1:   return 32;
        case QT_Q2_K:   return 256;
        case QT_Q3_K:   return 256;
        case QT_Q4_K:   return 256;
        case QT_Q6_K:   return 256;
        default:        return 0;
    }
}

static inline size_t qt_block_bytes(QuantType t) {
    switch (t) {
        case QT_F32:    return 4;
        case QT_F16:    return 2;
        case QT_BF16:   return 2;
        case QT_Q4_0:   return 18;
        case QT_Q5_0:   return 22;
        case QT_IQ4_NL: return 18;
        case QT_Q8_0:   return 34;
        case QT_Q8_1:   return 36;
        case QT_Q2_K:   return 84;
        case QT_Q3_K:   return 110;
        case QT_Q4_K:   return 144;
        case QT_Q6_K:   return 210;
        default:        return 0;
    }
}

static inline size_t qt_row_bytes(QuantType t, size_t cols) {
    return (cols / qt_block_elems(t)) * qt_block_bytes(t);
}

// ============================================================================
// Packed Orin-Native Model Binary Format (.orin_dense + .orin_exp)
// ============================================================================
static constexpr uint32_t ORIN_MAGIC   = 0x344E524F; // "ORN4"
static constexpr uint32_t ORIN_VERSION = 1;

struct WeightRef {
    uint64_t  offset;   // byte offset inside dense arena (256-byte aligned)
    uint64_t  nbytes;
    uint32_t  qtype;    // QuantType
    uint32_t  rows;     // ne[1] (output features)
    uint32_t  cols;     // ne[0] (input features)
    uint32_t  pad;
};

struct LayerWeightsHeader {
    // Hyper-Connections (pre-attn and pre-ffn)
    WeightRef hc_attn_norm;        // [8192] F32
    WeightRef hc_attn_down_inject; // [260, 8192]
    WeightRef hc_attn_up;          // [8192, 256]
    WeightRef hc_ffn_norm;         // [8192] F32
    WeightRef hc_ffn_down_inject;  // [260, 8192]
    WeightRef hc_ffn_up;           // [8192, 256]

    // Linear Attention (GDN, if !full_attn)
    WeightRef wqkv_z;              // [12288, 2048]
    WeightRef ssm_beta_alpha;      // [64, 2048]
    WeightRef ssm_conv1d;          // [8192, 4] F32 (ggml [4, 8192])
    WeightRef ssm_dt;              // [32] F32
    WeightRef ssm_a;               // [32] F32
    WeightRef ssm_norm;            // [128] F32
    WeightRef ssm_out;             // [2048, 4096]

    // Full Attention + QSA Indexer (if full_attn)
    WeightRef wq;                  // [8192, 2048] (interleaved [Q(256), gate(256)] x 16)
    WeightRef wk;                  // [512, 2048]
    WeightRef wv;                  // [512, 2048]
    WeightRef wo;                  // [2048, 4096]
    WeightRef attn_q_norm;         // [256] F32
    WeightRef attn_k_norm;         // [256] F32
    WeightRef idx_q_proj;          // [512, 2048] BF16
    WeightRef idx_k_proj;          // [128, 2048] BF16
    WeightRef idx_q_norm;          // [128] F32
    WeightRef idx_k_norm;          // [128] F32

    // PLE (only valid for layer 1)
    WeightRef ple_key;             // [8192, 2048]
    WeightRef ple_value;           // [2048, 2048]
    WeightRef ple_norm_key;        // [8192] F32
    WeightRef ple_norm_query;      // [8192] F32
    WeightRef ple_norm_conv;       // [8192] F32
    WeightRef ple_conv1d;          // [8192, 4] F16 (ggml [4, 8192])

    // MoE Router + Shared Expert
    WeightRef ffn_gate_inp;        // [256, 2048] F16 (converted from F32) or F32
    WeightRef ffn_gate_inp_shexp;  // [2048] F32
    WeightRef ffn_gate_shexp;      // [512, 2048]
    WeightRef ffn_up_shexp;        // [512, 2048]
    WeightRef ffn_down_shexp;      // [2048, 512]
};

struct OrinDenseHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_vocab;

    // External O_DIRECT tensor locations (in original GGUF file(s))
    char     tok_embd_path[512];
    uint64_t tok_embd_offset;
    uint32_t tok_embd_qtype;
    uint32_t tok_embd_row_bytes;

    char     ple_path[512];
    uint64_t ple_offset;
    uint32_t ple_qtype;
    uint32_t ple_row_bytes;
    float    ple_scale;            // 1.0f if absent
    uint32_t ple_eos_token_id;
    uint32_t ple_image_token_id;
    uint32_t pad0;
    uint64_t ple_multipliers[3];
    uint32_t ple_head_offsets[16];
    uint32_t ple_head_vocab_sizes[16];

    // Expert pack metadata (.orin_exp)
    uint32_t exp_qtype;            // QT_Q3_K, QT_Q4_K, QT_Q2_K, QT_Q4_0
    uint32_t exp_gate_up_bytes;    // 512 * 2 * qt_row_bytes(exp_qtype, 2048) (row-interleaved!)
    uint32_t exp_down_bytes;       // 2048 * qt_row_bytes(exp_qtype, 512)
    uint32_t exp_stride_bytes;     // 4096-aligned total size per expert

    // Dense arena size
    uint64_t dense_data_offset;    // 4096-aligned start of dense weights in file
    uint64_t dense_data_bytes;     // total bytes of dense weights arena

    // Head weights (in dense arena)
    WeightRef hc_head_norm;        // [8192] F32
    WeightRef hc_head_down;        // [256, 8192]
    WeightRef hc_head_up;          // [8192, 256]
    WeightRef output_weight;       // [248320, 2048]

    LayerWeightsHeader layers[Q4_N_LAYERS];

    // Embedded BPE tokenizer section (located after dense_data_offset + dense_data_bytes)
    uint64_t vocab_offset;
    uint64_t vocab_bytes;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t pad1;
    uint32_t pad2;
};

// ============================================================================
// Zero-Copy Pinned Host-Device Router Mailbox (Eliminates cudaDeviceSynchronize)
// ============================================================================
struct alignas(64) PinnedRouterMailbox {
    volatile uint32_t seq;          // written last by GPU after __threadfence_system()
    int32_t           ids[8];       // top-8 expert indices (0..255)
    float             weights[8];   // normalized softmax weights (sum == 1.0f)
};

// Batch descriptor passed by value to fused MoE kernels (max 8 experts per launch)
struct ExpertBatchDesc {
    const void* expert_ptrs[8];     // device pointers to packed [gate_up_interleaved | down]
    float       weights[8];         // normalized router weights
    int         count;              // 1..8
};

// Token batch descriptor for single-expert batched MoE prefill (max 8 distinct tokens per launch)
struct MoeTokenBatch {
    uint16_t tok_idx[8];            // distinct token indices inside chunk [0..B-1]
    float    weights[8];            // normalized router weights for this expert
    int      count;                 // 1..8
};

} // namespace orin
