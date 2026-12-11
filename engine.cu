#include "orin_types.hpp"
#include "kernels_quant.cuh"
#include "kernels_ops.cuh"
#include "expert_cache.hpp"
#include "tokenizer.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <vector>
#include <deque>
#include <string>
#include <algorithm>

namespace orin {

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

struct StepProfile {
    double total_ms = 0;
    double router_wait_ms = 0;
    double io_wait_ms = 0;
    double ple_wait_ms = 0;
    double head_ms = 0;
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    int     pos       = 0;
    int32_t prev1_tok = -1;
    int32_t prev2_tok = -1;
    std::vector<float> conv_states;
    std::vector<float> ssm_states;
    std::vector<float> ple_state;
    std::vector<float> idx_k_raw;
    bool valid() const { return pos > 0 && (int)tokens.size() == pos; }
    void clear() { tokens.clear(); pos = 0; prev1_tok = -1; prev2_tok = -1; }
};

class OrinEngine {
public:
    OrinDenseHeader hdr{};
    BpeTokenizer    tokenizer;
    OrinExpertCache cache;

    int max_ctx_ = 4096;
    cudaStream_t stream_ = nullptr;

    // Zero-copy resident dense weights arena (93.4 GB/s!)
    uint8_t* dense_host_ = nullptr;
    uint8_t* dense_dev_  = nullptr;
    size_t   dense_bytes_ = 0;

    // Pinned zero-copy mailboxes (no cudaDeviceSynchronize!)
    PinnedRouterMailbox* mailbox_host_ = nullptr;
    PinnedRouterMailbox* mailbox_dev_  = nullptr;
    uint32_t             router_seq_   = 0;

    int32_t* argmax_host_ = nullptr;
    int32_t* argmax_dev_  = nullptr;

    // Activation scratchpads (single static cudaMalloc arena!)
    float*      d_inp_embd_      = nullptr; // [2048]
    float*      d_res_hc_        = nullptr; // [8192]
    float*      d_xn_            = nullptr; // [8192]
    block_q8_1* d_xn_q8_         = nullptr; // [256]
    float*      d_lo_inject_     = nullptr; // [260]
    float*      d_lo_silu_       = nullptr; // [256]
    block_q8_1* d_lo_q8_         = nullptr; // [8]
    float*      d_hc_gate_       = nullptr; // [8192]
    float*      d_cur_           = nullptr; // [2048]
    block_q8_1* d_cur_q8_        = nullptr; // [64]
    float*      d_block_out_     = nullptr; // [2048]
    float*      d_moe_out_       = nullptr; // [2048]
    block_q8_1* d_shexp_h_q8_    = nullptr; // [16]
    block_q8_1* d_moe_h_q8_      = nullptr; // [128]

    // GDN scratch
    float*      d_qkvz_          = nullptr; // [12288]
    float*      d_ba_            = nullptr; // [64]
    float*      d_scratch_qkv_   = nullptr; // [8192]
    float*      d_attn_out_      = nullptr; // [4096]
    block_q8_1* d_attn_out_q8_   = nullptr; // [128]

    // QSA scratch
    float*      d_qcur_full_     = nullptr; // [8192]
    float*      d_kcur_          = nullptr; // [512]
    float*      d_vcur_          = nullptr; // [512]
    float*      d_Q_             = nullptr; // [4096]
    float*      d_qgate_         = nullptr; // [4096]
    float*      d_idx_k_raw_cur_ = nullptr; // [128]
    float*      d_idx_q_raw_cur_ = nullptr; // [512]
    int32_t*    d_sel_pools_     = nullptr; // [512]

    // PLE scratch
    float*      d_ple_emb_       = nullptr; // [2048]
    block_q8_1* d_ple_q8_        = nullptr; // [64]
    float*      d_ple_key_proj_  = nullptr; // [8192]
    float*      d_ple_val_proj_  = nullptr; // [2048]

    // Output logits
    float*      d_logits_        = nullptr; // [248320]

    // Recurrent & KV states
    float*  d_conv_states_ = nullptr; // [30, 8192, 3] F32 (~2.8 MiB)
    float*  d_ssm_states_  = nullptr; // [30, 32, 128, 128] F32 (~60 MiB)
    float*  d_ple_state_   = nullptr; // [8192, 9] F32 (~0.28 MiB)
    __half* d_k_cache_     = nullptr; // [10, max_ctx, 2, 256] F16 (~40 MiB @ 4096)
    __half* d_v_cache_     = nullptr; // [10, max_ctx, 2, 256] F16 (~40 MiB @ 4096)
    float*  d_idx_k_raw_   = nullptr; // [10, 4, 128] F32 circular buffer (20 KiB!)
    __half* d_idx_k_pool_  = nullptr; // [10, max_ctx/4 + 1, 128] F16 (~2.5 MiB @ 4096)

    // Batched Prefill scratchpads (B_MAX = 512, B_SUB = 32 -> ~32.5 MiB total!)
    static constexpr int PREFILL_B_MAX = 512;
    static constexpr int PREFILL_B_SUB = 32;
    uint8_t*    d_tok_raw_b_        = nullptr; // [B_MAX * tok_row_b_]
    float*      d_res_hc_b_         = nullptr; // [B_MAX, 8192]
    float*      d_cur_b_            = nullptr; // [B_MAX, 2048]
    block_q8_1* d_cur_q8_b_         = nullptr; // [B_MAX, 64]
    float*      d_moe_out_b_        = nullptr; // [B_MAX, 2048]
    float*      d_lo_inject_b_      = nullptr; // [B_MAX, 260]
    float*      d_router_logits_b_  = nullptr; // [B_SUB, 256]
    int32_t*    h_router_ids_b_     = nullptr; // mapped pinned [B_MAX, 8]
    int32_t*    d_router_ids_b_     = nullptr;
    float*      h_router_w_b_       = nullptr; // mapped pinned [B_MAX, 8]
    float*      d_router_w_b_       = nullptr;

    // Sub-tile (B_SUB = 32) scratchpads
    float*      d_sub_xn_           = nullptr; // [B_SUB, 8192]
    block_q8_1* d_sub_xn_q8_        = nullptr; // [B_SUB, 256]
    float*      d_sub_lo_inject_    = nullptr; // [B_SUB, 260]
    float*      d_sub_lo_silu_      = nullptr; // [B_SUB, 256]
    block_q8_1* d_sub_lo_q8_        = nullptr; // [B_SUB, 8]
    float*      d_sub_hc_gate_      = nullptr; // [B_SUB, 8192]
    float*      d_sub_cur_          = nullptr; // [B_SUB, 2048]
    block_q8_1* d_sub_cur_q8_       = nullptr; // [B_SUB, 64]
    float*      d_sub_block_out_    = nullptr; // [B_SUB, 2048]
    float*      d_sub_qkvz_         = nullptr; // [B_SUB, 12288]
    float*      d_sub_ba_           = nullptr; // [B_SUB, 64]
    float*      d_sub_attn_out_     = nullptr; // [B_SUB, 4096]
    block_q8_1* d_sub_attn_out_q8_  = nullptr; // [B_SUB, 128]
    float*      d_sub_qcur_full_    = nullptr; // [B_SUB, 8192]
    float*      d_sub_kcur_         = nullptr; // [B_SUB, 512]
    float*      d_sub_vcur_         = nullptr; // [B_SUB, 512]
    float*      d_sub_idx_k_raw_    = nullptr; // [B_SUB, 128]
    float*      d_sub_idx_q_raw_    = nullptr; // [B_SUB, 512]
    float*      d_sub_ple_emb_      = nullptr; // [B_SUB, 2048]
    block_q8_1* d_sub_ple_q8_       = nullptr; // [B_SUB, 64]
    float*      d_sub_ple_key_      = nullptr; // [B_SUB, 8192]
    float*      d_sub_ple_val_      = nullptr; // [B_SUB, 2048]

    cudaEvent_t prefill_ring_ev_[OrinExpertCache::PREFILL_RING_SLOTS] = {};

    // Prefix state reuse & recurrent checkpoints (set enable_prefix_cache_ = true before init() for server!)
    bool                 enable_prefix_cache_ = false;
    std::vector<int32_t> history_tokens_;   // exact token sequence currently reflected in GPU recurrent+KV state
    std::vector<int32_t> kv_valid_tokens_;  // exact token sequence whose KV+idx_k_pool entries are intact on GPU
    PrefixSnapshot       sys_snap_;
    PrefixSnapshot       turn_snap_;

    // CUDA Graphs for zero-overhead dense layer & head dispatch
    bool            use_graphs_ = true;
    int             prefetch_k_ = 0; // 0 = off, 1..2 = pre-attention speculative expert prefetch count
    cudaGraphExec_t gdn_pre_moe_graph_[Q4_N_LAYERS] = {}; // Pre-Attn HC + GDN + Post-Attn HC + Pre-FFN HC + Router + Shexp
    cudaGraphExec_t gdn_pre_attn_graph_[Q4_N_LAYERS] = {}; // When prefetch_k_>0: Pre-Attn HC + Spec Router
    cudaGraphExec_t gdn_post_pred_graph_[Q4_N_LAYERS] = {}; // When prefetch_k_>0: GDN + Post-Attn HC + Pre-FFN HC + Real Router + Shexp
    cudaGraphExec_t post_attn_moe_graph_[Q4_N_LAYERS] = {}; // For Full-Attn + PLE layers: Post-Attn HC + Pre-FFN HC + Router + Shexp
    cudaGraphExec_t head_greedy_graph_ = nullptr;
    cudaGraphExec_t head_logits_graph_ = nullptr;

    // Sequence state
    int     pos_ = 0;
    int32_t prev1_tok_ = -1;
    int32_t prev2_tok_ = -1;

    inline const void* wptr(const WeightRef& r) const {
        return dense_dev_ + r.offset;
    }

    bool init(const std::string& prefix, int max_ctx, int max_slots, int reserve_mb) {
        max_ctx_ = max_ctx;
        std::string dense_path = prefix + ".orin_dense";
        std::string exp_path   = prefix + ".orin_exp";

        int fd = open(dense_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "Failed to open %s (%m)\n", dense_path.c_str());
            return false;
        }
        if (pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) || hdr.magic != ORIN_MAGIC) {
            fprintf(stderr, "Invalid .orin_dense header in %s\n", dense_path.c_str());
            close(fd);
            return false;
        }

        // Load tokenizer vocab from .orin_dense
        {
            std::vector<uint8_t> vbuf(hdr.vocab_bytes);
            size_t done = 0;
            while (done < vbuf.size()) {
                ssize_t r = pread(fd, vbuf.data() + done, vbuf.size() - done, (off_t)(hdr.vocab_offset + done));
                if (r <= 0) { fprintf(stderr, "Failed reading vocab\n"); close(fd); return false; }
                done += (size_t)r;
            }
            if (!tokenizer.load_from_buffer(vbuf.data(), vbuf.size())) {
                fprintf(stderr, "Failed parsing embedded tokenizer\n");
                close(fd);
                return false;
            }
        }

        // Allocate dense weights directly into zero-copy posix_memalign + cudaHostRegister(Mapped) (93.4 GB/s!)
        dense_bytes_ = (size_t)hdr.dense_data_bytes;
        if (posix_memalign((void**)&dense_host_, 4096, dense_bytes_) != 0) {
            fprintf(stderr, "posix_memalign dense failed\n");
            close(fd);
            return false;
        }
        {
            size_t done = 0;
            while (done < dense_bytes_) {
                ssize_t r = pread(fd, dense_host_ + done, dense_bytes_ - done, (off_t)(hdr.dense_data_offset + done));
                if (r <= 0) { fprintf(stderr, "Failed reading dense weights\n"); close(fd); return false; }
                done += (size_t)r;
            }
        }
        close(fd);

        // Initialize CUDA stream (with spin-wait schedule for minimum latency!)
        CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

        CUDA_CHECK(cudaHostRegister(dense_host_, dense_bytes_, cudaHostRegisterMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&dense_dev_, dense_host_, 0));
        printf("[OrinEngine] Dense weights zero-copy mapped: %.2f MiB (%.3f GiB)\n",
               dense_bytes_ / (1024.0*1024.0), dense_bytes_ / (1024.0*1024.0*1024.0));

        // Pinned router mailbox + argmax
        CUDA_CHECK(cudaHostAlloc((void**)&mailbox_host_, sizeof(PinnedRouterMailbox), cudaHostAllocMapped));
        std::memset((void*)mailbox_host_, 0, sizeof(PinnedRouterMailbox));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&mailbox_dev_, (void*)mailbox_host_, 0));

        CUDA_CHECK(cudaHostAlloc((void**)&argmax_host_, sizeof(int32_t), cudaHostAllocMapped));
        *argmax_host_ = 0;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&argmax_dev_, (void*)argmax_host_, 0));

        // Allocate scratchpads & KV/SSM states BEFORE expert cache so MemAvailable reflects exact remaining RAM!
        CUDA_CHECK(cudaMalloc(&d_inp_embd_,      Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_res_hc_,        Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xn_,            Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xn_q8_,         (Q4_HC_DIM / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_lo_inject_,     (Q4_HC_LOW_RANK + Q4_HC_MULT) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lo_silu_,       Q4_HC_LOW_RANK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lo_q8_,         (Q4_HC_LOW_RANK / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_hc_gate_,       Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_,           Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_q8_,        (Q4_N_EMBD / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_block_out_,     Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_out_,       Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_shexp_h_q8_,    (Q4_N_FF_SHEXP / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_moe_h_q8_,      8 * (Q4_N_FF_EXP / 32) * sizeof(block_q8_1)));

        CUDA_CHECK(cudaMalloc(&d_qkvz_,          Q4_SSM_QKVZ_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ba_,            64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch_qkv_,   Q4_SSM_CONV_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn_out_,      Q4_SSM_D_INNER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_attn_out_q8_,   (Q4_SSM_D_INNER / 32) * sizeof(block_q8_1)));

        CUDA_CHECK(cudaMalloc(&d_qcur_full_,     Q4_N_HEAD * 2 * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kcur_,          Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vcur_,          Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Q_,             Q4_N_HEAD * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qgate_,         Q4_N_HEAD * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_raw_cur_, Q4_IDX_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_idx_q_raw_cur_, Q4_IDX_N_HEAD * Q4_IDX_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel_pools_,     (Q4_IDX_TOP_K / Q4_IDX_KPOOL) * sizeof(int32_t)));

        CUDA_CHECK(cudaMalloc(&d_ple_emb_,       Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ple_q8_,        (Q4_N_EMBD / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_ple_key_proj_,  Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ple_val_proj_,  Q4_N_EMBD * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_logits_,        Q4_N_VOCAB * sizeof(float)));

        // States
        CUDA_CHECK(cudaMalloc(&d_conv_states_, 30ULL * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ssm_states_,  30ULL * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ple_state_,   (size_t)Q4_HC_DIM * Q4_PLE_HIST * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k_cache_,     10ULL * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_,     10ULL * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_raw_,   10ULL * Q4_IDX_KPOOL * Q4_IDX_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_pool_,  10ULL * (max_ctx_ / Q4_IDX_KPOOL + 1) * Q4_IDX_HEAD_DIM * sizeof(__half)));

        // Batched prefill scratchpads
        CUDA_CHECK(cudaMalloc(&d_tok_raw_b_,       (size_t)PREFILL_B_MAX * hdr.tok_embd_row_bytes));
        CUDA_CHECK(cudaMalloc(&d_res_hc_b_,        (size_t)PREFILL_B_MAX * Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_b_,           (size_t)PREFILL_B_MAX * Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_q8_b_,        (size_t)PREFILL_B_MAX * (Q4_N_EMBD / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_moe_out_b_,       (size_t)PREFILL_B_MAX * Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lo_inject_b_,     (size_t)PREFILL_B_MAX * (Q4_HC_LOW_RANK + Q4_HC_MULT) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_router_logits_b_, (size_t)PREFILL_B_SUB * Q4_N_EXPERT * sizeof(float)));
        CUDA_CHECK(cudaHostAlloc((void**)&h_router_ids_b_, (size_t)PREFILL_B_MAX * 8 * sizeof(int32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_router_ids_b_, h_router_ids_b_, 0));
        CUDA_CHECK(cudaHostAlloc((void**)&h_router_w_b_,   (size_t)PREFILL_B_MAX * 8 * sizeof(float),   cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_router_w_b_, h_router_w_b_, 0));

        CUDA_CHECK(cudaMalloc(&d_sub_xn_,          (size_t)PREFILL_B_SUB * Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_xn_q8_,       (size_t)PREFILL_B_SUB * (Q4_HC_DIM / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_sub_lo_inject_,   (size_t)PREFILL_B_SUB * (Q4_HC_LOW_RANK + Q4_HC_MULT) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_lo_silu_,     (size_t)PREFILL_B_SUB * Q4_HC_LOW_RANK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_lo_q8_,       (size_t)PREFILL_B_SUB * (Q4_HC_LOW_RANK / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_sub_hc_gate_,     (size_t)PREFILL_B_SUB * Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_cur_,         (size_t)PREFILL_B_SUB * Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_cur_q8_,      (size_t)PREFILL_B_SUB * (Q4_N_EMBD / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_sub_block_out_,   (size_t)PREFILL_B_SUB * Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_qkvz_,        (size_t)PREFILL_B_SUB * Q4_SSM_QKVZ_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_ba_,          (size_t)PREFILL_B_SUB * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_attn_out_,    (size_t)PREFILL_B_SUB * Q4_SSM_D_INNER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_attn_out_q8_, (size_t)PREFILL_B_SUB * (Q4_SSM_D_INNER / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_sub_qcur_full_,   (size_t)PREFILL_B_SUB * Q4_N_HEAD * 2 * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_kcur_,        (size_t)PREFILL_B_SUB * Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_vcur_,        (size_t)PREFILL_B_SUB * Q4_N_HEAD_KV * Q4_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_idx_k_raw_,   (size_t)PREFILL_B_SUB * Q4_IDX_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_idx_q_raw_,   (size_t)PREFILL_B_SUB * Q4_IDX_N_HEAD * Q4_IDX_HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_ple_emb_,     (size_t)PREFILL_B_SUB * Q4_N_EMBD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_ple_q8_,      (size_t)PREFILL_B_SUB * (Q4_N_EMBD / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_sub_ple_key_,     (size_t)PREFILL_B_SUB * Q4_HC_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sub_ple_val_,     (size_t)PREFILL_B_SUB * Q4_N_EMBD * sizeof(float)));

        for (int i = 0; i < OrinExpertCache::PREFILL_RING_SLOTS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&prefill_ring_ev_[i], cudaEventDisableTiming));
        }

        // Pre-allocate prefix snapshots BEFORE cache.init() so MemAvailable accounts for them!
        if (enable_prefix_cache_) {
            auto prealloc_snap = [](PrefixSnapshot& s) {
                s.conv_states.assign(30ULL * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1), 0.0f);
                s.ssm_states.assign(30ULL * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE, 0.0f);
                s.ple_state.assign((size_t)Q4_HC_DIM * Q4_PLE_HIST, 0.0f);
                s.idx_k_raw.assign(10ULL * Q4_IDX_KPOOL * Q4_IDX_HEAD_DIM, 0.0f);
                s.clear();
            };
            prealloc_snap(sys_snap_);
            prealloc_snap(turn_snap_);
        }

        reset_state();

        // Now initialize GPU-resident zero-copy expert cache using remaining available RAM!
        if (!cache.init(hdr, exp_path, max_slots, reserve_mb)) {
            return false;
        }
        return true;
    }

    void reset_state() {
        cache.drain_spec_prefetch();
        CUDA_CHECK(cudaMemsetAsync(d_conv_states_, 0, 30ULL * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1) * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_ssm_states_,  0, 30ULL * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_ple_state_,   0, (size_t)Q4_HC_DIM * Q4_PLE_HIST * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_idx_k_raw_,   0, 10ULL * Q4_IDX_KPOOL * Q4_IDX_HEAD_DIM * sizeof(float), stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        pos_ = 0;
        prev1_tok_ = -1;
        prev2_tok_ = -1;
        history_tokens_.clear();
        kv_valid_tokens_.clear();
    }

    void save_snapshot(PrefixSnapshot& snap) {
        if (!enable_prefix_cache_) return;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        snap.tokens    = history_tokens_;
        snap.pos       = pos_;
        snap.prev1_tok = prev1_tok_;
        snap.prev2_tok = prev2_tok_;
        CUDA_CHECK(cudaMemcpy(snap.conv_states.data(), d_conv_states_, snap.conv_states.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.ssm_states.data(),  d_ssm_states_,  snap.ssm_states.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.ple_state.data(),   d_ple_state_,   snap.ple_state.size()   * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.idx_k_raw.data(),   d_idx_k_raw_,   snap.idx_k_raw.size()   * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void restore_snapshot(const PrefixSnapshot& snap) {
        cache.drain_spec_prefetch();
        CUDA_CHECK(cudaMemcpyAsync(d_conv_states_, snap.conv_states.data(), snap.conv_states.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ssm_states_,  snap.ssm_states.data(),  snap.ssm_states.size()  * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_state_,   snap.ple_state.data(),   snap.ple_state.size()   * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_idx_k_raw_,   snap.idx_k_raw.data(),   snap.idx_k_raw.size()   * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        history_tokens_ = snap.tokens;
        pos_            = snap.pos;
        prev1_tok_      = snap.prev1_tok;
        prev2_tok_      = snap.prev2_tok;
        // Truncate kv_valid_tokens_ to snap.pos because subsequent tokens will overwrite [snap.pos ..]
        if (kv_valid_tokens_.size() > (size_t)snap.pos) {
            kv_valid_tokens_.resize((size_t)snap.pos);
        }
    }

    static bool is_strict_prefix(const std::vector<int32_t>& pre, const std::vector<int32_t>& full) {
        if (pre.empty() || pre.size() >= full.size()) return false;
        return std::equal(pre.begin(), pre.end(), full.begin());
    }

    static bool is_prefix_or_eq(const std::vector<int32_t>& pre, const std::vector<int32_t>& full) {
        if (pre.empty() || pre.size() > full.size()) return false;
        return std::equal(pre.begin(), pre.end(), full.begin());
    }

    // Prepare GPU state for `prompt_tokens` by reusing live history or snapshots.
    // Returns the number of already-processed prefix tokens (start index for prefill).
    int prepare_prefix(const std::vector<int32_t>& prompt_tokens) {
        // 1. Best case (common Turn 2+ tool loop): live GPU state is an exact strict prefix! (0 ms)
        if (is_strict_prefix(history_tokens_, prompt_tokens)) {
            return (int)history_tokens_.size();
        }
        // 2. Check turn_snap_ and sys_snap_ (only valid if KV cache on GPU still matches their prefix!)
        if (enable_prefix_cache_) {
            const PrefixSnapshot* best = nullptr;
            auto consider = [&](const PrefixSnapshot& s) {
                if (s.valid() &&
                    is_strict_prefix(s.tokens, prompt_tokens) &&
                    is_prefix_or_eq(s.tokens, kv_valid_tokens_)) {
                    if (!best || s.pos > best->pos) best = &s;
                }
            };
            consider(turn_snap_);
            consider(sys_snap_);
            if (best) {
                restore_snapshot(*best);
                return best->pos;
            }
        }
        // 3. Cold start
        reset_state();
        return 0;
    }

    void destroy() {
        cache.destroy();
        if (dense_host_) { cudaHostUnregister(dense_host_); free(dense_host_); dense_host_ = dense_dev_ = nullptr; }
        if (mailbox_host_) cudaFreeHost(mailbox_host_);
        if (argmax_host_)  cudaFreeHost(argmax_host_);
        if (h_router_ids_b_) cudaFreeHost(h_router_ids_b_);
        if (h_router_w_b_)   cudaFreeHost(h_router_w_b_);
        cudaFree(d_inp_embd_); cudaFree(d_res_hc_); cudaFree(d_xn_); cudaFree(d_xn_q8_);
        cudaFree(d_lo_inject_); cudaFree(d_lo_silu_); cudaFree(d_lo_q8_); cudaFree(d_hc_gate_);
        cudaFree(d_cur_); cudaFree(d_cur_q8_); cudaFree(d_block_out_); cudaFree(d_moe_out_);
        cudaFree(d_shexp_h_q8_); cudaFree(d_moe_h_q8_);
        cudaFree(d_qkvz_); cudaFree(d_ba_); cudaFree(d_scratch_qkv_); cudaFree(d_attn_out_); cudaFree(d_attn_out_q8_);
        cudaFree(d_qcur_full_); cudaFree(d_kcur_); cudaFree(d_vcur_); cudaFree(d_Q_); cudaFree(d_qgate_);
        cudaFree(d_idx_k_raw_cur_); cudaFree(d_idx_q_raw_cur_); cudaFree(d_sel_pools_);
        cudaFree(d_ple_emb_); cudaFree(d_ple_q8_); cudaFree(d_ple_key_proj_); cudaFree(d_ple_val_proj_);
        cudaFree(d_logits_);
        cudaFree(d_conv_states_); cudaFree(d_ssm_states_); cudaFree(d_ple_state_);
        cudaFree(d_k_cache_); cudaFree(d_v_cache_); cudaFree(d_idx_k_raw_); cudaFree(d_idx_k_pool_);
        cudaFree(d_tok_raw_b_); cudaFree(d_res_hc_b_); cudaFree(d_cur_b_); cudaFree(d_cur_q8_b_);
        cudaFree(d_moe_out_b_); cudaFree(d_lo_inject_b_); cudaFree(d_router_logits_b_);
        cudaFree(d_sub_xn_); cudaFree(d_sub_xn_q8_); cudaFree(d_sub_lo_inject_);
        cudaFree(d_sub_lo_silu_); cudaFree(d_sub_lo_q8_); cudaFree(d_sub_hc_gate_);
        cudaFree(d_sub_cur_); cudaFree(d_sub_cur_q8_); cudaFree(d_sub_block_out_);
        cudaFree(d_sub_qkvz_); cudaFree(d_sub_ba_); cudaFree(d_sub_attn_out_); cudaFree(d_sub_attn_out_q8_);
        cudaFree(d_sub_qcur_full_); cudaFree(d_sub_kcur_); cudaFree(d_sub_vcur_);
        cudaFree(d_sub_idx_k_raw_); cudaFree(d_sub_idx_q_raw_);
        cudaFree(d_sub_ple_emb_); cudaFree(d_sub_ple_q8_); cudaFree(d_sub_ple_key_); cudaFree(d_sub_ple_val_);
        for (int i = 0; i < OrinExpertCache::PREFILL_RING_SLOTS; ++i) {
            if (prefill_ring_ev_[i]) cudaEventDestroy(prefill_ring_ev_[i]);
        }
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            if (gdn_pre_moe_graph_[il]) cudaGraphExecDestroy(gdn_pre_moe_graph_[il]);
            if (gdn_pre_attn_graph_[il]) cudaGraphExecDestroy(gdn_pre_attn_graph_[il]);
            if (gdn_post_pred_graph_[il]) cudaGraphExecDestroy(gdn_post_pred_graph_[il]);
            if (post_attn_moe_graph_[il]) cudaGraphExecDestroy(post_attn_moe_graph_[il]);
        }
        if (head_greedy_graph_) cudaGraphExecDestroy(head_greedy_graph_);
        if (head_logits_graph_) cudaGraphExecDestroy(head_logits_graph_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void dump_tensor_stats(FILE* f, int step, const char* name, const float* d_ptr, int n) {
        if (!f) return;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<float> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        double sq = 0;
        float mn = h[0], mx = h[0];
        for (int i = 0; i < n; ++i) {
            sq += (double)h[i] * h[i];
            if (h[i] < mn) mn = h[i];
            if (h[i] > mx) mx = h[i];
        }
        fprintf(f, "step=%d %-24s [%d] rms=%.6f min=%.5f max=%.5f first4=[%.5f,%.5f,%.5f,%.5f]\n",
                step, name, n, sqrt(sq / n), mn, mx,
                n > 0 ? h[0] : 0, n > 1 ? h[1] : 0, n > 2 ? h[2] : 0, n > 3 ? h[3] : 0);
        fflush(f);
    }

    void enqueue_gdn_pre_attn_spec(int il, uint32_t seq_id) {
        const auto& L = hdr.layers[il];
        launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(L.hc_attn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.hc_attn_down_inject), (QuantType)L.hc_attn_down_inject.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(L.hc_attn_up), (QuantType)L.hc_attn_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
        // Speculative pre-attention router prediction (14 us!)
        launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, seq_id, stream_);
    }

    void enqueue_gdn_post_pred(int il, uint32_t seq_id) {
        const auto& L = hdr.layers[il];
        int gidx = gdn_layer_idx(il);
        float* conv_st = d_conv_states_ + (size_t)gidx * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1);
        float* ssm_st  = d_ssm_states_  + (size_t)gidx * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE;

        launch_mmvq(wptr(L.wqkv_z), (QuantType)L.wqkv_z.qtype,
                    d_cur_, d_cur_q8_, d_qkvz_, Q4_SSM_QKVZ_DIM, Q4_N_EMBD, 1.0f, false, stream_);
        launch_mmvq(wptr(L.ssm_beta_alpha), (QuantType)L.ssm_beta_alpha.qtype,
                    d_cur_, d_cur_q8_, d_ba_, 64, Q4_N_EMBD, 1.0f, false, stream_);
        launch_gdn_fused_decode(
            d_qkvz_, d_ba_, conv_st,
            (const float*)wptr(L.ssm_conv1d),
            (const float*)wptr(L.ssm_dt),
            (const float*)wptr(L.ssm_a),
            (const float*)wptr(L.ssm_norm),
            ssm_st, d_scratch_qkv_, d_attn_out_, d_attn_out_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.ssm_out), (QuantType)L.ssm_out.qtype,
                    d_attn_out_, d_attn_out_q8_, d_block_out_, Q4_N_EMBD, Q4_SSM_D_INNER, 1.0f, false, stream_);

        launch_hc_combine_rmsnorm_q8(d_res_hc_, d_block_out_, d_lo_inject_ + Q4_HC_LOW_RANK,
                                     (const float*)wptr(L.hc_ffn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.hc_ffn_down_inject), (QuantType)L.hc_ffn_down_inject.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(L.hc_ffn_up), (QuantType)L.hc_ffn_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);

        launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, seq_id, stream_);
        launch_shared_expert_fused(
            wptr(L.ffn_gate_shexp), (QuantType)L.ffn_gate_shexp.qtype,
            wptr(L.ffn_up_shexp),   (QuantType)L.ffn_up_shexp.qtype,
            wptr(L.ffn_down_shexp), (QuantType)L.ffn_down_shexp.qtype,
            (const float*)wptr(L.ffn_gate_inp_shexp),
            d_cur_, d_cur_q8_, d_shexp_h_q8_, d_moe_out_, false, stream_);
    }

    void wait_router_mailbox(uint32_t expected_seq, int il, double& router_wait_ms, int32_t ids_out[8], float w_out[8]) {
        auto tw0 = std::chrono::steady_clock::now();
        uint64_t spins = 0;
        while (__atomic_load_n(&mailbox_host_->seq, __ATOMIC_ACQUIRE) != expected_seq) {
            if ((++spins & 0xFFFFF) == 0) {
                cudaError_t qe = cudaStreamQuery(stream_);
                if (qe != cudaSuccess && qe != cudaErrorNotReady) {
                    fprintf(stderr, "CUDA error during router wait (layer %d): %s\n", il, cudaGetErrorString(qe));
                    exit(1);
                }
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now - tw0).count() > 5.0) {
                    fprintf(stderr, "TIMEOUT waiting for mailbox seq=%u (got=%u, streamQuery=%s) at layer %d!\n",
                            expected_seq, (uint32_t)mailbox_host_->seq, cudaGetErrorString(qe), il);
                    exit(1);
                }
            }
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        auto tw1 = std::chrono::steady_clock::now();
        router_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        for (int k = 0; k < 8; ++k) {
            ids_out[k] = mailbox_host_->ids[k];
            w_out[k]   = mailbox_host_->weights[k];
        }
    }

    void enqueue_gdn_pre_moe(int il, uint32_t seq_id) {
        const auto& L = hdr.layers[il];
        int gidx = gdn_layer_idx(il);
        float* conv_st = d_conv_states_ + (size_t)gidx * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1);
        float* ssm_st  = d_ssm_states_  + (size_t)gidx * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE;

        launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(L.hc_attn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.hc_attn_down_inject), (QuantType)L.hc_attn_down_inject.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(L.hc_attn_up), (QuantType)L.hc_attn_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);

        launch_mmvq(wptr(L.wqkv_z), (QuantType)L.wqkv_z.qtype,
                    d_cur_, d_cur_q8_, d_qkvz_, Q4_SSM_QKVZ_DIM, Q4_N_EMBD, 1.0f, false, stream_);
        launch_mmvq(wptr(L.ssm_beta_alpha), (QuantType)L.ssm_beta_alpha.qtype,
                    d_cur_, d_cur_q8_, d_ba_, 64, Q4_N_EMBD, 1.0f, false, stream_);
        launch_gdn_fused_decode(
            d_qkvz_, d_ba_, conv_st,
            (const float*)wptr(L.ssm_conv1d),
            (const float*)wptr(L.ssm_dt),
            (const float*)wptr(L.ssm_a),
            (const float*)wptr(L.ssm_norm),
            ssm_st, d_scratch_qkv_, d_attn_out_, d_attn_out_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.ssm_out), (QuantType)L.ssm_out.qtype,
                    d_attn_out_, d_attn_out_q8_, d_block_out_, Q4_N_EMBD, Q4_SSM_D_INNER, 1.0f, false, stream_);

        launch_hc_combine_rmsnorm_q8(d_res_hc_, d_block_out_, d_lo_inject_ + Q4_HC_LOW_RANK,
                                     (const float*)wptr(L.hc_ffn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.hc_ffn_down_inject), (QuantType)L.hc_ffn_down_inject.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(L.hc_ffn_up), (QuantType)L.hc_ffn_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);

        launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, seq_id, stream_);
        launch_shared_expert_fused(
            wptr(L.ffn_gate_shexp), (QuantType)L.ffn_gate_shexp.qtype,
            wptr(L.ffn_up_shexp),   (QuantType)L.ffn_up_shexp.qtype,
            wptr(L.ffn_down_shexp), (QuantType)L.ffn_down_shexp.qtype,
            (const float*)wptr(L.ffn_gate_inp_shexp),
            d_cur_, d_cur_q8_, d_shexp_h_q8_, d_moe_out_, false, stream_);
    }

    void enqueue_post_attn_to_shexp(int il, uint32_t seq_id) {
        const auto& L = hdr.layers[il];
        launch_hc_combine_rmsnorm_q8(d_res_hc_, d_block_out_, d_lo_inject_ + Q4_HC_LOW_RANK,
                                     (const float*)wptr(L.hc_ffn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(L.hc_ffn_down_inject), (QuantType)L.hc_ffn_down_inject.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(L.hc_ffn_up), (QuantType)L.hc_ffn_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
        launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, seq_id, stream_);
        launch_shared_expert_fused(
            wptr(L.ffn_gate_shexp), (QuantType)L.ffn_gate_shexp.qtype,
            wptr(L.ffn_up_shexp),   (QuantType)L.ffn_up_shexp.qtype,
            wptr(L.ffn_down_shexp), (QuantType)L.ffn_down_shexp.qtype,
            (const float*)wptr(L.ffn_gate_inp_shexp),
            d_cur_, d_cur_q8_, d_shexp_h_q8_, d_moe_out_, false, stream_);
    }

    void enqueue_head(bool greedy) {
        launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(hdr.hc_head_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
        launch_mmvq(wptr(hdr.hc_head_down), (QuantType)hdr.hc_head_down.qtype,
                    d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, false, stream_);
        launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
        launch_mmvq(wptr(hdr.hc_head_up), (QuantType)hdr.hc_head_up.qtype,
                    d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
        launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
        if (greedy) {
            launch_mmvq_argmax(wptr(hdr.output_weight), (QuantType)hdr.output_weight.qtype,
                               d_cur_, d_cur_q8_, d_logits_, Q4_N_VOCAB, Q4_N_EMBD, argmax_dev_, stream_);
        } else {
            launch_mmvq(wptr(hdr.output_weight), (QuantType)hdr.output_weight.qtype,
                        d_cur_, d_cur_q8_, d_logits_, Q4_N_VOCAB, Q4_N_EMBD, 1.0f, false, stream_);
        }
    }

    // Execute one forward step for `token_id`. If compute_logits is true and greedy is true, returns argmax token.
    int32_t forward_token(int32_t token_id, bool compute_logits, bool greedy, FILE* dump_f = nullptr, StepProfile* prof = nullptr) {
        auto t_start = std::chrono::steady_clock::now();
        double router_wait_ms = 0.0;
        double io_before  = cache.stats().io_wait_ms;
        double ple_before = cache.stats().ple_wait_ms;

        // 1. Fire async 16-row PLE O_DIRECT prefetch immediately (overlaps with token_embd + Layer 0!)
        cache.submit_ple_prefetch(token_id, prev1_tok_, prev2_tok_);

        // 2. Fetch 1 row of token_embd via O_DIRECT (or L1 token cache) & initialize 4-stream HC residual
        const void* tok_row_dev = cache.fetch_token_embd_row(token_id);
        launch_dequant_row(tok_row_dev, (QuantType)hdr.tok_embd_qtype, d_inp_embd_, Q4_N_EMBD, stream_);
        if (dump_f) dump_tensor_stats(dump_f, pos_, "model.input_embed", d_inp_embd_, Q4_N_EMBD);
        launch_hc_init(d_inp_embd_, d_res_hc_, stream_);

        // 3. 40 Transformer Layers
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            const auto& L = hdr.layers[il];
            uint32_t my_seq = 0;

            if (use_graphs_ && !dump_f && !is_full_attn_layer(il) && il != Q4_PLE_LAYER) {
                if (prefetch_k_ > 0) {
                    // Split-Graph Speculative Prefetch path: Pre-Attn + Spec Router -> NVMe DMA overlaps GDN+HC+Shexp!
                    if (!gdn_pre_attn_graph_[il]) {
                        cudaGraph_t g1 = nullptr, g2 = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                        enqueue_gdn_pre_attn_spec(il, 0);
                        CUDA_CHECK(cudaStreamEndCapture(stream_, &g1));
                        CUDA_CHECK(cudaGraphInstantiate(&gdn_pre_attn_graph_[il], g1, nullptr, nullptr, 0));
                        cudaGraphDestroy(g1);

                        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                        enqueue_gdn_post_pred(il, 0);
                        CUDA_CHECK(cudaStreamEndCapture(stream_, &g2));
                        CUDA_CHECK(cudaGraphInstantiate(&gdn_post_pred_graph_[il], g2, nullptr, nullptr, 0));
                        cudaGraphDestroy(g2);
                    }
                    uint32_t pred_seq = ++router_seq_;
                    CUDA_CHECK(cudaGraphLaunch(gdn_pre_attn_graph_[il], stream_));
                    int32_t pred_ids[8]; float pred_w[8];
                    wait_router_mailbox(pred_seq, il, router_wait_ms, pred_ids, pred_w);
                    cache.submit_spec_prefetch(il, pred_ids, prefetch_k_);

                    my_seq = ++router_seq_;
                    CUDA_CHECK(cudaGraphLaunch(gdn_post_pred_graph_[il], stream_));
                } else {
                    // Fast path: 1 single CUDA Graph launch replaces 21 kernel launches!
                    my_seq = ++router_seq_;
                    if (!gdn_pre_moe_graph_[il]) {
                        cudaGraph_t g = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                        enqueue_gdn_pre_moe(il, 0 /* GPU auto-increment monotonic seq */);
                        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        CUDA_CHECK(cudaGraphInstantiate(&gdn_pre_moe_graph_[il], g, nullptr, nullptr, 0));
                        cudaGraphDestroy(g);
                    }
                    CUDA_CHECK(cudaGraphLaunch(gdn_pre_moe_graph_[il], stream_));
                }
            } else {
                // Layer 1: Per-Layer N-Gram Embedding (PLE)
                if (il == Q4_PLE_LAYER) {
                    const uint8_t* ple_dev = nullptr;
                    uint32_t row_offs[16];
                    cache.wait_ple_prefetch(ple_dev, row_offs);
                    launch_dequant_ple_16rows(ple_dev, row_offs, (QuantType)hdr.ple_qtype, hdr.ple_scale, d_ple_emb_, stream_);
                    if (dump_f) dump_tensor_stats(dump_f, pos_, "ple_embd", d_ple_emb_, Q4_N_EMBD);
                    launch_quantize_q8_1(d_ple_emb_, d_ple_q8_, Q4_N_EMBD, 1.0f, stream_);
                    launch_mmvq(wptr(L.ple_key),   (QuantType)L.ple_key.qtype,   d_ple_emb_, d_ple_q8_, d_ple_key_proj_, Q4_HC_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_mmvq(wptr(L.ple_value), (QuantType)L.ple_value.qtype, d_ple_emb_, d_ple_q8_, d_ple_val_proj_, Q4_N_EMBD, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_ple_layer1_fused(
                        d_res_hc_, d_ple_key_proj_, d_ple_val_proj_,
                        (const float*)wptr(L.ple_norm_key),
                        (const float*)wptr(L.ple_norm_query),
                        (const float*)wptr(L.ple_norm_conv),
                        wptr(L.ple_conv1d), (QuantType)L.ple_conv1d.qtype,
                        d_ple_state_, Q4_RMS_EPS, stream_);
                }

                // Pre-Attention HC mix
                launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(L.hc_attn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
                launch_mmvq(wptr(L.hc_attn_down_inject), (QuantType)L.hc_attn_down_inject.qtype,
                            d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
                launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
                launch_mmvq(wptr(L.hc_attn_up), (QuantType)L.hc_attn_up.qtype,
                            d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
                launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
                if (dump_f) {
                    char tag[48]; snprintf(tag, sizeof(tag), "hc_mixed_attn-%d", il);
                    dump_tensor_stats(dump_f, pos_, tag, d_cur_, Q4_N_EMBD);
                }

                if (prefetch_k_ > 0 && !dump_f) {
                    uint32_t pred_seq = ++router_seq_;
                    launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, pred_seq, stream_);
                    int32_t pred_ids[8]; float pred_w[8];
                    wait_router_mailbox(pred_seq, il, router_wait_ms, pred_ids, pred_w);
                    cache.submit_spec_prefetch(il, pred_ids, prefetch_k_);
                }

                // Token Mixer: Linear Attention (GDN) vs Full Attention (QSA)
                if (!is_full_attn_layer(il)) {
                    int gidx = gdn_layer_idx(il);
                    float* conv_st = d_conv_states_ + (size_t)gidx * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1);
                    float* ssm_st  = d_ssm_states_  + (size_t)gidx * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE;

                    launch_mmvq(wptr(L.wqkv_z), (QuantType)L.wqkv_z.qtype,
                                d_cur_, d_cur_q8_, d_qkvz_, Q4_SSM_QKVZ_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_mmvq(wptr(L.ssm_beta_alpha), (QuantType)L.ssm_beta_alpha.qtype,
                                d_cur_, d_cur_q8_, d_ba_, 64, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_gdn_fused_decode(
                        d_qkvz_, d_ba_, conv_st,
                        (const float*)wptr(L.ssm_conv1d),
                        (const float*)wptr(L.ssm_dt),
                        (const float*)wptr(L.ssm_a),
                        (const float*)wptr(L.ssm_norm),
                        ssm_st, d_scratch_qkv_, d_attn_out_, d_attn_out_q8_, Q4_RMS_EPS, stream_);
                    launch_mmvq(wptr(L.ssm_out), (QuantType)L.ssm_out.qtype,
                                d_attn_out_, d_attn_out_q8_, d_block_out_, Q4_N_EMBD, Q4_SSM_D_INNER, 1.0f, false, stream_);
                    if (dump_f) {
                        char tag[48]; snprintf(tag, sizeof(tag), "linear_attn_out-%d", il);
                        dump_tensor_stats(dump_f, pos_, tag, d_block_out_, Q4_N_EMBD);
                    }
                } else {
                    int fidx = full_attn_layer_idx(il);
                    __half* kc = d_k_cache_    + (size_t)fidx * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM;
                    __half* vc = d_v_cache_    + (size_t)fidx * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM;
                    float*  ir = d_idx_k_raw_  + (size_t)fidx * Q4_IDX_KPOOL * Q4_IDX_HEAD_DIM;
                    __half* ip = d_idx_k_pool_ + (size_t)fidx * (max_ctx_ / Q4_IDX_KPOOL + 1) * Q4_IDX_HEAD_DIM;

                    launch_mmvq(wptr(L.idx_k_proj), (QuantType)L.idx_k_proj.qtype,
                                d_cur_, d_cur_q8_, d_idx_k_raw_cur_, Q4_IDX_HEAD_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_qsa_indexer_update(d_idx_k_raw_cur_, (const float*)wptr(L.idx_k_norm), pos_, ir, ip, Q4_RMS_EPS, stream_);

                    const int32_t* sel_ptr = nullptr;
                    int seq_len = pos_ + 1;
                    int n_pool = seq_len / Q4_IDX_KPOOL;
                    int n_top  = Q4_IDX_TOP_K / Q4_IDX_KPOOL;
                    if (seq_len > Q4_IDX_TOP_K && n_pool > n_top) {
                        launch_mmvq(wptr(L.idx_q_proj), (QuantType)L.idx_q_proj.qtype,
                                    d_cur_, d_cur_q8_, d_idx_q_raw_cur_, Q4_IDX_N_HEAD * Q4_IDX_HEAD_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                        launch_qsa_indexer_select(d_idx_q_raw_cur_, (const float*)wptr(L.idx_q_norm), ip, pos_, n_pool, n_top, d_sel_pools_, Q4_RMS_EPS, stream_);
                        sel_ptr = d_sel_pools_;
                    }

                    launch_mmvq(wptr(L.wq), (QuantType)L.wq.qtype, d_cur_, d_cur_q8_, d_qcur_full_, Q4_N_HEAD * 2 * Q4_HEAD_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_mmvq(wptr(L.wk), (QuantType)L.wk.qtype, d_cur_, d_cur_q8_, d_kcur_, Q4_N_HEAD_KV * Q4_HEAD_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_mmvq(wptr(L.wv), (QuantType)L.wv.qtype, d_cur_, d_cur_q8_, d_vcur_, Q4_N_HEAD_KV * Q4_HEAD_DIM, Q4_N_EMBD, 1.0f, false, stream_);
                    launch_qsa_prep_and_kv_store(
                        d_qcur_full_, d_kcur_, d_vcur_,
                        (const float*)wptr(L.attn_q_norm), (const float*)wptr(L.attn_k_norm),
                        pos_, d_Q_, d_qgate_, kc, vc, Q4_RMS_EPS, stream_);
                    launch_qsa_flash_decode_gated_q8(
                        d_Q_, d_qgate_, kc, vc, seq_len, sel_ptr, n_top, n_pool * Q4_IDX_KPOOL,
                        d_attn_out_, d_attn_out_q8_, stream_);
                    launch_mmvq(wptr(L.wo), (QuantType)L.wo.qtype,
                                d_attn_out_, d_attn_out_q8_, d_block_out_, Q4_N_EMBD, Q4_N_HEAD * Q4_HEAD_DIM, 1.0f, false, stream_);
                    if (dump_f) {
                        char tag[48]; snprintf(tag, sizeof(tag), "attn_output-%d", il);
                        dump_tensor_stats(dump_f, pos_, tag, d_block_out_, Q4_N_EMBD);
                    }
                }

                my_seq = ++router_seq_;
                if (use_graphs_ && !dump_f) {
                    if (!post_attn_moe_graph_[il]) {
                        cudaGraph_t g = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                        enqueue_post_attn_to_shexp(il, 0);
                        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        CUDA_CHECK(cudaGraphInstantiate(&post_attn_moe_graph_[il], g, nullptr, nullptr, 0));
                        cudaGraphDestroy(g);
                    }
                    CUDA_CHECK(cudaGraphLaunch(post_attn_moe_graph_[il], stream_));
                } else {
                    launch_hc_combine(d_res_hc_, d_block_out_, d_lo_inject_ + Q4_HC_LOW_RANK, stream_);
                    launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(L.hc_ffn_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
                    launch_mmvq(wptr(L.hc_ffn_down_inject), (QuantType)L.hc_ffn_down_inject.qtype,
                                d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, 0.25f, false, stream_);
                    launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
                    launch_mmvq(wptr(L.hc_ffn_up), (QuantType)L.hc_ffn_up.qtype,
                                d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
                    launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
                    if (dump_f) {
                        char tag[48]; snprintf(tag, sizeof(tag), "hc_mixed_ffn-%d", il);
                        dump_tensor_stats(dump_f, pos_, tag, d_cur_, Q4_N_EMBD);
                    }
                    launch_router_topk8_pinned(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype, d_cur_, mailbox_dev_, my_seq, stream_);
                    launch_shared_expert_fused(
                        wptr(L.ffn_gate_shexp), (QuantType)L.ffn_gate_shexp.qtype,
                        wptr(L.ffn_up_shexp),   (QuantType)L.ffn_up_shexp.qtype,
                        wptr(L.ffn_down_shexp), (QuantType)L.ffn_down_shexp.qtype,
                        (const float*)wptr(L.ffn_gate_inp_shexp),
                        d_cur_, d_cur_q8_, d_shexp_h_q8_, d_moe_out_, false, stream_);
                }
            }

            // (3) CPU polls zero-copy pinned mailbox flag (NO cudaDeviceSynchronize!)
            int32_t top_ids[8];
            float   top_w[8];
            wait_router_mailbox(my_seq, il, router_wait_ms, top_ids, top_w);
            if (dump_f) {
                fprintf(dump_f, "step=%d ffn_moe_topk-%-11d [8] vals=[%d,%d,%d,%d,%d,%d,%d,%d] w=[%.5f,%.5f,%.5f,%.5f]\n",
                        pos_, il, top_ids[0], top_ids[1], top_ids[2], top_ids[3],
                        top_ids[4], top_ids[5], top_ids[6], top_ids[7],
                        top_w[0], top_w[1], top_w[2], top_w[3]);
            }

            // (4) O(1) LRU lookup + speculative hit promotion + non-blocking io_uring O_DIRECT submit!
            LayerResolveResult res;
            cache.resolve_and_submit_layer(il, top_ids, top_w, res);

            // (5) Launch ALL cache-hit (and instant-spec-hit!) experts in ONE batched fused MoE call!
            if (res.hit_batch.count > 0) {
                launch_moe_experts_fused(
                    res.hit_batch, (QuantType)hdr.exp_qtype, hdr.exp_gate_up_bytes,
                    d_cur_q8_, d_moe_h_q8_, d_moe_out_, true /* accumulate onto shexp! */, stream_);
            }

            // (6a) Stream any matched in-flight speculative prefetches (started during Attention!)
            for (int sw = 0; sw < res.n_spec_wait; ++sw) {
                ExpertBatchDesc single{};
                if (!cache.wait_next_spec_hit(res, single)) exit(1);
                launch_moe_experts_fused(
                    single, (QuantType)hdr.exp_qtype, hdr.exp_gate_up_bytes,
                    d_cur_q8_, d_moe_h_q8_, d_moe_out_, true /* accumulate! */, stream_);
            }

            // (6b) Stream each remaining missed expert onto GPU the microsecond its io_uring CQE completes!
            for (int m = 0; m < res.n_misses; ++m) {
                ExpertBatchDesc single{};
                if (!cache.wait_next_miss(res, single)) exit(1);
                launch_moe_experts_fused(
                    single, (QuantType)hdr.exp_qtype, hdr.exp_gate_up_bytes,
                    d_cur_q8_, d_moe_h_q8_, d_moe_out_, true /* accumulate! */, stream_);
            }
            cache.finish_layer(res);

            if (dump_f) {
                char tag[48]; snprintf(tag, sizeof(tag), "ffn_out-%d", il);
                dump_tensor_stats(dump_f, pos_, tag, d_moe_out_, Q4_N_EMBD);
            }

            // Post-FFN HC combine
            launch_hc_combine(d_res_hc_, d_moe_out_, d_lo_inject_ + Q4_HC_LOW_RANK, stream_);

            if (dump_f) {
                char tag[48]; snprintf(tag, sizeof(tag), "l_last-%d", il);
                dump_tensor_stats(dump_f, pos_, tag, d_res_hc_, Q4_HC_DIM);
            }
        }

        // Advance sequence position & PLE history
        prev2_tok_ = prev1_tok_;
        prev1_tok_ = token_id;
        int cur_pos = pos_;
        pos_++;
        history_tokens_.push_back(token_id);
        kv_valid_tokens_.push_back(token_id);

        int32_t next_tok = -1;
        auto th0 = std::chrono::steady_clock::now();
        if (compute_logits) {
            if (use_graphs_ && !dump_f) {
                cudaGraphExec_t& hg = greedy ? head_greedy_graph_ : head_logits_graph_;
                if (!hg) {
                    cudaGraph_t g = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                    enqueue_head(greedy);
                    CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&hg, g, nullptr, nullptr, 0));
                    cudaGraphDestroy(g);
                }
                CUDA_CHECK(cudaGraphLaunch(hg, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                if (greedy) next_tok = *argmax_host_;
            } else {
                // Final Head HC mixer (no inject)
                launch_hc_grouped_rmsnorm_q8(d_res_hc_, (const float*)wptr(hdr.hc_head_norm), d_xn_, d_xn_q8_, Q4_RMS_EPS, stream_);
                launch_mmvq(wptr(hdr.hc_head_down), (QuantType)hdr.hc_head_down.qtype,
                            d_xn_, d_xn_q8_, d_lo_inject_, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, false, stream_);
                launch_silu_and_q8(d_lo_inject_, d_lo_silu_, d_lo_q8_, Q4_HC_LOW_RANK, stream_);
                launch_mmvq(wptr(hdr.hc_head_up), (QuantType)hdr.hc_head_up.qtype,
                            d_lo_silu_, d_lo_q8_, d_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, false, stream_);
                launch_hc_pre_gated_mean_q8(d_xn_, d_hc_gate_, d_cur_, d_cur_q8_, stream_);
                if (dump_f) dump_tensor_stats(dump_f, cur_pos, "result_norm", d_cur_, Q4_N_EMBD);

                if (greedy && !dump_f) {
                    launch_mmvq_argmax(wptr(hdr.output_weight), (QuantType)hdr.output_weight.qtype,
                                       d_cur_, d_cur_q8_, d_logits_, Q4_N_VOCAB, Q4_N_EMBD, argmax_dev_, stream_);
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                    next_tok = *argmax_host_;
                } else {
                    launch_mmvq(wptr(hdr.output_weight), (QuantType)hdr.output_weight.qtype,
                                d_cur_, d_cur_q8_, d_logits_, Q4_N_VOCAB, Q4_N_EMBD, 1.0f, false, stream_);
                    if (dump_f) dump_tensor_stats(dump_f, cur_pos, "result_output", d_logits_, Q4_N_VOCAB);
                    if (greedy) {
                        launch_argmax_f32(d_logits_, Q4_N_VOCAB, argmax_dev_, stream_);
                        CUDA_CHECK(cudaStreamSynchronize(stream_));
                        next_tok = *argmax_host_;
                    } else {
                        CUDA_CHECK(cudaStreamSynchronize(stream_));
                    }
                }
            }
        }
        auto t_end = std::chrono::steady_clock::now();

        if (prof) {
            prof->total_ms       += std::chrono::duration<double, std::milli>(t_end - t_start).count();
            prof->router_wait_ms += router_wait_ms;
            prof->io_wait_ms     += (cache.stats().io_wait_ms - io_before);
            prof->ple_wait_ms    += (cache.stats().ple_wait_ms - ple_before);
            prof->head_ms        += std::chrono::duration<double, std::milli>(t_end - th0).count();
        }
        return next_tok;
    }

    // ========================================================================
    // Batched Prefill Chunk (1 < B <= PREFILL_B_MAX = 512):
    //   - Batched dense GEMMs (8x DRAM reduction)
    //   - Exact recurrent GDN / PLE / causal QSA per token
    //   - Expert-centric deduplicated MoE with sorted sequential QD=12 io_uring
    //     O_DIRECT streaming + frequency-filtered O(1) zero-copy LRU promotion!
    // ========================================================================
    // Perplexity scoring: log p(target | prefix) from the last computed logits.
    // Call after forward_token(tok, /*compute_logits=*/true, ...) and before the
    // next forward_token (d_logits_ is overwritten each scored step).
    // ========================================================================
    double token_logprob(int32_t target) {
        static std::vector<float> host_logits;
        if ((int)host_logits.size() != Q4_N_VOCAB) host_logits.resize(Q4_N_VOCAB);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaMemcpy(host_logits.data(), d_logits_, (size_t)Q4_N_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        float m = host_logits[0];
        for (int i = 1; i < Q4_N_VOCAB; ++i) {
            const float v = host_logits[i];
            if (v > m) m = v;
        }
        double ls = 0.0;
        for (int i = 0; i < Q4_N_VOCAB; ++i) {
            ls += std::exp((double)(host_logits[i] - m));
        }
        const double logsum = (double)m + std::log(ls);
        return (double)host_logits[target] - logsum;
    }

    // ========================================================================
    int32_t forward_prefill_batch(const int32_t* tokens, int B, bool compute_last_logits, bool greedy, StepProfile* prof = nullptr) {
        if (B <= 0) return -1;
        if (B == 1) return forward_token(tokens[0], compute_last_logits, greedy, nullptr, prof);

        auto t_start = std::chrono::steady_clock::now();
        double io_before  = cache.stats().io_wait_ms;
        double ple_before = cache.stats().ple_wait_ms;

        // 1. Gather raw quantized token_embd rows -> H2D -> dequant + hc_init into d_res_hc_b_[B, 8192]
        const size_t trb = hdr.tok_embd_row_bytes;
        std::vector<uint8_t> h_tok_raw((size_t)B * trb);
        for (int t = 0; t < B; ++t) {
            cache.fetch_token_embd_raw(tokens[t], h_tok_raw.data() + (size_t)t * trb);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tok_raw_b_, h_tok_raw.data(), h_tok_raw.size(), cudaMemcpyHostToDevice, stream_));
        for (int t = 0; t < B; ++t) {
            launch_dequant_row(d_tok_raw_b_ + (size_t)t * trb, (QuantType)hdr.tok_embd_qtype, d_inp_embd_, Q4_N_EMBD, stream_);
            launch_hc_init(d_inp_embd_, d_res_hc_b_ + (size_t)t * Q4_HC_DIM, stream_);
        }

        // Prefill streaming ring state
        bool ring_ev_pending[OrinExpertCache::PREFILL_RING_SLOTS] = {};

        struct ExpRoute { uint16_t tok; float weight; };
        std::vector<ExpRoute> buckets[Q4_N_EXPERT];
        std::vector<int> pinned_slots;
        pinned_slots.reserve(256);

        // 2. 40 Transformer Layers
        for (int il = 0; il < Q4_N_LAYERS; ++il) {
            const auto& L = hdr.layers[il];

            // Layer 1: Per-Layer N-Gram Embedding (PLE) in sub-tiles
            if (il == Q4_PLE_LAYER) {
                for (int s0 = 0; s0 < B; s0 += PREFILL_B_SUB) {
                    int bs = std::min(PREFILL_B_SUB, B - s0);
                    for (int t = 0; t < bs; ++t) {
                        int g = s0 + t;
                        int32_t cur_t = tokens[g];
                        int32_t p1 = (g >= 1) ? tokens[g - 1] : prev1_tok_;
                        int32_t p2 = (g >= 2) ? tokens[g - 2] : ((g == 1) ? prev1_tok_ : prev2_tok_);
                        cache.submit_ple_prefetch(cur_t, p1, p2);
                        const uint8_t* ple_dev = nullptr;
                        uint32_t row_offs[16];
                        cache.wait_ple_prefetch(ple_dev, row_offs);
                        launch_dequant_ple_16rows(ple_dev, row_offs, (QuantType)hdr.ple_qtype, hdr.ple_scale,
                                                  d_sub_ple_emb_ + (size_t)t * Q4_N_EMBD, stream_);
                        // Ensure GPU finished reading shared ple_buf_dev_ before next submit_ple_prefetch
                        CUDA_CHECK(cudaStreamSynchronize(stream_));
                        launch_quantize_q8_1(d_sub_ple_emb_ + (size_t)t * Q4_N_EMBD,
                                             d_sub_ple_q8_ + (size_t)t * (Q4_N_EMBD / 32), Q4_N_EMBD, 1.0f, stream_);
                    }
                    launch_mmvq_batch(wptr(L.ple_key),   (QuantType)L.ple_key.qtype,
                                      d_sub_ple_emb_, d_sub_ple_q8_, d_sub_ple_key_, Q4_HC_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    launch_mmvq_batch(wptr(L.ple_value), (QuantType)L.ple_value.qtype,
                                      d_sub_ple_emb_, d_sub_ple_q8_, d_sub_ple_val_, Q4_N_EMBD, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    for (int t = 0; t < bs; ++t) {
                        launch_ple_layer1_fused(
                            d_res_hc_b_ + (size_t)(s0 + t) * Q4_HC_DIM,
                            d_sub_ple_key_ + (size_t)t * Q4_HC_DIM,
                            d_sub_ple_val_ + (size_t)t * Q4_N_EMBD,
                            (const float*)wptr(L.ple_norm_key),
                            (const float*)wptr(L.ple_norm_query),
                            (const float*)wptr(L.ple_norm_conv),
                            wptr(L.ple_conv1d), (QuantType)L.ple_conv1d.qtype,
                            d_ple_state_, Q4_RMS_EPS, stream_);
                    }
                }
            }

            // Sub-tiled Attention/GDN + HC + Shared Expert + Batched Router
            for (int s0 = 0; s0 < B; s0 += PREFILL_B_SUB) {
                int bs = std::min(PREFILL_B_SUB, B - s0);

                // Pre-Attention HC mix
                for (int t = 0; t < bs; ++t) {
                    launch_hc_grouped_rmsnorm_q8(
                        d_res_hc_b_ + (size_t)(s0 + t) * Q4_HC_DIM,
                        (const float*)wptr(L.hc_attn_norm),
                        d_sub_xn_ + (size_t)t * Q4_HC_DIM,
                        d_sub_xn_q8_ + (size_t)t * (Q4_HC_DIM / 32), Q4_RMS_EPS, stream_);
                }
                launch_mmvq_batch(wptr(L.hc_attn_down_inject), (QuantType)L.hc_attn_down_inject.qtype,
                                  d_sub_xn_, d_sub_xn_q8_, d_sub_lo_inject_, Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, bs, 0.25f, false, stream_);
                for (int t = 0; t < bs; ++t) {
                    launch_silu_and_q8(d_sub_lo_inject_ + (size_t)t * (Q4_HC_LOW_RANK + Q4_HC_MULT),
                                       d_sub_lo_silu_ + (size_t)t * Q4_HC_LOW_RANK,
                                       d_sub_lo_q8_ + (size_t)t * (Q4_HC_LOW_RANK / 32), Q4_HC_LOW_RANK, stream_);
                }
                launch_mmvq_batch(wptr(L.hc_attn_up), (QuantType)L.hc_attn_up.qtype,
                                  d_sub_lo_silu_, d_sub_lo_q8_, d_sub_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, bs, 1.0f, false, stream_);
                for (int t = 0; t < bs; ++t) {
                    launch_hc_pre_gated_mean_q8(
                        d_sub_xn_ + (size_t)t * Q4_HC_DIM,
                        d_sub_hc_gate_ + (size_t)t * Q4_HC_DIM,
                        d_sub_cur_ + (size_t)t * Q4_N_EMBD,
                        d_sub_cur_q8_ + (size_t)t * (Q4_N_EMBD / 32), stream_);
                }

                // Token Mixer
                if (!is_full_attn_layer(il)) {
                    int gidx = gdn_layer_idx(il);
                    float* conv_st = d_conv_states_ + (size_t)gidx * Q4_SSM_CONV_DIM * (Q4_SSM_CONV_K - 1);
                    float* ssm_st  = d_ssm_states_  + (size_t)gidx * Q4_SSM_N_V_HEADS * Q4_SSM_D_STATE * Q4_SSM_D_STATE;

                    launch_mmvq_batch(wptr(L.wqkv_z), (QuantType)L.wqkv_z.qtype,
                                      d_sub_cur_, d_sub_cur_q8_, d_sub_qkvz_, Q4_SSM_QKVZ_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    launch_mmvq_batch(wptr(L.ssm_beta_alpha), (QuantType)L.ssm_beta_alpha.qtype,
                                      d_sub_cur_, d_sub_cur_q8_, d_sub_ba_, 64, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    for (int t = 0; t < bs; ++t) {
                        launch_gdn_fused_decode(
                            d_sub_qkvz_ + (size_t)t * Q4_SSM_QKVZ_DIM,
                            d_sub_ba_   + (size_t)t * 64,
                            conv_st,
                            (const float*)wptr(L.ssm_conv1d),
                            (const float*)wptr(L.ssm_dt),
                            (const float*)wptr(L.ssm_a),
                            (const float*)wptr(L.ssm_norm),
                            ssm_st, d_scratch_qkv_,
                            d_sub_attn_out_    + (size_t)t * Q4_SSM_D_INNER,
                            d_sub_attn_out_q8_ + (size_t)t * (Q4_SSM_D_INNER / 32), Q4_RMS_EPS, stream_);
                    }
                    launch_mmvq_batch(wptr(L.ssm_out), (QuantType)L.ssm_out.qtype,
                                      d_sub_attn_out_, d_sub_attn_out_q8_, d_sub_block_out_, Q4_N_EMBD, Q4_SSM_D_INNER, bs, 1.0f, false, stream_);
                } else {
                    int fidx = full_attn_layer_idx(il);
                    __half* kc = d_k_cache_    + (size_t)fidx * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM;
                    __half* vc = d_v_cache_    + (size_t)fidx * max_ctx_ * Q4_N_HEAD_KV * Q4_HEAD_DIM;
                    float*  ir = d_idx_k_raw_  + (size_t)fidx * Q4_IDX_KPOOL * Q4_IDX_HEAD_DIM;
                    __half* ip = d_idx_k_pool_ + (size_t)fidx * (max_ctx_ / Q4_IDX_KPOOL + 1) * Q4_IDX_HEAD_DIM;

                    launch_mmvq_batch(wptr(L.idx_k_proj), (QuantType)L.idx_k_proj.qtype,
                                      d_sub_cur_, d_sub_cur_q8_, d_sub_idx_k_raw_, Q4_IDX_HEAD_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    bool need_idx_q = (pos_ + s0 + bs > Q4_IDX_TOP_K);
                    if (need_idx_q) {
                        launch_mmvq_batch(wptr(L.idx_q_proj), (QuantType)L.idx_q_proj.qtype,
                                          d_sub_cur_, d_sub_cur_q8_, d_sub_idx_q_raw_, Q4_IDX_N_HEAD * Q4_IDX_HEAD_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    }
                    launch_mmvq_batch(wptr(L.wq), (QuantType)L.wq.qtype, d_sub_cur_, d_sub_cur_q8_, d_sub_qcur_full_, Q4_N_HEAD * 2 * Q4_HEAD_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    launch_mmvq_batch(wptr(L.wk), (QuantType)L.wk.qtype, d_sub_cur_, d_sub_cur_q8_, d_sub_kcur_, Q4_N_HEAD_KV * Q4_HEAD_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);
                    launch_mmvq_batch(wptr(L.wv), (QuantType)L.wv.qtype, d_sub_cur_, d_sub_cur_q8_, d_sub_vcur_, Q4_N_HEAD_KV * Q4_HEAD_DIM, Q4_N_EMBD, bs, 1.0f, false, stream_);

                    for (int t = 0; t < bs; ++t) {
                        int p = pos_ + s0 + t;
                        launch_qsa_indexer_update(d_sub_idx_k_raw_ + (size_t)t * Q4_IDX_HEAD_DIM,
                                                  (const float*)wptr(L.idx_k_norm), p, ir, ip, Q4_RMS_EPS, stream_);
                        const int32_t* sel_ptr = nullptr;
                        int seq_len = p + 1;
                        int n_pool  = seq_len / Q4_IDX_KPOOL;
                        int n_top   = Q4_IDX_TOP_K / Q4_IDX_KPOOL;
                        if (seq_len > Q4_IDX_TOP_K && n_pool > n_top) {
                            launch_qsa_indexer_select(d_sub_idx_q_raw_ + (size_t)t * Q4_IDX_N_HEAD * Q4_IDX_HEAD_DIM,
                                                      (const float*)wptr(L.idx_q_norm), ip, p, n_pool, n_top, d_sel_pools_, Q4_RMS_EPS, stream_);
                            sel_ptr = d_sel_pools_;
                        }
                        launch_qsa_prep_and_kv_store(
                            d_sub_qcur_full_ + (size_t)t * Q4_N_HEAD * 2 * Q4_HEAD_DIM,
                            d_sub_kcur_      + (size_t)t * Q4_N_HEAD_KV * Q4_HEAD_DIM,
                            d_sub_vcur_      + (size_t)t * Q4_N_HEAD_KV * Q4_HEAD_DIM,
                            (const float*)wptr(L.attn_q_norm), (const float*)wptr(L.attn_k_norm),
                            p, d_Q_, d_qgate_, kc, vc, Q4_RMS_EPS, stream_);
                        launch_qsa_flash_decode_gated_q8(
                            d_Q_, d_qgate_, kc, vc, seq_len, sel_ptr, n_top, n_pool * Q4_IDX_KPOOL,
                            d_sub_attn_out_    + (size_t)t * Q4_SSM_D_INNER,
                            d_sub_attn_out_q8_ + (size_t)t * (Q4_SSM_D_INNER / 32), stream_);
                    }
                    launch_mmvq_batch(wptr(L.wo), (QuantType)L.wo.qtype,
                                      d_sub_attn_out_, d_sub_attn_out_q8_, d_sub_block_out_, Q4_N_EMBD, Q4_N_HEAD * Q4_HEAD_DIM, bs, 1.0f, false, stream_);
                }

                // Post-Attn HC combine + Pre-FFN HC mix -> saved into d_cur_b_, d_cur_q8_b_, d_lo_inject_b_
                for (int t = 0; t < bs; ++t) {
                    launch_hc_combine_rmsnorm_q8(
                        d_res_hc_b_ + (size_t)(s0 + t) * Q4_HC_DIM,
                        d_sub_block_out_ + (size_t)t * Q4_N_EMBD,
                        d_sub_lo_inject_ + (size_t)t * (Q4_HC_LOW_RANK + Q4_HC_MULT) + Q4_HC_LOW_RANK,
                        (const float*)wptr(L.hc_ffn_norm),
                        d_sub_xn_ + (size_t)t * Q4_HC_DIM,
                        d_sub_xn_q8_ + (size_t)t * (Q4_HC_DIM / 32), Q4_RMS_EPS, stream_);
                }
                launch_mmvq_batch(wptr(L.hc_ffn_down_inject), (QuantType)L.hc_ffn_down_inject.qtype,
                                  d_sub_xn_, d_sub_xn_q8_, d_lo_inject_b_ + (size_t)s0 * (Q4_HC_LOW_RANK + Q4_HC_MULT),
                                  Q4_HC_LOW_RANK + Q4_HC_MULT, Q4_HC_DIM, bs, 0.25f, false, stream_);
                for (int t = 0; t < bs; ++t) {
                    launch_silu_and_q8(d_lo_inject_b_ + (size_t)(s0 + t) * (Q4_HC_LOW_RANK + Q4_HC_MULT),
                                       d_sub_lo_silu_ + (size_t)t * Q4_HC_LOW_RANK,
                                       d_sub_lo_q8_ + (size_t)t * (Q4_HC_LOW_RANK / 32), Q4_HC_LOW_RANK, stream_);
                }
                launch_mmvq_batch(wptr(L.hc_ffn_up), (QuantType)L.hc_ffn_up.qtype,
                                  d_sub_lo_silu_, d_sub_lo_q8_, d_sub_hc_gate_, Q4_HC_DIM, Q4_HC_LOW_RANK, bs, 1.0f, false, stream_);
                for (int t = 0; t < bs; ++t) {
                    launch_hc_pre_gated_mean_q8(
                        d_sub_xn_ + (size_t)t * Q4_HC_DIM,
                        d_sub_hc_gate_ + (size_t)t * Q4_HC_DIM,
                        d_cur_b_    + (size_t)(s0 + t) * Q4_N_EMBD,
                        d_cur_q8_b_ + (size_t)(s0 + t) * (Q4_N_EMBD / 32), stream_);
                }

                // Shared Expert FFN (overwrites d_moe_out_b_[s0..s0+bs-1])
                launch_shared_expert_batch(
                    wptr(L.ffn_gate_shexp), (QuantType)L.ffn_gate_shexp.qtype,
                    wptr(L.ffn_up_shexp),   (QuantType)L.ffn_up_shexp.qtype,
                    wptr(L.ffn_down_shexp), (QuantType)L.ffn_down_shexp.qtype,
                    (const float*)wptr(L.ffn_gate_inp_shexp),
                    d_cur_b_    + (size_t)s0 * Q4_N_EMBD,
                    d_cur_q8_b_ + (size_t)s0 * (Q4_N_EMBD / 32),
                    d_moe_h_q8_,
                    d_moe_out_b_ + (size_t)s0 * Q4_N_EMBD, bs, false, stream_);

                // Batched Router logits + top-8 renorm -> pinned host-mapped h_router_ids_b_, h_router_w_b_
                launch_mmvq_batch(wptr(L.ffn_gate_inp), (QuantType)L.ffn_gate_inp.qtype,
                                  d_cur_b_ + (size_t)s0 * Q4_N_EMBD, d_cur_q8_b_ + (size_t)s0 * (Q4_N_EMBD / 32),
                                  d_router_logits_b_, Q4_N_EXPERT, Q4_N_EMBD, bs, 1.0f, false, stream_);
                launch_router_topk8_from_logits_batch(
                    d_router_logits_b_, bs,
                    d_router_ids_b_ + (size_t)s0 * 8,
                    d_router_w_b_   + (size_t)s0 * 8, stream_);
            }

            // Wait ONCE per layer for all B tokens' routers (also guarantees all prior-layer unpinned LRU victims are idle!)
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int r = 0; r < OrinExpertCache::PREFILL_RING_SLOTS; ++r) ring_ev_pending[r] = false;

            // Build deduplicated expert -> token buckets (already sorted by ascending expert ID 0..255!)
            for (int e = 0; e < Q4_N_EXPERT; ++e) buckets[e].clear();
            for (int t = 0; t < B; ++t) {
                const int32_t* ids = h_router_ids_b_ + (size_t)t * 8;
                const float*   wts = h_router_w_b_   + (size_t)t * 8;
                for (int k = 0; k < 8; ++k) {
                    int e = ids[k] & 0xFF;
                    buckets[e].push_back({(uint16_t)t, wts[k]});
                }
            }

            // Classify active experts into GPU LRU hits vs sorted sequential misses
            struct HitEntry { int e; const void* dev_ptr; };
            std::vector<HitEntry> hits;
            std::vector<int>      misses;
            hits.reserve(128);
            misses.reserve(256);
            pinned_slots.clear();

            for (int e = 0; e < Q4_N_EXPERT; ++e) {
                if (buckets[e].empty()) continue;
                int slot = -1;
                const void* p = cache.lookup_and_pin_expert(il, e, slot);
                if (p) {
                    hits.push_back({e, p});
                    pinned_slots.push_back(slot);
                } else {
                    misses.push_back(e);
                }
            }

            // Helper to execute 1 expert across all its routed tokens in groups of 8
            auto run_expert = [&](int e, const void* dev_ptr) {
                const auto& vec = buckets[e];
                for (size_t i = 0; i < vec.size(); i += 8) {
                    MoeTokenBatch tb{};
                    int cnt = (int)std::min<size_t>(8, vec.size() - i);
                    tb.count = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        tb.tok_idx[j] = vec[i + j].tok;
                        tb.weights[j] = vec[i + j].weight;
                    }
                    launch_moe_single_expert_batch(
                        dev_ptr, (QuantType)hdr.exp_qtype, hdr.exp_gate_up_bytes,
                        d_cur_q8_b_, tb, d_moe_h_q8_, d_moe_out_b_, stream_);
                }
            };

            // Determine frequency threshold for smart LRU promotion (prevents cache thrashing by 1-tok experts!)
            int promo_cap = std::max(8, cache.num_slots() / Q4_N_LAYERS);
            int promo_thresh = (B <= 4) ? 1 : (B <= 16 ? 2 : std::max(2, (int)(B * 8 / 256)));
            // If we have lots of misses, promote only the top `promo_cap` most frequent missed experts
            std::vector<uint8_t> want_promote(Q4_N_EXPERT, 0);
            if (!misses.empty()) {
                std::vector<std::pair<int, int>> by_freq;
                by_freq.reserve(misses.size());
                for (int e : misses) {
                    if ((int)buckets[e].size() >= promo_thresh) {
                        by_freq.push_back({(int)buckets[e].size(), e});
                    }
                }
                if ((int)by_freq.size() > promo_cap) {
                    std::partial_sort(by_freq.begin(), by_freq.begin() + promo_cap, by_freq.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    by_freq.resize(promo_cap);
                }
                for (const auto& kv : by_freq) want_promote[kv.second] = 1;
            }

            // Kick off first QD=12 sequential io_uring O_DIRECT reads BEFORE running GPU cache hits!
            // (Overlaps initial NVMe seek/DMA completely behind GPU cache-hit MoE compute!)
            constexpr int MAX_INFLIGHT = 12; // 12 in-flight + 4 GPU-cooling = 16 ring slots!
            std::deque<int> idle_rings;
            int ring_exp[OrinExpertCache::PREFILL_RING_SLOTS];
            for (int r = 0; r < OrinExpertCache::PREFILL_RING_SLOTS; ++r) {
                idle_rings.push_back(r);
                ring_exp[r] = -1;
            }
            size_t next_miss = 0;
            int inflight = 0;
            {
                unsigned first_batch = 0;
                while (inflight < MAX_INFLIGHT && next_miss < misses.size()) {
                    int rs = idle_rings.front();
                    idle_rings.pop_front();
                    int e = misses[next_miss++];
                    ring_exp[rs] = e;
                    cache.prep_prefill_read(rs, il, e);
                    inflight++;
                    first_batch++;
                }
                cache.submit_prefill_reads(first_batch);
            }

            // Execute ALL GPU cache-hit experts immediately (overlapped with first 12 NVMe reads!)
            for (const auto& h : hits) {
                run_expert(h.e, h.dev_ptr);
            }

            // Stream all missed experts at full sequential QD=12 NVMe speed!
            while (inflight > 0) {
                int rs = cache.wait_prefill_read();
                if (rs < 0) exit(1);
                inflight--;
                int e = ring_exp[rs];
                ring_exp[rs] = -1;

                run_expert(e, cache.prefill_ring_dev_ptr(rs));

                bool promoted = false;
                if (want_promote[e]) {
                    int v = cache.try_promote_prefill_slot(rs, il, e);
                    if (v >= 0) {
                        pinned_slots.push_back(v);
                        promoted = true;
                        // rs now holds the idle evicted LRU victim buffer -> immediately reusable!
                        ring_ev_pending[rs] = false;
                    }
                }
                if (!promoted) {
                    CUDA_CHECK(cudaEventRecord(prefill_ring_ev_[rs], stream_));
                    ring_ev_pending[rs] = true;
                }
                idle_rings.push_back(rs);

                if (next_miss < misses.size()) {
                    int nrs = idle_rings.front();
                    idle_rings.pop_front();
                    if (ring_ev_pending[nrs]) {
                        CUDA_CHECK(cudaEventSynchronize(prefill_ring_ev_[nrs]));
                        ring_ev_pending[nrs] = false;
                    }
                    int ne = misses[next_miss++];
                    ring_exp[nrs] = ne;
                    cache.prep_prefill_read(nrs, il, ne);
                    cache.submit_prefill_reads(1);
                    inflight++;
                }
            }

            // Unpin all hit/promoted slots for this layer
            cache.unpin_slots(pinned_slots.data(), (int)pinned_slots.size());

            // Post-FFN HC combine for all B tokens
            for (int t = 0; t < B; ++t) {
                launch_hc_combine(
                    d_res_hc_b_ + (size_t)t * Q4_HC_DIM,
                    d_moe_out_b_ + (size_t)t * Q4_N_EMBD,
                    d_lo_inject_b_ + (size_t)t * (Q4_HC_LOW_RANK + Q4_HC_MULT) + Q4_HC_LOW_RANK,
                    stream_);
            }
        }

        // Advance sequence position, PLE history, and token tracking
        if (B >= 2) {
            prev2_tok_ = tokens[B - 2];
            prev1_tok_ = tokens[B - 1];
        } else {
            prev2_tok_ = prev1_tok_;
            prev1_tok_ = tokens[0];
        }
        pos_ += B;
        for (int t = 0; t < B; ++t) {
            history_tokens_.push_back(tokens[t]);
            kv_valid_tokens_.push_back(tokens[t]);
        }

        int32_t next_tok = -1;
        auto th0 = std::chrono::steady_clock::now();
        if (compute_last_logits) {
            // Copy last token's HC residual into d_res_hc_ and run exact head!
            CUDA_CHECK(cudaMemcpyAsync(d_res_hc_, d_res_hc_b_ + (size_t)(B - 1) * Q4_HC_DIM,
                                       Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            if (use_graphs_) {
                cudaGraphExec_t& hg = greedy ? head_greedy_graph_ : head_logits_graph_;
                if (!hg) {
                    cudaGraph_t g = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
                    enqueue_head(greedy);
                    CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&hg, g, nullptr, nullptr, 0));
                    cudaGraphDestroy(g);
                }
                CUDA_CHECK(cudaGraphLaunch(hg, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                if (greedy) next_tok = *argmax_host_;
            } else {
                enqueue_head(greedy);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                if (greedy) next_tok = *argmax_host_;
            }
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        auto t_end = std::chrono::steady_clock::now();

        if (prof) {
            prof->total_ms   += std::chrono::duration<double, std::milli>(t_end - t_start).count();
            prof->io_wait_ms += (cache.stats().io_wait_ms - io_before);
            prof->ple_wait_ms += (cache.stats().ple_wait_ms - ple_before);
            prof->head_ms    += std::chrono::duration<double, std::milli>(t_end - th0).count();
        }
        return next_tok;
    }

    // High-level prefill helper: chunks arbitrary length into PREFILL_B_MAX slices
    // and optionally snapshots sys_snap_ at sys_prefix_len!
    int32_t prefill_tokens(const int32_t* tokens, int n_tok, bool compute_last_logits, bool greedy,
                           int sys_snap_at_pos = -1, StepProfile* prof = nullptr) {
        int32_t next_tok = -1;
        int done = 0;
        while (done < n_tok) {
            int rem = n_tok - done;
            int chunk = std::min(rem, PREFILL_B_MAX);
            // If we want a system-prompt snapshot at an exact boundary inside this chunk, split there!
            if (enable_prefix_cache_ && sys_snap_at_pos > pos_ && sys_snap_at_pos < pos_ + chunk) {
                chunk = sys_snap_at_pos - pos_;
            }
            bool is_last = (done + chunk == n_tok);
            next_tok = forward_prefill_batch(tokens + done, chunk, is_last && compute_last_logits, greedy, prof);
            done += chunk;
            if (enable_prefix_cache_ && sys_snap_at_pos > 0 && pos_ == sys_snap_at_pos) {
                if (!sys_snap_.valid() || sys_snap_.tokens != history_tokens_) {
                    save_snapshot(sys_snap_);
                }
            }
        }
        return next_tok;
    }

    int32_t sample_logits(float temp, int top_k, float top_p, uint64_t& rng_state) {
        if (temp <= 0.0f) {
            launch_argmax_f32(d_logits_, Q4_N_VOCAB, argmax_dev_, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            return *argmax_host_;
        }
        static std::vector<float> h_logits(Q4_N_VOCAB);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits_, Q4_N_VOCAB * sizeof(float), cudaMemcpyDeviceToHost));

        // Partial sort top_k
        int k = std::max(1, std::min(top_k, Q4_N_VOCAB));
        static std::vector<std::pair<float, int32_t>> top;
        top.resize(Q4_N_VOCAB);
        for (int i = 0; i < Q4_N_VOCAB; ++i) top[i] = { h_logits[i], i };
        std::partial_sort(top.begin(), top.begin() + k, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_l = top[0].first;
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            top[i].first = expf((top[i].first - max_l) / temp);
            sum += top[i].first;
        }
        float inv_sum = 1.0f / sum;
        float cum = 0.0f;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            top[i].first *= inv_sum;
            cum += top[i].first;
            if (cum >= top_p) { cut = i + 1; break; }
        }
        float renorm = 0.0f;
        for (int i = 0; i < cut; ++i) renorm += top[i].first;

        // xorshift64*
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        float r = (float)((rng_state * 0x2545F4914F6CDD1DULL) >> 40) / (float)(1ULL << 24) * renorm;
        float acc = 0.0f;
        for (int i = 0; i < cut; ++i) {
            acc += top[i].first;
            if (r <= acc) return top[i].second;
        }
        return top[0].second;
    }
};

} // namespace orin
