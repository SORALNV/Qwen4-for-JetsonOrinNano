#pragma once

#include "orin_types.hpp"
#include <cuda_runtime.h>

namespace orin {

// ============================================================================
// Jetson Orin sm_87 Fused Qwen4-35B-A3B Transformer Operation Kernels
// ============================================================================

// Initialize wide Hyper-Connection residual: res_hc[4, 2048] = repeat(inp[2048], 4)
void launch_hc_init(
    const float* inp_2048,
    float*       res_hc_8192,
    cudaStream_t stream);

// Step 1 of build_hc_mix:
//   For each stream c in 0..3:
//     rms_c = rsqrt(mean(res_hc[c, 0..2047]^2) + eps)
//     xn[c, i] = res_hc[c, i] * rms_c * w_norm[c, i]
//   Also quantizes xn[8192] directly into xn_q8[256] (for hc_down_inject mmvq!).
void launch_hc_grouped_rmsnorm_q8(
    const float* res_hc,   // [4, 2048] = [8192]
    const float* w_norm,   // [4, 2048] = [8192] F32 (converter already folded 1+w)
    float*       xn,       // [8192] F32
    block_q8_1*  xn_q8,    // [8192/32 = 256] block_q8_1
    float        eps,
    cudaStream_t stream, int batch = 1);

// Step 2b of build_hc_mix (after lo_inject[260] = (1/4) * W_down_inject @ xn):
//   lo_silu[i] = silu(lo_inject[i]) for i in 0..255, quantized directly into lo_q8[8]!
//   (inject is simply lo_inject[256..259], untouched!)
void launch_silu_and_q8(
    const float* in_f32,
    float*       out_f32,  // may alias in_f32
    block_q8_1*  out_q8,
    int          n,
    cudaStream_t stream, int batch = 1);

// Step 3 of build_hc_mix (after gate[8192] = W_up @ lo_silu):
//   mixed[i] = 0.25f * sum_{c=0..3} xn[c*2048 + i] * sigmoid(gate[c*2048 + i])
//   Also quantizes mixed[2048] directly into mixed_q8[64]!
void launch_hc_pre_gated_mean_q8(
    const float* xn,       // [4, 2048]
    const float* gate,     // [4, 2048]
    float*       mixed,    // [2048] F32
    block_q8_1*  mixed_q8, // [64] block_q8_1
    cudaStream_t stream, int batch = 1);

// build_hc_combine:
//   res_hc[c*2048 + i] += (2.0f * sigmoid(inject[c])) * block_out[i]
void launch_hc_combine(
    float*       res_hc,    // [4, 2048] in-place
    const float* block_out, // [2048]
    const float* inject,    // [4]
    cudaStream_t stream, int batch = 1);

// Fused build_hc_combine + next grouped RMSNorm + Q8_1 (saves 40 launches & DRAM round-trips!)
void launch_hc_combine_rmsnorm_q8(
    float*       res_hc,    // [4, 2048] updated in-place
    const float* block_out, // [2048]
    const float* inject,    // [4]
    const float* w_norm,    // [8192] F32
    float*       xn,        // [8192] F32
    block_q8_1*  xn_q8,     // [256] block_q8_1
    float        eps,
    cudaStream_t stream, int batch = 1);

// ============================================================================
// Fused Linear Attention (GDN) Decode Kernel — 1 MEGA-KERNEL replacing 14 ops!
// ============================================================================
// Inputs:
//   qkvz[12288]     = [qkv(8192) | z(4096)]
//   ba[64]          = [beta_raw(32) | alpha_raw(32)]
//   conv_state      = [8192, 3] F32  (layout: conv_state[c * 3 + k], k=0 oldest..2 newest)
//   conv_weight     = [8192, 4] F32  (ggml [4, 8192]: conv_weight[c * 4 + k], k=0..3)
//   ssm_dt[32]      = F32 bias
//   ssm_a[32]       = F32 (-exp(A_log))
//   ssm_norm[128]   = F32 RMSNorm weight per head_v_dim
//   ssm_state       = [32, 128, 128] F32 (transposed layout matching ggml: S[h][col][i])
//
// Performs in exact qwen4exp order:
//   1. Depthwise causal conv1d (kernel=4) on qkv[0..8191] with conv_state, shifts conv_state, applies SiLU -> qkv_conv[8192]
//      (stored in scratch_qkv_conv[8192])
//   2. L2-normalizes q_conv[16, 128] and k_conv[16, 128] with eps = 1e-6: x / sqrt(sum(x^2) + eps)
//   3. For each head h in 0..31 (kv_head = h % 16, NOT h / 2!):
//        beta = sigmoid(ba[h])
//        g = exp(ssm_a[h] * softplus(ba[32 + h] + ssm_dt[h]))
//        kv[col] = sum_i S[h][col][i] * k[i]
//        delta[col] = (v[col] - g * kv[col]) * beta
//        S[h][col][i] = g * S[h][col][i] + k[i] * delta[col]
//        o[col] = (sum_i S[h][col][i] * q[i]) * (1.0f / sqrt(128.0f))
//   4. Gated RMSNorm per head (128 elems):
//        out[h, j] = (o[h, j] / sqrt(mean(o[h]^2) + eps)) * ssm_norm[j] * sigmoid(z[h, j])
//   5. Quantizes final_out[4096] directly into final_out_q8[128] for ssm_out MMVQ!
void launch_gdn_fused_decode(
    const float* qkvz,          // [12288]
    const float* ba,            // [64]
    float*       conv_state,    // [8192 * 3] in-place updated
    const float* conv_weight,   // [8192 * 4]
    const float* ssm_dt,        // [32]
    const float* ssm_a,         // [32]
    const float* ssm_norm,      // [128]
    float*       ssm_state,     // [32 * 128 * 128] in-place updated
    float*       scratch_qkv,   // [8192] temporary buffer
    float*       final_out,     // [4096] F32
    block_q8_1*  final_out_q8,  // [128] block_q8_1
    float        eps,
    cudaStream_t stream);

// ============================================================================
// Full Attention + QSA K-Pool Indexer Decode Kernels (10 layers)
// ============================================================================
// Step 1: Fused Q/K RMSNorm + Partial IMRoPE (first 64 dims of 256, NEOX half-split
//   pair (k, k+32), freq_base=1e7) + Split Q/gate from Qcur_full[16, 2, 256] +
//   Store K_cur[2, 256] & V_cur[2, 256] into KV cache[pos] (F16).
void launch_qsa_prep_and_kv_store(
    const float* Qcur_full,   // [16 * 512] interleaved [Q(256), gate(256)] per head
    const float* Kcur,        // [2 * 256]
    const float* Vcur,        // [2 * 256]
    const float* q_norm_w,    // [256] F32
    const float* k_norm_w,    // [256] F32
    int          pos,         // current sequence position
    float*       Q_out,       // [16 * 256] F32 (normed + rotated)
    float*       gate_out,    // [16 * 256] F32 (extracted gate)
    __half*      k_cache,     // [max_ctx, 2, 256] F16
    __half*      v_cache,     // [max_ctx, 2, 256] F16
    float        eps,
    cudaStream_t stream);

// Step 2: QSA Indexer key store & k-pool update (called every token on full-attn layers).
// Stores raw k_idx[128] into idx_k_raw[pos]; whenever (pos + 1) % 4 == 0,
// computes pooled key = RoPE(RMSNorm(mean(raw[pos-3..pos]), idx_k_norm), pos - 3)
// and stores into idx_k_pool[pos / 4].
void launch_qsa_indexer_update(
    const float* k_raw,       // [128] F32
    const float* idx_k_norm,  // [128] F32
    int          pos,
    float*       idx_k_raw,   // [max_ctx, 128] F32
    __half*      idx_k_pool,  // [max_ctx/4, 128] F16
    float        eps,
    cudaStream_t stream);

// Step 3: QSA Block Selection (only needed when seq_len > Q4_IDX_TOP_K = 2048).
// Computes Q_idx = RoPE(RMSNorm(q_idx_raw[4, 128], idx_q_norm), pos),
// scores every pooled block p in 0..n_pool-1:
//   score[p] = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(Q_idx[h], idx_k_pool[p]))
// selects top (Q4_IDX_TOP_K / 4 = 512) pool indices into sel_pools[512].
void launch_qsa_indexer_select(
    const float*  q_idx_raw,   // [4 * 128] F32
    const float*  idx_q_norm,  // [128] F32
    const __half* idx_k_pool,  // [n_pool, 128] F16
    int           pos,
    int           n_pool,
    int           n_top_pool,  // 512
    int32_t*      sel_pools,   // [n_top_pool] output pool indices
    float         eps,
    cudaStream_t  stream);

// Step 4: FlashDecoding GQA Attention (16 Q heads : 2 KV heads, head_dim=256)
//   + fused `* sigmoid(gate)` + quantize to Q8_1 for `wo`!
//   If sel_pools == nullptr (seq_len <= 2048), attends densely to 0..seq_len-1.
//   If sel_pools != nullptr, attends to the selected blocks (4*p + 0..3) plus tail tokens.
void launch_qsa_flash_decode_gated_q8(
    const float*   Q,           // [16, 256] F32
    const float*   gate,        // [16, 256] F32
    const __half*  k_cache,     // [max_ctx, 2, 256] F16
    const __half*  v_cache,     // [max_ctx, 2, 256] F16
    int            seq_len,     // pos + 1
    const int32_t* sel_pools,   // nullptr if dense (seq_len <= 2048)
    int            n_top_pool,  // 512 if sparse
    int            tail_start,  // n_pool * 4
    float*         attn_out,    // [4096] F32
    block_q8_1*    attn_out_q8, // [128] block_q8_1
    cudaStream_t   stream);

// ============================================================================
// PLE (Per-Layer N-Gram Embedding) Layer 1 Fused Kernel
// ============================================================================
// Given ple_key_proj[8192] = W_ple_key @ ple_emb, ple_val_proj[2048] = W_ple_val @ ple_emb:
//   1. key = grouped_norm(ple_key_proj, ple_norm_key)
//      query = grouped_norm(res_hc, ple_norm_query)
//   2. Per stream c in 0..3:
//        s_c = dot(key[c], query[c]) / sqrt(2048)
//        gate_c = sigmoid(sgn(s_c) * sqrt(max(|s_c|, 1e-6f)))
//        gated[c, i] = ple_val_proj[i] * gate_c
//   3. normalized = grouped_norm(gated, ple_norm_conv)
//   4. Dilated causal depthwise conv1d (kernel=4, dilation=3, hist=9) using ple_conv_state[8192, 9]:
//        out_conv[j] = silu(w[0]*hist[j, 0] + w[1]*hist[j, 3] + w[2]*hist[j, 6] + w[3]*normalized[j])
//        shifts ple_conv_state[j, 0..8] left by 1, puts normalized[j] at index 8
//   5. res_hc[j] += gated[j] + out_conv[j]
void launch_ple_layer1_fused(
    float*       res_hc,         // [8192] in-place updated
    const float* ple_key_proj,   // [8192]
    const float* ple_val_proj,   // [2048]
    const float* ple_norm_key,   // [8192] F32
    const float* ple_norm_query, // [8192] F32
    const float* ple_norm_conv,  // [8192] F32
    const void*  ple_conv1d,     // [8192 * 4] F16 or BF16 (ggml [4, 8192]: w[j*4 + k])
    QuantType    ple_conv_qtype, // QT_F16 or QT_BF16
    float*       ple_conv_state, // [8192 * 9] F32 in-place updated (oldest at 0..newest at 8)
    float        eps,
    cudaStream_t stream);

// ============================================================================
// MoE Router Top-8 Softmax Renorm + Zero-Copy Pinned Mailbox Write
// ============================================================================
// Computes logits[e] = dot(W_router[e], cur) for e=0..255 (W_router is F16 or F32),
// softmax over all 256 logits, picks top-8 (highest prob), normalizes their 8 probs
// to sum == 1.0f, writes ids[8] & weights[8] to *mailbox_dev, executes
// __threadfence_system(), and writes mailbox_dev->seq = seq_id!
// If seq_id == 0, increments an internal monotonic device counter (CUDA-Graph safe!).
void launch_router_topk8_pinned(
    const void*          W_router,     // [256, 2048] F16 or F32
    QuantType            router_qtype, // QT_F16 or QT_F32
    const float*         cur,          // [2048] F32
    PinnedRouterMailbox* mailbox_dev,  // mapped pinned host pointer (device address)
    uint32_t             seq_id,       // 0 = auto-increment on GPU (CUDA Graph friendly)
    cudaStream_t         stream);

// Fast GPU Argmax over logits[n_vocab] -> writes best token id to pinned_argmax_dev
void launch_argmax_f32(
    const float* logits,
    int          n_vocab,
    int32_t*     pinned_out_dev,
    cudaStream_t stream);

// Batched MoE Router Top-8 Softmax Renorm from precomputed logits_batch[B, 256]:
//   Writes top-8 expert IDs to out_ids[B, 8] and normalized weights to out_weights[B, 8].
void launch_router_topk8_from_logits_batch(
    const float* logits_batch, // [B * 256] F32
    int          B,
    int32_t*     out_ids,      // [B * 8]
    float*       out_weights,  // [B * 8]
    cudaStream_t stream);

} // namespace orin
