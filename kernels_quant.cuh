#pragma once

#include "orin_types.hpp"
#include <cuda_runtime.h>

namespace orin {

// ============================================================================
// Jetson Orin sm_87 Quantized GEMV / Fused MoE / Row-Dequant Kernels
// ============================================================================

// Quantize a float32 vector x[n] into Q8_1 blocks (n must be multiple of 32).
// If scale != 1.0f, multiplies x[i] * scale before quantizing.
void launch_quantize_q8_1(
    const float* x,
    block_q8_1*  y_q8,
    int          n,
    float        scale,
    cudaStream_t stream);

// Dequantize 1 row of token_embd (Q4_K, Q8_0, Q6_K, F16, BF16, F32) -> float[n_embd].
void launch_dequant_row(
    const void*  src_row,
    QuantType    qtype,
    float*       dst,
    int          n,
    cudaStream_t stream);

// Dequantize 16 packed PLE rows (each 128 elems, Q5_0 or IQ4_NL) stored at offsets
// src_offsets[16] inside pinned 4KB-aligned staging pages -> float[2048], multiplied by ple_scale.
void launch_dequant_ple_16rows(
    const uint8_t* staging_base,
    const uint32_t row_byte_offsets[16],
    QuantType      qtype,
    float          ple_scale,
    float*         dst_2048,
    cudaStream_t   stream);

// General Matrix-Vector multiply: y[M] = W[M, K] * x[K]
// Supports W in: QT_Q4_K, QT_Q6_K, QT_Q3_K, QT_Q2_K, QT_Q8_0, QT_Q4_0, QT_BF16, QT_F16, QT_F32.
// x_q8 is pre-quantized Q8_1(x_f32) (used by quantized types; BF16/F16/F32 read x_f32 directly).
// If scale != 1.0f, writes y[r] = scale * dot(W[r], x).
// If accumulate == true, adds into y[r] instead of overwriting.
void launch_mmvq(
    const void*       W,
    QuantType         qtype,
    const float*      x_f32,
    const block_q8_1* x_q8,
    float*            y,
    int               M,
    int               K,
    float             scale,
    bool              accumulate,
    cudaStream_t      stream);

// Fused greedy output head: computes argmax_r (W[r, K] . x) in 64 persistent blocks
// WITHOUT materializing the 1 MB logits vector in DRAM! Writes winning token ID to *out_token_dev.
void launch_mmvq_argmax(
    const void*       W,
    QuantType         qtype,
    const float*      x_f32,
    const block_q8_1* x_q8,
    float*            fallback_logits,
    int               M,
    int               K,
    int32_t*          out_token_dev,
    cudaStream_t      stream);

// Fused MoE Execution for N ready experts (N = 1..8) packed in Orin layout:
// Each expert_ptrs[e] points to:
//   [0 .. exp_gate_up_bytes): 512 interleaved row pairs (gate_row[r], up_row[r]), K = 2048
//   [exp_gate_up_bytes ..):   2048 rows of W_down, K = 512
//
// Computes for e = 0..batch.count-1:
//   h[e][r] = silu(W_gate[e][r] . x) * (W_up[e][r] . x)   (r = 0..511), quantized directly to Q8_1 in scratch_h_q8!
//   moe_out[row] (+)= sum_{e=0..N-1} batch.weights[e] * (W_down[e][row] . h[e])  (row = 0..2047)
//
// scratch_h_q8 must hold at least 8 * (512/32) = 128 block_q8_1 (4608 bytes).
// If accumulate == false, overwrites moe_out; if true, adds into moe_out (used when streaming misses!).
void launch_moe_experts_fused(
    const ExpertBatchDesc& batch,
    QuantType              exp_qtype,
    uint32_t               exp_gate_up_bytes,
    const block_q8_1*      x_q8,        // [2048/32 = 64] block_q8_1
    block_q8_1*            scratch_h_q8,// [8 * 16 = 128] block_q8_1
    float*                 moe_out,     // [2048]
    bool                   accumulate,
    cudaStream_t           stream);

// Fused Shared Expert FFN:
//   h[r] = silu(W_gate_shexp[r] . x) * (W_up_shexp[r] . x), r=0..511 -> Q8_1
//   gate_scalar = sigmoid(dot(w_gate_inp_shexp, x_f32))
//   out[row] = gate_scalar * (W_down_shexp[row] . h)   (or accumulates into out if accumulate==true)
void launch_shared_expert_fused(
    const void*       W_gate, QuantType qt_gate,
    const void*       W_up,   QuantType qt_up,
    const void*       W_down, QuantType qt_down,
    const float*      w_shexp_gate_inp, // [2048] F32
    const float*      x_f32,            // [2048] F32
    const block_q8_1* x_q8,             // [64] block_q8_1
    block_q8_1*       scratch_h_q8,     // [16] block_q8_1
    float*            out,              // [2048] F32
    bool              accumulate,
    cudaStream_t      stream);

// ============================================================================
// Batched Prefill Quantized GEMM / Shared Expert / Single-Expert MoE Kernels
// ============================================================================

// Batched matrix multiply: y[b, r] (+)= scale * (W[r] . x[b]) for b = 0..B-1.
// Reads each weight row ONCE across tiles of up to 8 tokens (4 tokens for K=8192).
// Layout: x_f32[B * K], x_q8[B * (K/32)], y[B * M].
void launch_mmvq_batch(
    const void*       W,
    QuantType         qtype,
    const float*      x_f32_batch,
    const block_q8_1* x_q8_batch,
    float*            y_batch,
    int               M,
    int               K,
    int               B,
    float             scale,
    bool              accumulate,
    cudaStream_t      stream);

// Batched Shared Expert FFN over B tokens (B <= 64):
//   Reads W_gate, W_up, W_down ONCE per tile of 8 tokens.
//   scratch_h_q8 must hold at least 8 * 16 = 128 block_q8_1.
void launch_shared_expert_batch(
    const void*       W_gate, QuantType qt_gate,
    const void*       W_up,   QuantType qt_up,
    const void*       W_down, QuantType qt_down,
    const float*      w_shexp_gate_inp, // [2048] F32
    const float*      x_f32_batch,      // [B * 2048] F32
    const block_q8_1* x_q8_batch,       // [B * 64] block_q8_1
    block_q8_1*       scratch_h_q8,     // [128] block_q8_1
    float*            out_batch,        // [B * 2048] F32
    int               B,
    bool              accumulate,
    cudaStream_t      stream);

// Single-Expert Batched MoE: reads 1 packed expert [gate_up | down] ONCE across
// tok_batch.count (1..8) DISTINCT tokens and accumulates into all_moe_out[tok_idx[b] * 2048].
void launch_moe_single_expert_batch(
    const void*          expert_ptr,
    QuantType            exp_qtype,
    uint32_t             exp_gate_up_bytes,
    const block_q8_1*    all_x_q8,      // [B_chunk * 64] block_q8_1
    const MoeTokenBatch& tok_batch,
    block_q8_1*          scratch_h_q8,  // [128] block_q8_1
    float*               all_moe_out,   // [B_chunk * 2048] F32
    cudaStream_t         stream);

} // namespace orin
