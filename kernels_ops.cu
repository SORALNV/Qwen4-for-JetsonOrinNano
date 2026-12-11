// ============================================================================
// orin-qwen4 — Jetson Orin Nano Super (sm_87) fused decode kernels.
//
// Every formula below is a line-by-line match of the llama.cpp-qwen4 reference:
//   src/llama.cpp-qwen4/src/models/qwen4exp.cpp
//   src/llama.cpp-qwen4/ggml/src/ggml-cuda/gated_delta_net.cu
//   src/llama.cpp-qwen4/ggml/src/ggml-cuda/{norm,unary,quantize,lightning-indexer}.cu
//   src/llama.cpp-qwen4/ggml/src/ggml-cpu/ops.cpp  (rope / im2col / ssm_conv)
//
// Build: nvcc -O3 -std=c++17 -arch=sm_87
// ============================================================================
#include "kernels_ops.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace orin {
namespace {

// ----------------------------------------------------------------------------
// scalar helpers (identical to the ggml CUDA ops they replace)
// ----------------------------------------------------------------------------

// ggml_cuda_op_silu_single
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// ggml op_softplus
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ggml op_sgn
__device__ __forceinline__ float sgn_f(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }

__device__ __forceinline__ float neg_inf_f() { return __int_as_float(0xff800000); }

// ----------------------------------------------------------------------------
// warp / block reductions
// ----------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// argmax/argmin style reduce inside a warp: value first, smaller index wins ties
__device__ __forceinline__ void warp_max_idx(float& bv, int& bi) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
}

// sh must hold nwarps + 1 floats; the sum is broadcast back to the whole block.
__device__ __forceinline__ float block_sum(float v, float* sh, int nwarps) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < nwarps; ++i) t += sh[i];
        sh[nwarps] = t;
    }
    __syncthreads();
    const float r = sh[nwarps];
    __syncthreads();
    return r;
}

// ----------------------------------------------------------------------------
// Q8_1 quantization — exact ggml block layout:
//   d = amax / 127, qs[i] = roundf(x[i] / d) clamped to [-127, 127],
//   ds = __halves2half2(d, d * sum(qs))
// ----------------------------------------------------------------------------
__device__ __forceinline__ int q8_1_q(float x, float id) {
    const int v = (int) roundf(x * id);
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

// one warp quantizes one 32-element block (each lane owns one value)
__device__ __forceinline__ void q8_1_store_warp(float x, block_q8_1* __restrict__ dst, int lane) {
    const float amax = warp_max(fabsf(x));

    const float d  = amax / 127.0f;
    const float id = (amax == 0.0f) ? 0.0f : (1.0f / d);

    const int q = q8_1_q(x, id);
    dst->qs[lane] = (int8_t) q;

    int s = q;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    const int s_hi = __shfl_sync(0xffffffffu, s, 16);
    if (lane == 0) {
        dst->d      = d;
        dst->sum_lo = (int16_t) s;
        dst->sum_hi = (int16_t) s_hi;
    }
}

// ----------------------------------------------------------------------------
// partial rotary. Qwen4-EXP uses LLAMA_ROPE_TYPE_IMROPE with n_rot = 64:
// for text-only input pos_t == pos_h == pos_w == pos_e, so every sector uses the
// same theta and the op degenerates to plain NEOX rope over the first n_rot
// channels: pairs (k, k + n_rot/2), theta_k = pos * base^(-2k/n_rot).
// ----------------------------------------------------------------------------
__device__ __forceinline__ float rope_theta_scale(int n_rot, float freq_base) {
    return powf(freq_base, -2.0f / (float) n_rot);
}

__device__ __forceinline__ void rope_pair_cs(int k, float pos, float theta_scale, float& c, float& s) {
    // mirrors ggml: theta starts at pos and is multiplied by theta_scale per step
    float theta = pos;
    for (int i = 0; i < k; ++i) theta *= theta_scale;
    c = cosf(theta);
    s = sinf(theta);
}

// ----------------------------------------------------------------------------
// F16 <-> F32 unpacking straight from register bits (no addressable temporaries,
// so nothing is spilled to local memory in the hot loops)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float2 half2_from_word(uint32_t w) {
    return __half22float2(__halves2half2(__ushort_as_half((unsigned short) (w & 0xffffu)),
                                         __ushort_as_half((unsigned short) (w >> 16))));
}

// one 16-byte load carrying 8 F16 values
__device__ __forceinline__ void unpack_half8(const float4 raw, float (&o)[8]) {
    float2 f;
    f = half2_from_word(__float_as_uint(raw.x)); o[0] = f.x; o[1] = f.y;
    f = half2_from_word(__float_as_uint(raw.y)); o[2] = f.x; o[3] = f.y;
    f = half2_from_word(__float_as_uint(raw.z)); o[4] = f.x; o[5] = f.y;
    f = half2_from_word(__float_as_uint(raw.w)); o[6] = f.x; o[7] = f.y;
}

// ----------------------------------------------------------------------------
// static device scratch — keeps the public API free of extra arguments
// ----------------------------------------------------------------------------
constexpr int kSelScratch = 16384; // >= max_ctx / Q4_IDX_KPOOL pools

__device__ float   g_sel_scores[kSelScratch];    // QSA indexer scores
__device__ float   g_router_logits[Q4_N_EXPERT]; // MoE router logits
__device__ float   g_argmax_val[512];            // argmax stage-1 values
__device__ int32_t g_argmax_idx[512];            // argmax stage-1 indices
__device__ float    g_ple[8];                     // PLE: gate[0..3], sum(val^2)
__device__ uint32_t g_router_seq_dev = 0;         // monotonic seq for CUDA-Graph router

// ============================================================================
// Hyper-Connection kernels
// ============================================================================

// res_hc[c * 2048 + i] = inp[i]  (ggml_repeat_4d of the embedding over hc)
__global__ void k_hc_init(const float* __restrict__ inp, float* __restrict__ res) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q4_HC_DIM) {
        res[i] = inp[i - (i / Q4_N_EMBD) * Q4_N_EMBD];
    }
}

// build_hc_mix step 1 (optionally fused with preceding hc_combine!):
//   if FUSE_COMBINE: res[c, i] += block_out[i] * (2 * sigmoid(inject[c]))
//   xn[i] = rms_norm(res_hc, eps)[i] * w_norm[i]   (norm over n_embd per stream)
//   + quantize xn[8192] -> xn_q8[256]
// 4 blocks (one per stream), 256 threads (8 warps): 100% coalesced 128B transactions!
template <bool FUSE_COMBINE>
__global__ void __launch_bounds__(256) k_hc_grouped_rmsnorm_q8_v2(
        float*       __restrict__ res,
        const float* __restrict__ block_out,
        const float* __restrict__ inject,
        const float* __restrict__ w,
              float* __restrict__ xn,
        block_q8_1*  __restrict__ xn_q8,
        float eps) {
    __shared__ float red[9];  // eight warp sums plus the block total
    const int t = blockIdx.y;
    res   += t * Q4_HC_DIM;
    xn    += t * Q4_HC_DIM;
    xn_q8 += t * (Q4_HC_DIM / 32);
    if constexpr (FUSE_COMBINE) {
        block_out += t * Q4_N_EMBD;
        inject    += t * (Q4_HC_LOW_RANK + Q4_HC_MULT);
    }

    const int c    = blockIdx.x;
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31
    const int c_off = c * Q4_N_EMBD;
    const float inj_w = FUSE_COMBINE ? (2.0f * sigmoid_f(inject[c])) : 0.0f;

    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i   = (warp * 8 + k) * 32 + lane;
        const int idx = c_off + i;
        float v = res[idx];
        if constexpr (FUSE_COMBINE) {
            v = v + block_out[i] * inj_w;
            res[idx] = v;
        }
        xv[k] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red, 8);
    const float scale = rsqrtf(ss * (1.0f / (float) Q4_N_EMBD) + eps);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int b   = warp * 8 + k;
        const int idx = c_off + b * 32 + lane;
        const float y = scale * xv[k] * w[idx];
        xn[idx] = y;
        q8_1_store_warp(y, xn_q8 + c * (Q4_N_EMBD / 32) + b, lane);
    }
}

// lo_silu = silu(lo_inject[0..n-1]) plus its Q8_1 quantization
__global__ void k_silu_q8(
        const float* __restrict__ in,
              float* __restrict__ out,
        block_q8_1*  __restrict__ out_q8,
        int n) {
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 32 + lane;

    // Input rows include the four HC injection coefficients after the low-rank values.
    in     += blockIdx.y * (n + Q4_HC_MULT);
    out    += blockIdx.y * n;
    out_q8 += blockIdx.y * gridDim.x;
    const float x = (idx < n) ? in[idx] : 0.0f;
    const float y = silu_f(x);

    if (idx < n) out[idx] = y;
    q8_1_store_warp(y, out_q8 + blockIdx.x, lane);
}

// build_hc_mix step 3:
//   mixed[i] = (1/hc) * sum_{c} xn[c, i] * sigmoid(gate[c, i])
__global__ void k_hc_pre_gated_mean_q8(
        const float* __restrict__ xn,
        const float* __restrict__ gate,
              float* __restrict__ mixed,
        block_q8_1*  __restrict__ mixed_q8) {
    const int lane = threadIdx.x & 31;
    const int i    = blockIdx.x * 32 + lane;

    xn       += blockIdx.y * Q4_HC_DIM;
    gate     += blockIdx.y * Q4_HC_DIM;
    mixed    += blockIdx.y * Q4_N_EMBD;
    mixed_q8 += blockIdx.y * (Q4_N_EMBD / 32);

    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < Q4_HC_MULT; ++c) {
        const int k = i + c * Q4_N_EMBD;
        acc += xn[k] * sigmoid_f(gate[k]);
    }
    const float m = acc * (1.0f / (float) Q4_HC_MULT);

    mixed[i] = m;
    q8_1_store_warp(m, mixed_q8 + blockIdx.x, lane);
}

// build_hc_combine: res_hc[c, i] += (2 * sigmoid(inject[c])) * block_out[i]
__global__ void k_hc_combine(
        float*       __restrict__ res,
        const float* __restrict__ block_out,
        const float* __restrict__ inject) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Q4_HC_DIM) return;

    res       += blockIdx.y * Q4_HC_DIM;
    block_out += blockIdx.y * Q4_N_EMBD;
    inject    += blockIdx.y * (Q4_HC_LOW_RANK + Q4_HC_MULT);

    const int c = idx / Q4_N_EMBD;
    const int i = idx - c * Q4_N_EMBD;

    const float w = 2.0f * sigmoid_f(inject[c]);
    res[idx] = res[idx] + block_out[i] * w;
}

// ============================================================================
// Fused Linear Attention (Gated Delta Net) decode — 30 layers
// ============================================================================

// step 1: depthwise causal conv1d (kernel = 4) + SiLU
//   raw = w[0]*st[0] + w[1]*st[1] + w[2]*st[2] + w[3]*x
//   st[0] = st[1]; st[1] = st[2]; st[2] = x
__global__ void k_gdn_conv(
        const float* __restrict__ qkv,
              float* __restrict__ conv_state,
        const float* __restrict__ conv_weight,
              float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= Q4_SSM_CONV_DIM) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_weight + c * Q4_SSM_CONV_K);

    float* st = conv_state + c * (Q4_SSM_CONV_K - 1);
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float x  = qkv[c];

    const float raw = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x;

    st[0] = s1;
    st[1] = s2;
    st[2] = x;

    out[c] = silu_f(raw);
}

// step 2: L2 normalization of every 128-element q/k head.
//   build_gdn_l2_norm == ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))
//                     == x / sqrt(sum(x^2) + eps)
// heads 0..15 are q (conv[0..2047]), 16..31 are k (conv[2048..4095]) — the dense
// head*128 mapping covers both regions. v (conv[4096..8191]) is NOT normalized.
__global__ void k_gdn_l2norm(float* __restrict__ conv, float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int head = blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (head >= 2 * Q4_SSM_N_K_HEADS) return;

    float4* p = reinterpret_cast<float4*>(conv + head * 128) + lane;
    float4  x = *p;

    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    ss = warp_sum(ss);

    const float inv = rsqrtf(ss + eps);

    x.x *= inv;
    x.y *= inv;
    x.z *= inv;
    x.w *= inv;
    *p = x;
}

// steps 3 + 4: delta-net state update, gated RMSNorm and Q8_1 quantization.
// One block per v-head (32 blocks over 8 SMs), 8 warps, one warp per state
// column: the [128, 128] state of the head is read once and written once.
__global__ void k_gdn_delta_gated(
        const float* __restrict__ conv,       // [8192] silu'd (+ L2-normed q/k)
        const float* __restrict__ z,          // [4096] qkvz + 8192
        const float* __restrict__ ba,         // [64]  beta(32) | alpha(32)
        const float* __restrict__ ssm_dt,     // [32]
        const float* __restrict__ ssm_a,      // [32]
        const float* __restrict__ ssm_norm,   // [128]
              float* __restrict__ state,      // [32][128][128], in place
              float* __restrict__ final_out,  // [4096]
        block_q8_1*  __restrict__ out_q8,     // [128]
        float eps) {
    __shared__ __align__(16) float o_sh[128];
    __shared__ float sq_sh[8];
    __shared__ float s_rms;

    const int h    = blockIdx.x;                  // v-head
    const int kh   = h & (Q4_SSM_N_K_HEADS - 1);  // kh = h % 16  (NOT h / 2)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float beta = sigmoid_f(ba[h]);
    const float a_sp = softplus_f(ba[32 + h] + ssm_dt[h]);
    const float g    = expf(ssm_a[h] * a_sp);

    const float4 q4 = *reinterpret_cast<const float4*>(conv + kh * 128 + lane * 4);
    const float4 k4 = *reinterpret_cast<const float4*>(conv + 2048 + kh * 128 + lane * 4);

    const float* v = conv + 4096 + h * 128;
    float* S = state + (size_t) h * (128 * 128);

    float sq = 0.0f;

    // each warp owns 16 consecutive state columns, 4 columns in flight
    const int col0 = warp * 16;
    for (int c = col0; c < col0 + 16; c += 4) {
        float4* p0 = reinterpret_cast<float4*>(S + (c + 0) * 128) + lane;
        float4* p1 = reinterpret_cast<float4*>(S + (c + 1) * 128) + lane;
        float4* p2 = reinterpret_cast<float4*>(S + (c + 2) * 128) + lane;
        float4* p3 = reinterpret_cast<float4*>(S + (c + 3) * 128) + lane;

        float4 s0 = *p0;
        float4 s1 = *p1;
        float4 s2 = *p2;
        float4 s3 = *p3;

        // kv[col] = sum_i S[col][i] * k[i]
        const float kv0 = warp_sum(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
        const float kv1 = warp_sum(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
        const float kv2 = warp_sum(s2.x * k4.x + s2.y * k4.y + s2.z * k4.z + s2.w * k4.w);
        const float kv3 = warp_sum(s3.x * k4.x + s3.y * k4.y + s3.z * k4.z + s3.w * k4.w);

        // delta[col] = (v[col] - g * kv[col]) * beta
        const float d0 = (v[c + 0] - g * kv0) * beta;
        const float d1 = (v[c + 1] - g * kv1) * beta;
        const float d2 = (v[c + 2] - g * kv2) * beta;
        const float d3 = (v[c + 3] - g * kv3) * beta;

        // S[col][i] = g * S[col][i] + k[i] * delta[col]
        s0.x = g * s0.x + k4.x * d0;
        s0.y = g * s0.y + k4.y * d0;
        s0.z = g * s0.z + k4.z * d0;
        s0.w = g * s0.w + k4.w * d0;

        s1.x = g * s1.x + k4.x * d1;
        s1.y = g * s1.y + k4.y * d1;
        s1.z = g * s1.z + k4.z * d1;
        s1.w = g * s1.w + k4.w * d1;

        s2.x = g * s2.x + k4.x * d2;
        s2.y = g * s2.y + k4.y * d2;
        s2.z = g * s2.z + k4.z * d2;
        s2.w = g * s2.w + k4.w * d2;

        s3.x = g * s3.x + k4.x * d3;
        s3.y = g * s3.y + k4.y * d3;
        s3.z = g * s3.z + k4.z * d3;
        s3.w = g * s3.w + k4.w * d3;

        // o[col] = (sum_i S_new[col][i] * q[i]) * 1/sqrt(128)
        const float o0 = warp_sum(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w) * 0.08838834764831845f;
        const float o1 = warp_sum(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w) * 0.08838834764831845f;
        const float o2 = warp_sum(s2.x * q4.x + s2.y * q4.y + s2.z * q4.z + s2.w * q4.w) * 0.08838834764831845f;
        const float o3 = warp_sum(s3.x * q4.x + s3.y * q4.y + s3.z * q4.z + s3.w * q4.w) * 0.08838834764831845f;

        *p0 = s0;
        *p1 = s1;
        *p2 = s2;
        *p3 = s3;

        if (lane == 0) {
            o_sh[c + 0] = o0;
            o_sh[c + 1] = o1;
            o_sh[c + 2] = o2;
            o_sh[c + 3] = o3;
            sq += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
        }
    }

    // ---- gated RMSNorm per v-head (sigmoid gate, not silu: build_norm_gated) ----
    if (lane == 0) sq_sh[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sq_sh[i];
        s_rms = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const int j = threadIdx.x;                    // warps 0..3 cover the 128 channels
    if (j < 128) {
        const float rms = s_rms;
        // out = ((rms * o) * ssm_norm) * sigmoid(z)
        const float outv = (rms * o_sh[j]) * ssm_norm[j] * sigmoid_f(z[h * 128 + j]);
        final_out[h * 128 + j] = outv;
        q8_1_store_warp(outv, out_q8 + h * 4 + (j >> 5), lane);
    }
}

// ============================================================================
// Full Attention (QSA) + K-Pool Indexer — 10 layers
// ============================================================================

// Q heads: RMSNorm(attn_q_norm) + partial rope + split the interleaved gate.
// KV heads: RMSNorm(attn_k_norm) + partial rope, stored as F16 with V.
// grid.x 0..15 = q heads, 16..17 = kv heads; 256 threads each.
__global__ void k_qsa_prep(
        const float* __restrict__ Qcur_full,
        const float* __restrict__ Kcur,
        const float* __restrict__ Vcur,
        const float* __restrict__ q_norm_w,
        const float* __restrict__ k_norm_w,
        int pos,
              float*  __restrict__ Q_out,
              float*  __restrict__ gate_out,
              __half* __restrict__ k_cache,
              __half* __restrict__ v_cache,
        float eps) {
    __shared__ __align__(16) float sh[256];
    __shared__ float red[9];

    const int  tid = threadIdx.x;
    const bool isq = blockIdx.x < Q4_N_HEAD;
    const int  hd  = isq ? blockIdx.x : (blockIdx.x - Q4_N_HEAD);

    float x;
    const float* wnorm;
    if (isq) {
        x = Qcur_full[hd * 512 + tid];
        gate_out[hd * 256 + tid] = Qcur_full[hd * 512 + 256 + tid];
        wnorm = q_norm_w;
    } else {
        x = Kcur[hd * 256 + tid];
        wnorm = k_norm_w;
    }

    const float ss    = block_sum(x * x, red, (int) (blockDim.x >> 5));
    const float scale = rsqrtf(ss * (1.0f / 256.0f) + eps);
    const float y     = scale * x * wnorm[tid];

    sh[tid] = y;
    __syncthreads();

    __half* kdst = k_cache + (size_t) pos * (Q4_N_HEAD_KV * 256) + hd * 256;

    if (tid < Q4_ROPE_DIM / 2) {
        const int k  = tid;
        const float c0 = sh[k];
        const float c1 = sh[k + Q4_ROPE_DIM / 2];

        float cs, sn;
        rope_pair_cs(k, (float) pos, rope_theta_scale(Q4_ROPE_DIM, Q4_ROPE_FREQ_BASE), cs, sn);

        const float r0 = c0 * cs - c1 * sn;
        const float r1 = c0 * sn + c1 * cs;

        if (isq) {
            Q_out[hd * 256 + k]                   = r0;
            Q_out[hd * 256 + k + Q4_ROPE_DIM / 2] = r1;
        } else {
            kdst[k]                   = __float2half(r0);
            kdst[k + Q4_ROPE_DIM / 2] = __float2half(r1);
        }
    } else if (tid >= Q4_ROPE_DIM) {
        if (isq) {
            Q_out[hd * 256 + tid] = y;
        } else {
            kdst[tid] = __float2half(y);
        }
    }

    if (!isq) {
        v_cache[(size_t) pos * (Q4_N_HEAD_KV * 256) + hd * 256 + tid] =
            __float2half(Vcur[hd * 256 + tid]);
    }
}

// QSA indexer key store. Uses a 4-slot circular buffer idx_k_raw[4, 128] per layer!
// Every (pos + 1) % 4 == 0 the block [pos-3 .. pos] is pooled: mean -> RMSNorm -> rope(pos - 3) -> F16.
__global__ void k_qsa_indexer_update(
        const float* __restrict__ k_raw,
        const float* __restrict__ idx_k_norm,
        int pos,
              float*  __restrict__ idx_k_raw,
              __half* __restrict__ idx_k_pool,
        float eps) {
    __shared__ __align__(16) float sh[128];
    __shared__ float red[5];

    const int d = threadIdx.x;                       // 0..127

    idx_k_raw[(size_t) (pos & (Q4_IDX_KPOOL - 1)) * 128 + d] = k_raw[d];
    __syncthreads();

    if (((pos + 1) & (Q4_IDX_KPOOL - 1)) != 0) return;

    const float* r0 = idx_k_raw + 0 * 128;
    const float* r1 = idx_k_raw + 1 * 128;
    const float* r2 = idx_k_raw + 2 * 128;
    const float* r3 = idx_k_raw + 3 * 128;

    const float m = (((r0[d] + r1[d]) + r2[d]) + r3[d]) * (1.0f / (float) Q4_IDX_KPOOL);

    const float ss    = block_sum(m * m, red, (int) (blockDim.x >> 5));
    const float scale = rsqrtf(ss * (1.0f / (float) Q4_IDX_HEAD_DIM) + eps);
    const float y     = scale * m * idx_k_norm[d];

    sh[d] = y;
    __syncthreads();

    const int    pool      = pos / Q4_IDX_KPOOL;
    const float  pos_first = (float) (pos - (Q4_IDX_KPOOL - 1));
    __half*      dst       = idx_k_pool + (size_t) pool * 128;

    if (d < Q4_ROPE_DIM / 2) {
        const int k  = d;
        const float c0 = sh[k];
        const float c1 = sh[k + Q4_ROPE_DIM / 2];

        float cs, sn;
        rope_pair_cs(k, pos_first, rope_theta_scale(Q4_ROPE_DIM, Q4_ROPE_FREQ_BASE), cs, sn);

        dst[k]                   = __float2half(c0 * cs - c1 * sn);
        dst[k + Q4_ROPE_DIM / 2] = __float2half(c0 * sn + c1 * cs);
    } else if (d >= Q4_ROPE_DIM) {
        dst[d] = __float2half(y);
    }
}

// QSA indexer scoring: one warp per pooled block, 8 lanes per pool.
//   score[p] = (1/sqrt(128)) * sum_h max(0, dot(Q_idx[h], idx_k_pool[p]))
__global__ void k_qsa_indexer_score(
        const float*  __restrict__ q_idx_raw,
        const float*  __restrict__ idx_q_norm,
        const __half* __restrict__ idx_k_pool,
        int pos,
        int n_pool,
        float eps) {
    float* __restrict__ scores = g_sel_scores;
    __shared__ __align__(16) float q_sh[Q4_IDX_N_HEAD][Q4_IDX_HEAD_DIM];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // ---- Q_idx = rope(RMSNorm(q_idx_raw, idx_q_norm), pos), 4 heads ----
    if (warp < Q4_IDX_N_HEAD) {
        const int h = warp;

        float4 x = *reinterpret_cast<const float4*>(q_idx_raw + h * Q4_IDX_HEAD_DIM + lane * 4);
        float4 w = *reinterpret_cast<const float4*>(idx_q_norm + lane * 4);

        const float ss    = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
        const float scale = rsqrtf(ss * (1.0f / (float) Q4_IDX_HEAD_DIM) + eps);

        x.x = scale * x.x * w.x;
        x.y = scale * x.y * w.y;
        x.z = scale * x.z * w.z;
        x.w = scale * x.w * w.w;

        *reinterpret_cast<float4*>(&q_sh[h][lane * 4]) = x;
        __syncwarp();

        {
            const int   k = lane;
            const float c0 = q_sh[h][k];
            const float c1 = q_sh[h][k + Q4_ROPE_DIM / 2];

            float cs, sn;
            rope_pair_cs(k, (float) pos, rope_theta_scale(Q4_ROPE_DIM, Q4_ROPE_FREQ_BASE), cs, sn);

            q_sh[h][k]                   = c0 * cs - c1 * sn;
            q_sh[h][k + Q4_ROPE_DIM / 2] = c0 * sn + c1 * cs;
        }
        __syncwarp();
    }
    __syncthreads();

    // ---- score every pooled block ----
    const int      slot  = lane >> 3;              // 4 pools per warp
    const int      li    = lane & 7;               // 16 channels per lane
    const unsigned gmask = 0xffu << (slot * 8);    // 8-lane reduction group

    for (int base = blockIdx.x * 32 + warp * 4; base < n_pool; base += gridDim.x * 32) {
        const int p = base + slot;

        float acc = 0.0f;
        if (p < n_pool) {
            const __half* kp = idx_k_pool + (size_t) p * Q4_IDX_HEAD_DIM + li * 16;

            float ka[8];
            float kb[8];
            unpack_half8(*reinterpret_cast<const float4*>(kp),     ka);
            unpack_half8(*reinterpret_cast<const float4*>(kp + 8), kb);

#pragma unroll
            for (int h = 0; h < Q4_IDX_N_HEAD; ++h) {
                const float* q = &q_sh[h][li * 16];
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += ka[i] * q[i] + kb[i] * q[i + 8];

#pragma unroll
                for (int o = 4; o > 0; o >>= 1) d += __shfl_xor_sync(gmask, d, o, 8);

                acc += fmaxf(d, 0.0f);
            }

            if (li == 0) scores[p] = acc * 0.08838834764831845f;
        }
    }
}

// Top-k selection over the pool scores: bitonic sort (value desc, smaller pool
// index first on ties) in dynamic shared memory, then emit the top n_top.
__global__ void k_qsa_indexer_topk(
        int n_pool,
        int n_top,
        int npow2,
        int32_t* __restrict__ sel_pools) {
    const float* __restrict__ scores = g_sel_scores;
    extern __shared__ __align__(16) unsigned char smem[];
    float*   v  = reinterpret_cast<float*>(smem);
    int32_t* ix = reinterpret_cast<int32_t*>(v + npow2);

    for (int i = threadIdx.x; i < npow2; i += blockDim.x) {
        v[i]  = (i < n_pool) ? scores[i] : neg_inf_f();
        ix[i] = i;
    }
    __syncthreads();

    for (int k = 2; k <= npow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < npow2; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj <= i) continue;

                const bool desc = ((i & k) == 0);
                const bool swap = desc ? (v[i] < v[ixj] || (v[i] == v[ixj] && ix[i] > ix[ixj]))
                                       : (v[i] > v[ixj] || (v[i] == v[ixj] && ix[i] < ix[ixj]));
                if (swap) {
                    const float   tv = v[i];  v[i]  = v[ixj];  v[ixj]  = tv;
                    const int32_t ti = ix[i]; ix[i] = ix[ixj]; ix[ixj] = ti;
                }
            }
            __syncthreads();
        }
    }

    for (int i = threadIdx.x; i < n_top; i += blockDim.x) sel_pools[i] = ix[i];
}

// FlashDecoding GQA: 16 q heads : 2 kv heads (h_kv = h / 8), head_dim 256,
// kq_scale = 1/sqrt(256) = 0.0625, online softmax, fused `* sigmoid(gate)` and
// direct Q8_1 quantization of the [4096] result.
template <bool SPARSE>
__global__ void k_qsa_flash_decode(
        const float*   __restrict__ Q,
        const float*   __restrict__ gate,
        const __half*  __restrict__ k_cache,
        const __half*  __restrict__ v_cache,
        int seq_len,
        const int32_t* __restrict__ sel_pools,
        int n_top_pool,
        int tail_start,
        float*         __restrict__ attn_out,
        block_q8_1*    __restrict__ out_q8) {
    __shared__ __align__(16) float q_sh[256];
    __shared__ __align__(16) float s_acc[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_wgt[8];
    __shared__ float s_den;

    const int h    = blockIdx.x;
    const int hkv  = h >> 3;                       // 8 q heads per kv head
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid  = threadIdx.x;

    q_sh[tid] = Q[h * 256 + tid];
    __syncthreads();

    const int    d0   = lane * 8;                  // 8 channels per lane
    const float4 q01  = *reinterpret_cast<const float4*>(&q_sh[d0]);
    const float4 q23  = *reinterpret_cast<const float4*>(&q_sh[d0 + 4]);
    const float  qv[8] = { q01.x, q01.y, q01.z, q01.w, q23.x, q23.y, q23.z, q23.w };

    const __half* kbase = k_cache + hkv * 256;
    const __half* vbase = v_cache + hkv * 256;

    float m = neg_inf_f();
    float l = 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    int n_pos;
    if (SPARSE) {
        n_pos = n_top_pool * Q4_IDX_KPOOL;
        if (seq_len > tail_start) n_pos += seq_len - tail_start;
    } else {
        n_pos = seq_len;
    }

    for (int jv = warp; jv < n_pos; jv += 8) {
        int pos;
        if (SPARSE) {
            const int nblk = n_top_pool * Q4_IDX_KPOOL;
            if (jv < nblk) {
                // selected block: 4 consecutive tokens, always inside the pooled region
                const int pl = sel_pools[jv >> 2];
                const int pp = pl * Q4_IDX_KPOOL + (jv & (Q4_IDX_KPOOL - 1));
                pos = (pl >= 0 && pp < tail_start) ? pp : -1;
            } else {
                pos = tail_start + (jv - nblk);
            }
        } else {
            pos = jv;
        }
        if (pos < 0 || pos >= seq_len) continue;

        const float4 kraw = *reinterpret_cast<const float4*>(kbase + (size_t) pos * 512 + d0);
        const float4 vraw = *reinterpret_cast<const float4*>(vbase + (size_t) pos * 512 + d0);

        float kf[8];
        float vf[8];
        unpack_half8(kraw, kf);
        unpack_half8(vraw, vf);

        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * kf[i];
        s = warp_sum(s) * 0.0625f;

        const float m_new = fmaxf(m, s);
        const float corr  = expf(m - m_new);
        const float e     = expf(s - m_new);

        l = l * corr + e;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * corr + e * vf[i];
        m = m_new;
    }

    // ---- merge the 8 warp partials ----
    s_m[warp] = m;
    s_l[warp] = l;
#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
    __syncthreads();

    if (tid == 0) {
        float M = s_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) M = fmaxf(M, s_m[w]);

        float den = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float ww = expf(s_m[w] - M);
            s_wgt[w] = ww;
            den += s_l[w] * ww;
        }
        s_den = den;
    }
    __syncthreads();

    float o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) o += s_acc[w][tid] * s_wgt[w];
    o = o / s_den;

    const float res = o * sigmoid_f(gate[h * 256 + tid]);
    attn_out[h * 256 + tid] = res;
    q8_1_store_warp(res, out_q8 + h * 8 + (tid >> 5), lane);
}

// ============================================================================
// PLE (Per-Layer N-Gram Embedding), layer 1
// ============================================================================

// steps 1 + 2: per-stream gate
//   key   = grouped_norm(ple_key_proj, ple_norm_key)
//   query = grouped_norm(res_hc,      ple_norm_query)
//   s_c   = dot(key[c], query[c]) / sqrt(2048)
//   gate_c = sigmoid(sgn(s_c) * sqrt(max(|s_c|, 1e-6)))
// also reduces sum(ple_val_proj^2) (stream independent) into g_ple[4].
__global__ void k_ple_gate(
        const float* __restrict__ ple_key_proj,
        const float* __restrict__ ple_val_proj,
        const float* __restrict__ ple_norm_key,
        const float* __restrict__ ple_norm_query,
        const float* __restrict__ res_hc,
        float eps) {
    __shared__ float red[9];

    const int c    = blockIdx.x;                   // stream
    const int t    = threadIdx.x;
    const int base = c * Q4_N_EMBD;

    float s2k = 0.0f;
    float s2q = 0.0f;
    float dot = 0.0f;
    float s2v = 0.0f;

#pragma unroll
    for (int j = 0; j < Q4_N_EMBD / 256; ++j) {
        const int i = t + j * 256;

        const float kr = ple_key_proj[base + i];
        const float qr = res_hc[base + i];
        const float wk = ple_norm_key[base + i];
        const float wq = ple_norm_query[base + i];

        s2k += kr * kr;
        s2q += qr * qr;
        dot += (kr * wk) * (qr * wq);

        const float vv = ple_val_proj[i];
        s2v += vv * vv;
    }

    s2k = block_sum(s2k, red, 8);
    s2q = block_sum(s2q, red, 8);
    dot = block_sum(dot, red, 8);
    s2v = block_sum(s2v, red, 8);

    if (t == 0) {
        const float sk = rsqrtf(s2k * (1.0f / (float) Q4_N_EMBD) + eps);
        const float sq = rsqrtf(s2q * (1.0f / (float) Q4_N_EMBD) + eps);

        const float s   = sk * sq * dot * (1.0f / sqrtf((float) Q4_N_EMBD));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));

        g_ple[c] = sigmoid_f(sgn_f(s) * mag);
        if (c == 0) g_ple[4] = s2v;
    }
}

// steps 3 + 4 + 5:
//   normalized = grouped_norm(gated, ple_norm_conv),  gated = ple_val_proj * gate_c
//   out_conv   = silu(w0*hist[0] + w1*hist[3] + w2*hist[6] + w3*normalized)
//   res_hc    += gated + out_conv
template <bool CONV_IS_BF16>
__global__ void k_ple_apply(
              float*        __restrict__ res_hc,
        const float*        __restrict__ ple_val_proj,
        const float*        __restrict__ ple_norm_conv,
        const uint16_t*     __restrict__ ple_conv1d,
              float*        __restrict__ ple_conv_state,
        float eps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int c   = idx / Q4_N_EMBD;
    const int i   = idx - c * Q4_N_EMBD;

    const float gate = g_ple[c];
    const float gated = ple_val_proj[i] * gate;

    // mean(gated^2) = gate^2 * sum(val^2) / n_embd
    const float ns = rsqrtf(g_ple[4] * gate * gate * (1.0f / (float) Q4_N_EMBD) + eps);
    const float normalized = (ns * gated) * ple_norm_conv[idx];

    const uint16_t* w = ple_conv1d + idx * Q4_PLE_CONV_K;
    float* h = ple_conv_state + idx * Q4_PLE_HIST;

    auto cvt = [](uint16_t bits) -> float {
        if constexpr (CONV_IS_BF16) {
            return __uint_as_float((uint32_t) bits << 16);
        } else {
            return __half2float(__ushort_as_half(bits));
        }
    };

    const float raw = cvt(w[0]) * h[0]
                    + cvt(w[1]) * h[3]
                    + cvt(w[2]) * h[6]
                    + cvt(w[3]) * normalized;

#pragma unroll
    for (int k = 0; k < Q4_PLE_HIST - 1; ++k) h[k] = h[k + 1];
    h[Q4_PLE_HIST - 1] = normalized;

    const float oc = silu_f(raw);
    res_hc[idx] = res_hc[idx] + (gated + oc);
}

// ============================================================================
// MoE router + argmax
// ============================================================================

template <typename T, int V>
__device__ __forceinline__ void unpack16(const float4 raw, float (&out)[V]) {
    if constexpr (sizeof(T) == 2) {
        unpack_half8(raw, out);
    } else {
        out[0] = raw.x;
        out[1] = raw.y;
        out[2] = raw.z;
        out[3] = raw.w;
    }
}

// logits[e] = dot(W_router[e], cur), one warp per expert
template <typename T, int V>
__global__ void k_router_logits(
        const T*     __restrict__ W,
        const float* __restrict__ cur,
        int n_expert) {
    float* __restrict__ logits = g_router_logits;
    __shared__ __align__(16) float cs[Q4_N_EMBD];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = threadIdx.x; i < Q4_N_EMBD; i += blockDim.x) cs[i] = cur[i];
    __syncthreads();

    const int e = blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (e >= n_expert) return;

    const T* row = W + (size_t) e * Q4_N_EMBD;

    constexpr int PER = Q4_N_EMBD / (32 * V);
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < PER; ++t) {
        const int base = (t * 32 + lane) * V;

        const float4 raw = *reinterpret_cast<const float4*>(row + base);

        float v[V];
        float cf[V];
        unpack16<T, V>(raw, v);

#pragma unroll
        for (int u = 0; u < V; u += 4) {
            const float4 c4 = *reinterpret_cast<const float4*>(&cs[base + u]);
            cf[u + 0] = c4.x;
            cf[u + 1] = c4.y;
            cf[u + 2] = c4.z;
            cf[u + 3] = c4.w;
        }
#pragma unroll
        for (int i = 0; i < V; ++i) acc += v[i] * cf[i];
    }

    acc = warp_sum(acc);
    if (lane == 0) logits[e] = acc;
}

// softmax over all 256 experts -> top-8 (smaller index wins ties) -> renormalize
// the 8 weights to sum 1.0f -> pinned mailbox, fenced, seq last.
__global__ void k_router_topk8(
        PinnedRouterMailbox* __restrict__ mailbox,
        uint32_t seq_id) {
    const float* __restrict__ logits = g_router_logits;
    __shared__ float   p[Q4_N_EXPERT];
    __shared__ float   red[9];
    __shared__ int     red_i[8];
    __shared__ float   sel_w[8];
    __shared__ int32_t sel_i[8];

    const int t = threadIdx.x;                     // 0..255 == n_expert
    const int lane = t & 31;
    const int warp = t >> 5;

    const float l = logits[t];

    // max over all logits
    float mx = warp_max(l);
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (t == 0) {
        float v = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) v = fmaxf(v, red[i]);
        red[8] = v;
    }
    __syncthreads();
    const float m = red[8];
    __syncthreads();

    const float sum = block_sum(expf(l - m), red, 8);
    p[t] = expf(l - m) / sum;
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        float bv = p[t];
        int   bi = t;
        warp_max_idx(bv, bi);

        if (lane == 0) {
            red[warp]   = bv;
            red_i[warp] = bi;
        }
        __syncthreads();

        if (t == 0) {
            float v = red[0];
            int   ix = red_i[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (red[i] > v || (red[i] == v && red_i[i] < ix)) { v = red[i]; ix = red_i[i]; }
            }
            sel_i[k] = (int32_t) ix;
            sel_w[k] = v;
            p[ix]    = neg_inf_f();
        }
        __syncthreads();
    }

    if (t == 0) {
        float den = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) den += sel_w[k];

        int32_t ids[8];
        float   wts[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ids[k] = sel_i[k];
            wts[k] = sel_w[k] / den;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            mailbox->ids[k]     = ids[k];
            mailbox->weights[k] = wts[k];
        }
        __threadfence_system();
        uint32_t pub_seq = (seq_id == 0) ? (++g_router_seq_dev) : (g_router_seq_dev = seq_id);
        mailbox->seq = pub_seq;
    }
}

// Batched router softmax -> top-8 renorm (1 block of 256 threads per token in batch)
__global__ void k_router_topk8_batch(
        const float* __restrict__ logits_batch,
        int32_t*     __restrict__ out_ids,
        float*       __restrict__ out_weights) {
    __shared__ float   p[Q4_N_EXPERT];
    __shared__ float   red[9];
    __shared__ int     red_i[8];
    __shared__ float   sel_w[8];
    __shared__ int32_t sel_i[8];

    const int b    = blockIdx.x;
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const float l = logits_batch[(size_t)b * Q4_N_EXPERT + t];

    float mx = warp_max(l);
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (t == 0) {
        float v = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) v = fmaxf(v, red[i]);
        red[8] = v;
    }
    __syncthreads();
    const float m = red[8];
    __syncthreads();

    const float sum = block_sum(expf(l - m), red, 8);
    p[t] = expf(l - m) / sum;
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        float bv = p[t];
        int   bi = t;
        warp_max_idx(bv, bi);

        if (lane == 0) {
            red[warp]   = bv;
            red_i[warp] = bi;
        }
        __syncthreads();

        if (t == 0) {
            float v  = red[0];
            int   ix = red_i[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (red[i] > v || (red[i] == v && red_i[i] < ix)) { v = red[i]; ix = red_i[i]; }
            }
            sel_i[k] = (int32_t) ix;
            sel_w[k] = v;
            p[ix]    = neg_inf_f();
        }
        __syncthreads();
    }

    if (t == 0) {
        float den = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) den += sel_w[k];
        int32_t* dst_i = out_ids     + (size_t)b * 8;
        float*   dst_w = out_weights + (size_t)b * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst_i[k] = sel_i[k];
            dst_w[k] = sel_w[k] / den;
        }
    }
}

// stage 1 of the fast argmax: per-block (value, index) with the smaller index
// winning ties.
__global__ void k_argmax_stage1(const float* __restrict__ logits, int n_vocab) {
    __shared__ float rv[8];
    __shared__ int   ri[8];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    float bv = neg_inf_f();
    int   bi = 0x7fffffff;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vocab; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }

    warp_max_idx(bv, bi);

    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float v  = rv[0];
        int   ix = ri[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (rv[w] > v || (rv[w] == v && ri[w] < ix)) { v = rv[w]; ix = ri[w]; }
        }
        g_argmax_val[blockIdx.x] = v;
        g_argmax_idx[blockIdx.x] = ix;
    }
}

// stage 2: reduce the block partials and publish the winning token id.
__global__ void k_argmax_stage2(int n_blocks, int32_t* __restrict__ out) {
    __shared__ float rv[8];
    __shared__ int   ri[8];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    float bv = neg_inf_f();
    int   bi = 0x7fffffff;

    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        const float v  = g_argmax_val[i];
        const int   ix = g_argmax_idx[i];
        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
    }

    warp_max_idx(bv, bi);

    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float v  = rv[0];
        int   ix = ri[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (rv[w] > v || (rv[w] == v && ri[w] < ix)) { v = rv[w]; ix = ri[w]; }
        }
        *out = (int32_t) ix;
        __threadfence_system();
    }
}

constexpr int kArgmaxBlocks = 320;

} // namespace

// ============================================================================
// Host launchers
// ============================================================================

void launch_hc_init(
        const float* inp_2048,
        float*       res_hc_8192,
        cudaStream_t stream) {
    k_hc_init<<<Q4_HC_DIM / 256, 256, 0, stream>>>(inp_2048, res_hc_8192);
}

void launch_hc_grouped_rmsnorm_q8(
        const float* res_hc,
        const float* w_norm,
        float*       xn,
        block_q8_1*  xn_q8,
        float        eps,
        cudaStream_t stream, int batch) {
    k_hc_grouped_rmsnorm_q8_v2<false><<<dim3(Q4_HC_MULT, batch), 256, 0, stream>>>(
        const_cast<float*>(res_hc), nullptr, nullptr, w_norm, xn, xn_q8, eps);
}

void launch_hc_combine_rmsnorm_q8(
        float*       res_hc,
        const float* block_out,
        const float* inject,
        const float* w_norm,
        float*       xn,
        block_q8_1*  xn_q8,
        float        eps,
        cudaStream_t stream, int batch) {
    k_hc_grouped_rmsnorm_q8_v2<true><<<dim3(Q4_HC_MULT, batch), 256, 0, stream>>>(
        res_hc, block_out, inject, w_norm, xn, xn_q8, eps);
}

void launch_silu_and_q8(
        const float* in_f32,
        float*       out_f32,
        block_q8_1*  out_q8,
        int          n,
        cudaStream_t stream, int batch) {
    const int nblk = (n + 31) / 32;
    k_silu_q8<<<dim3(nblk, batch), 32, 0, stream>>>(in_f32, out_f32, out_q8, n);
}

void launch_hc_pre_gated_mean_q8(
        const float* xn,
        const float* gate,
        float*       mixed,
        block_q8_1*  mixed_q8,
        cudaStream_t stream, int batch) {
    k_hc_pre_gated_mean_q8<<<dim3(Q4_N_EMBD / 32, batch), 32, 0, stream>>>(xn, gate, mixed, mixed_q8);
}

void launch_hc_combine(
        float*       res_hc,
        const float* block_out,
        const float* inject,
        cudaStream_t stream, int batch) {
    k_hc_combine<<<dim3(Q4_HC_DIM / 256, batch), 256, 0, stream>>>(res_hc, block_out, inject);
}

void launch_gdn_fused_decode(
        const float* qkvz,
        const float* ba,
        float*       conv_state,
        const float* conv_weight,
        const float* ssm_dt,
        const float* ssm_a,
        const float* ssm_norm,
        float*       ssm_state,
        float*       scratch_qkv,
        float*       final_out,
        block_q8_1*  final_out_q8,
        float        eps,
        cudaStream_t stream) {
    // 1. depthwise causal conv1d + SiLU over all 8192 conv channels
    k_gdn_conv<<<Q4_SSM_CONV_DIM / 256, 256, 0, stream>>>(qkvz, conv_state, conv_weight, scratch_qkv);

    // 2. L2 normalization of the 16 q heads + 16 k heads
    k_gdn_l2norm<<<2 * Q4_SSM_N_K_HEADS / 8, 256, 0, stream>>>(scratch_qkv, eps);

    // 3 + 4. delta-net update, gated RMSNorm, Q8_1
    k_gdn_delta_gated<<<Q4_SSM_N_V_HEADS, 256, 0, stream>>>(
            scratch_qkv, qkvz + Q4_SSM_CONV_DIM, ba, ssm_dt, ssm_a, ssm_norm,
            ssm_state, final_out, final_out_q8, eps);
}

void launch_qsa_prep_and_kv_store(
        const float* Qcur_full,
        const float* Kcur,
        const float* Vcur,
        const float* q_norm_w,
        const float* k_norm_w,
        int          pos,
        float*       Q_out,
        float*       gate_out,
        __half*      k_cache,
        __half*      v_cache,
        float        eps,
        cudaStream_t stream) {
    k_qsa_prep<<<Q4_N_HEAD + Q4_N_HEAD_KV, 256, 0, stream>>>(
            Qcur_full, Kcur, Vcur, q_norm_w, k_norm_w, pos,
            Q_out, gate_out, k_cache, v_cache, eps);
}

void launch_qsa_indexer_update(
        const float* k_raw,
        const float* idx_k_norm,
        int          pos,
        float*       idx_k_raw,
        __half*      idx_k_pool,
        float        eps,
        cudaStream_t stream) {
    k_qsa_indexer_update<<<1, Q4_IDX_HEAD_DIM, 0, stream>>>(k_raw, idx_k_norm, pos, idx_k_raw, idx_k_pool, eps);
}

void launch_qsa_indexer_select(
        const float*  q_idx_raw,
        const float*  idx_q_norm,
        const __half* idx_k_pool,
        int           pos,
        int           n_pool,
        int           n_top_pool,
        int32_t*      sel_pools,
        float         eps,
        cudaStream_t  stream) {
    if (n_pool <= 0 || n_top_pool <= 0) return;

    // the scratch array bounds the scoring; every real context sits far below it
    const int np = (n_pool < kSelScratch) ? n_pool : kSelScratch;

    k_qsa_indexer_score<<<64, 256, 0, stream>>>(
            q_idx_raw, idx_q_norm, idx_k_pool, pos, np, eps);

    int npow2 = 1;
    while (npow2 < np) npow2 <<= 1;

    const int    n_top = (n_top_pool < np) ? n_top_pool : np;
    const size_t shmem = (size_t) npow2 * (sizeof(float) + sizeof(int32_t));

    static bool shmem_ready = false;
    if (!shmem_ready) {
        int max_optin = 48 * 1024;
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        int req = (max_optin < 96 * 1024) ? max_optin : (96 * 1024);
        if (req > 48 * 1024) {
            cudaFuncSetAttribute(reinterpret_cast<const void*>(k_qsa_indexer_topk),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, req);
        }
        shmem_ready = true;
    }

    k_qsa_indexer_topk<<<1, 256, shmem, stream>>>(np, n_top, npow2, sel_pools);
}

void launch_qsa_flash_decode_gated_q8(
        const float*   Q,
        const float*   gate,
        const __half*  k_cache,
        const __half*  v_cache,
        int            seq_len,
        const int32_t* sel_pools,
        int            n_top_pool,
        int            tail_start,
        float*         attn_out,
        block_q8_1*    attn_out_q8,
        cudaStream_t   stream) {
    if (sel_pools != nullptr && n_top_pool > 0) {
        k_qsa_flash_decode<true><<<Q4_N_HEAD, 256, 0, stream>>>(
                Q, gate, k_cache, v_cache, seq_len, sel_pools, n_top_pool, tail_start,
                attn_out, attn_out_q8);
    } else {
        k_qsa_flash_decode<false><<<Q4_N_HEAD, 256, 0, stream>>>(
                Q, gate, k_cache, v_cache, seq_len, nullptr, 0, 0,
                attn_out, attn_out_q8);
    }
}

void launch_ple_layer1_fused(
        float*       res_hc,
        const float* ple_key_proj,
        const float* ple_val_proj,
        const float* ple_norm_key,
        const float* ple_norm_query,
        const float* ple_norm_conv,
        const void*  ple_conv1d,
        QuantType    ple_conv_qtype,
        float*       ple_conv_state,
        float        eps,
        cudaStream_t stream) {
    // steps 1 + 2: per-stream gates and sum(val^2)
    k_ple_gate<<<Q4_HC_MULT, 256, 0, stream>>>(
            ple_key_proj, ple_val_proj, ple_norm_key, ple_norm_query, res_hc, eps);

    // steps 3 + 4 + 5
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(ple_conv1d);
    if (ple_conv_qtype == QT_BF16) {
        k_ple_apply<true><<<Q4_HC_DIM / 256, 256, 0, stream>>>(
                res_hc, ple_val_proj, ple_norm_conv, w16, ple_conv_state, eps);
    } else {
        k_ple_apply<false><<<Q4_HC_DIM / 256, 256, 0, stream>>>(
                res_hc, ple_val_proj, ple_norm_conv, w16, ple_conv_state, eps);
    }
}

void launch_router_topk8_pinned(
        const void*          W_router,
        QuantType            router_qtype,
        const float*         cur,
        PinnedRouterMailbox* mailbox_dev,
        uint32_t             seq_id,
        cudaStream_t         stream) {
    constexpr int kWarpsPerBlock = 8;
    const int nblk = (Q4_N_EXPERT + kWarpsPerBlock - 1) / kWarpsPerBlock;

    if (router_qtype == QT_F16) {
        k_router_logits<__half, 8><<<nblk, kWarpsPerBlock * 32, 0, stream>>>(
                reinterpret_cast<const __half*>(W_router), cur, Q4_N_EXPERT);
    } else {
        k_router_logits<float, 4><<<nblk, kWarpsPerBlock * 32, 0, stream>>>(
                reinterpret_cast<const float*>(W_router), cur, Q4_N_EXPERT);
    }

    k_router_topk8<<<1, Q4_N_EXPERT, 0, stream>>>(mailbox_dev, seq_id);
}

void launch_argmax_f32(
        const float* logits,
        int          n_vocab,
        int32_t*     pinned_out_dev,
        cudaStream_t stream) {
    if (n_vocab <= 0) return;

    k_argmax_stage1<<<kArgmaxBlocks, 256, 0, stream>>>(logits, n_vocab);
    k_argmax_stage2<<<1, 256, 0, stream>>>(kArgmaxBlocks, pinned_out_dev);
}

void launch_router_topk8_from_logits_batch(
        const float* logits_batch,
        int          B,
        int32_t*     out_ids,
        float*       out_weights,
        cudaStream_t stream) {
    if (B <= 0) return;
    k_router_topk8_batch<<<B, Q4_N_EXPERT, 0, stream>>>(logits_batch, out_ids, out_weights);
}

} // namespace orin
