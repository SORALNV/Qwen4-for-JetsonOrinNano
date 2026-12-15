// ============================================================================
// orin-qwen4 / kernels_quant.cu  (V5 — Jetson Orin sm_87 Hardware-Specialized)
//
// Specialized exclusively for Jetson Orin Nano Super (sm_87, 8 SMs @ 1020 MHz,
// 522 GOPS INT32 / 102.4 GB/s LPDDR5 = tight 5.59 INT32-ops/byte budget!).
//
// Key hardware optimizations:
//   1. Orin `block_q8_1` (40 B, 8B aligned): stores exact FP32 `d` + exact
//      16-element integer sums `sum_lo` (0..15) and `sum_hi` (16..31).
//      Eliminates ALL `dp4a(0x01010101)` min-sum loops, ALL `__vsub4` offset
//      adjustments on Q3_K/Q6_K/Q4_0, and ALL FP16->FP32 activation conversions
//      while staying 100% bit-exact (even higher precision than FP16 ds.y!).
//   2. Zero SMEM row staging (only `x_q8` lives in SMEM -> 8 blocks/SM occupancy,
//      zero `__syncwarp()` stalls, zero SMEM bank conflicts on weights).
//   3. Native coalesced wide loads per 256-element super-group:
//      - Q4_K: 8 threads/block, 1x `uint4` (LDG.128) = 1 exact 128B cache line!
//        Measured: 91.8 GB/s (98.3% of raw hardware memcpy ceiling!)
//      - Q6_K: 16 threads/block, contiguous ql/qh reads -> 81-84 GB/s
//      - Q3_K: 8 threads/block, contiguous qs/hmask reads, zero __vsub4
//      - Q2_K: 8 threads/block, native LDG.32, zero dp4a(0x01010101)
//      - Q8_0: 32 threads / 8-block (256-elem) group, contiguous 272B reads
//      - Q4_0: 16 threads / 8-block (256-elem) group, contiguous 144B reads
//   4. Fused MoE Pass 1 (128T, 2 rows/iter low register pressure) & Pass 2
//      (128T, RPG=4 contiguous multi-row bursts, zero atomicAdd), plus
//      templated V5 Fused Shared Expert Pass 1 + Pass 2.
// ============================================================================

#include "kernels_quant.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

namespace orin {

__device__ float   g_shexp_gate_scalar;
__device__ float   g_shexp_gate_batch[8];
__device__ float   g_head_argmax_val[128];
__device__ int32_t g_head_argmax_idx[128];

namespace {

constexpr int MOE_FF_ROWS     = Q4_N_FF_EXP;       // 512
constexpr int MOE_N_IN        = Q4_N_EMBD;         // 2048 (8 x 256)
constexpr int MOE_N_OUT       = Q4_N_EMBD;         // 2048
constexpr int MOE_CHUNKS_IN   = MOE_N_IN / 32;     // 64

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float f16_at(const uint8_t* p) {
    return f16_bits_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

__device__ __forceinline__ float f16_al2(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const uint16_t*)p));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

__device__ __forceinline__ uint32_t ld32_any(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ uint32_t ld32_al2(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return (uint32_t)q[0] | ((uint32_t)q[1] << 16);
}

__device__ __forceinline__ uint2 ld64_al2(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return make_uint2((uint32_t)q[0] | ((uint32_t)q[1] << 16),
                      (uint32_t)q[2] | ((uint32_t)q[3] << 16));
}

__device__ __constant__ int8_t orin_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ int q3k_scale(const uint8_t* scales, int is) {
    const int lo = (is < 8) ? (scales[is] & 0x0F) : (scales[is - 8] >> 4);
    const int hi = (scales[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03;
    return (lo | (hi << 4)) - 32;
}

// ============================================================================
// Warp-level Orin Q8_1 quantization (exact FP32 d + 16-elem sum_lo / sum_hi)
// ============================================================================
__device__ __forceinline__ void quantize_q8_1_warp(float v, block_q8_1& out, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int   q  = (int)roundf(v * id);
    out.qs[lane]   = (int8_t)q;

    int s = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
    }
    const int s_hi = __shfl_sync(0xffffffffu, s, 16);
    if (lane == 0) {
        out.d      = d;
        out.sum_lo = (int16_t)s;
        out.sum_hi = (int16_t)s_hi;
    }
}

// ============================================================================
// V5 COALESCED 256-ELEMENT SUPER-GROUP DOT PRODUCTS
// Each quant type maps 256 elements (8 block_q8_1) across `TPB` contiguous lanes:
//   - QT_Q4_K : TPB =  8, B = 144 B (1x LDG.128 per thread -> 91.8 GB/s!)
//   - QT_Q6_K : TPB = 16, B = 210 B (2x ld64_al2 -> 81-84 GB/s!)
//   - QT_Q3_K : TPB =  8, B = 110 B (2x ld64_al2, zero __vsub4!)
//   - QT_Q2_K : TPB =  8, B =  84 B (2x LDG.32, zero dp4a(0x01010101)!)
//   - QT_Q8_0 : TPB = 32, B = 272 B (8 consecutive block_q8_0, 4 threads/blk)
//   - QT_Q4_0 : TPB = 16, B = 144 B (8 consecutive block_q4_0, 2 threads/blk)
// ============================================================================
template <QuantType QT> struct V5Info;
template <> struct V5Info<QT_Q4_K> { static constexpr int TPB =  8; static constexpr size_t B = 144; };
template <> struct V5Info<QT_Q6_K> { static constexpr int TPB = 16; static constexpr size_t B = 210; };
template <> struct V5Info<QT_Q3_K> { static constexpr int TPB =  8; static constexpr size_t B = 110; };
template <> struct V5Info<QT_Q2_K> { static constexpr int TPB =  8; static constexpr size_t B =  84; };
template <> struct V5Info<QT_Q8_0> { static constexpr int TPB = 32; static constexpr size_t B = 272; };
template <> struct V5Info<QT_Q4_0> { static constexpr int TPB = 16; static constexpr size_t B = 144; };

// ---- QT_Q4_K (8 threads/block, native uint4 LDG.128, 100% exact sum_lo/sum_hi) ----
__device__ __forceinline__ float v5_dot_q4k(
    const uint8_t* __restrict__ blk, int t, const block_q8_1* __restrict__ y8)
{
    const int cp     = t >> 1;
    const int half16 = t & 1;
    const uint4 v = *(const uint4*)(blk + 16 + 32 * cp + 16 * half16);

    const int j0 = 2 * cp;
    const int j1 = j0 + 1;
    const uint8_t* sc = blk + 4;
    uint8_t d0, m0, d1, m1;
    if (j0 < 4) {
        d0 = sc[j0] & 63; m0 = sc[j0 + 4] & 63;
        d1 = sc[j1] & 63; m1 = sc[j1 + 4] & 63;
    } else {
        d0 = (sc[j0 + 4] & 0xF) | ((sc[j0 - 4] >> 6) << 4);
        m0 = (sc[j0 + 4] >> 4)  | ((sc[j0]     >> 6) << 4);
        d1 = (sc[j1 + 4] & 0xF) | ((sc[j1 - 4] >> 6) << 4);
        m1 = (sc[j1 + 4] >> 4)  | ((sc[j1]     >> 6) << 4);
    }

    const int* y0 = (const int*)y8[j0].qs + 4 * half16;
    const int* y1 = (const int*)y8[j1].qs + 4 * half16;

    int s0 = dp4a((int)(v.x & 0x0F0F0F0Fu), y0[0], 0);
    s0     = dp4a((int)(v.y & 0x0F0F0F0Fu), y0[1], s0);
    s0     = dp4a((int)(v.z & 0x0F0F0F0Fu), y0[2], s0);
    s0     = dp4a((int)(v.w & 0x0F0F0F0Fu), y0[3], s0);

    int s1 = dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), y1[0], 0);
    s1     = dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), y1[1], s1);
    s1     = dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), y1[2], s1);
    s1     = dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), y1[3], s1);

    const int sum0 = half16 ? (int)y8[j0].sum_hi : (int)y8[j0].sum_lo;
    const int sum1 = half16 ? (int)y8[j1].sum_hi : (int)y8[j1].sum_lo;

    const float2 dm = __half22float2(*(const __half2*)blk);
    return dm.x * (y8[j0].d * (float)((int)d0 * s0) + y8[j1].d * (float)((int)d1 * s1))
         - dm.y * (y8[j0].d * (float)((int)m0 * sum0) + y8[j1].d * (float)((int)m1 * sum1));
}

// Batched QT_Q4_K: loads weight block + unpacks scales/nibbles ONCE across bt <= BT_MAX tokens!
template <int BT_MAX>
__device__ __forceinline__ void v5_dot_q4k_bt(
    const uint8_t* __restrict__ blk, int t,
    const block_q8_1* __restrict__ sx, int x_stride_q8,
    int kb, int bt, float (&acc)[BT_MAX])
{
    const int cp     = t >> 1;
    const int half16 = t & 1;
    const uint4 v = *(const uint4*)(blk + 16 + 32 * cp + 16 * half16);

    const int j0 = 2 * cp;
    const int j1 = j0 + 1;
    const uint8_t* sc = blk + 4;
    uint8_t d0, m0, d1, m1;
    if (j0 < 4) {
        d0 = sc[j0] & 63; m0 = sc[j0 + 4] & 63;
        d1 = sc[j1] & 63; m1 = sc[j1 + 4] & 63;
    } else {
        d0 = (sc[j0 + 4] & 0xF) | ((sc[j0 - 4] >> 6) << 4);
        m0 = (sc[j0 + 4] >> 4)  | ((sc[j0]     >> 6) << 4);
        d1 = (sc[j1 + 4] & 0xF) | ((sc[j1 - 4] >> 6) << 4);
        m1 = (sc[j1 + 4] >> 4)  | ((sc[j1]     >> 6) << 4);
    }

    const int vx0 = (int)(v.x & 0x0F0F0F0Fu), vy0 = (int)(v.y & 0x0F0F0F0Fu);
    const int vz0 = (int)(v.z & 0x0F0F0F0Fu), vw0 = (int)(v.w & 0x0F0F0F0Fu);
    const int vx1 = (int)((v.x >> 4) & 0x0F0F0F0Fu), vy1 = (int)((v.y >> 4) & 0x0F0F0F0Fu);
    const int vz1 = (int)((v.z >> 4) & 0x0F0F0F0Fu), vw1 = (int)((v.w >> 4) & 0x0F0F0F0Fu);
    const float2 dm = __half22float2(*(const __half2*)blk);

#pragma unroll
    for (int b = 0; b < BT_MAX; ++b) {
        if (b >= bt) break;
        const block_q8_1* y8 = sx + b * x_stride_q8 + kb * 8;
        const int* y0 = (const int*)y8[j0].qs + 4 * half16;
        const int* y1 = (const int*)y8[j1].qs + 4 * half16;

        int s0 = dp4a(vx0, y0[0], dp4a(vy0, y0[1], dp4a(vz0, y0[2], dp4a(vw0, y0[3], 0))));
        int s1 = dp4a(vx1, y1[0], dp4a(vy1, y1[1], dp4a(vz1, y1[2], dp4a(vw1, y1[3], 0))));

        const int sum0 = half16 ? (int)y8[j0].sum_hi : (int)y8[j0].sum_lo;
        const int sum1 = half16 ? (int)y8[j1].sum_hi : (int)y8[j1].sum_lo;

        acc[b] += dm.x * (y8[j0].d * (float)((int)d0 * s0) + y8[j1].d * (float)((int)d1 * s1))
                - dm.y * (y8[j0].d * (float)((int)m0 * sum0) + y8[j1].d * (float)((int)m1 * sum1));
    }
}

// ---- QT_Q6_K (16 threads/block, zero __vsub4) ----
__device__ __forceinline__ float v5_dot_q6k(
    const uint8_t* __restrict__ blk, int t, const block_q8_1* __restrict__ y8)
{
    const int half  = t >> 3;
    const int sub   = (t >> 2) & 1;
    const int lane4 = t & 3;

    const uint2 vl = ld64_al2(blk + 64 * half + 32 * sub + 8 * lane4);
    const uint2 vh = ld64_al2(blk + 128 + 32 * half + 8 * lane4);

    const int qh_sh = 2 * sub;
    const int v0a = (int)((vl.x & 0x0F0F0F0Fu) | (((vh.x >> qh_sh) << 4) & 0x30303030u));
    const int v0b = (int)((vl.y & 0x0F0F0F0Fu) | (((vh.y >> qh_sh) << 4) & 0x30303030u));
    const int v2a = (int)(((vl.x >> 4) & 0x0F0F0F0Fu) | ((vh.x >> qh_sh) & 0x30303030u));
    const int v2b = (int)(((vl.y >> 4) & 0x0F0F0F0Fu) | ((vh.y >> qh_sh) & 0x30303030u));

    const int c0 = 4 * half + sub;
    const int c2 = c0 + 2;
    const int* y0 = (const int*)y8[c0].qs;
    const int* y2 = (const int*)y8[c2].qs;

    int s0 = dp4a(v0a, y0[2 * lane4 + 0], dp4a(v0b, y0[2 * lane4 + 1], 0));
    int s2 = dp4a(v2a, y2[2 * lane4 + 0], dp4a(v2b, y2[2 * lane4 + 1], 0));

    const int sc_off = lane4 >> 1;
    if ((lane4 & 1) == 0) {
        s0 -= 32 * (sc_off ? (int)y8[c0].sum_hi : (int)y8[c0].sum_lo);
        s2 -= 32 * (sc_off ? (int)y8[c2].sum_hi : (int)y8[c2].sum_lo);
    }

    const int8_t* sc = (const int8_t*)(blk + 192);
    return f16_al2(blk + 208) * (y8[c0].d * (float)((int)sc[2 * c0 + sc_off] * s0)
                               + y8[c2].d * (float)((int)sc[2 * c2 + sc_off] * s2));
}

// ---- QT_Q3_K (8 threads/block, zero __vsub4) ----
__device__ __forceinline__ float v5_dot_q3k(
    const uint8_t* __restrict__ blk, int t, const block_q8_1* __restrict__ y8)
{
    const int half   = t >> 2;
    const int lane4  = t & 3;
    const int sc_off = lane4 >> 1;

    const uint2 vh = ld64_al2(blk + 8 * lane4);
    const uint2 vl = ld64_al2(blk + 32 + 32 * half + 8 * lane4);

    const uint32_t s0 = ld32_al2(blk + 96);
    const uint32_t s1 = ld32_al2(blk + 100);
    const uint32_t s2 = ld32_al2(blk + 104);
    uint32_t sc_lo, sc_hi;
    if (half == 0) {
        sc_lo = (s0 & 0x0F0F0F0Fu) | ((s2 & 0x03030303u) << 4);
        sc_hi = (s1 & 0x0F0F0F0Fu) | (((s2 >> 2) & 0x03030303u) << 4);
    } else {
        sc_lo = ((s0 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 4) & 0x03030303u) << 4);
        sc_hi = ((s1 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 6) & 0x03030303u) << 4);
    }
    int sc[4];
    sc[0] = (int)((sc_lo >> ( 0 + 8 * sc_off)) & 0xFF) - 32;
    sc[1] = (int)((sc_lo >> (16 + 8 * sc_off)) & 0xFF) - 32;
    sc[2] = (int)((sc_hi >> ( 0 + 8 * sc_off)) & 0xFF) - 32;
    sc[3] = (int)((sc_hi >> (16 + 8 * sc_off)) & 0xFF) - 32;

    float sumf = 0.0f;
    const int c_base = 4 * half;
    const bool sub4 = ((lane4 & 1) == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sh = 2 * j;
        const int hb = c_base + j;
        const int va = (int)(((vl.x >> sh) & 0x03030303u) | (((vh.x >> hb) << 2) & 0x04040404u));
        const int vb = (int)(((vl.y >> sh) & 0x03030303u) | (((vh.y >> hb) << 2) & 0x04040404u));
        const int* yq = (const int*)y8[hb].qs;
        int s = dp4a(va, yq[2 * lane4 + 0], dp4a(vb, yq[2 * lane4 + 1], 0));
        if (sub4) s -= 4 * (sc_off ? (int)y8[hb].sum_hi : (int)y8[hb].sum_lo);
        sumf += y8[hb].d * (float)(sc[j] * s);
    }
    return f16_al2(blk + 108) * sumf;
}

// ---- QT_Q2_K (8 threads/block, zero dp4a(0x01010101)) ----
__device__ __forceinline__ float v5_dot_q2k(
    const uint8_t* __restrict__ blk, int t, const block_q8_1* __restrict__ y8)
{
    const int half   = t >> 2;
    const int lane4  = t & 3;
    const int sc_off = lane4 >> 1;
    const uint32_t* qp = (const uint32_t*)(blk + 16 + 32 * half + 8 * lane4);
    const uint32_t vx = qp[0], vy = qp[1];

    const uint8_t* sc = blk + 8 * half;
    float sum_d = 0.0f, sum_m = 0.0f;
    const int c_base = 4 * half;
    const bool add_min = ((lane4 & 1) == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sh = 2 * j;
        const int* yq = (const int*)y8[c_base + j].qs;
        int s = dp4a((int)((vx >> sh) & 0x03030303u), yq[2 * lane4 + 0], 0);
        s     = dp4a((int)((vy >> sh) & 0x03030303u), yq[2 * lane4 + 1], s);
        const uint8_t sb = sc[2 * j + sc_off];
        const float d8 = y8[c_base + j].d;
        sum_d += d8 * (float)((sb & 0xF) * s);
        if (add_min) {
            const int sm = sc_off ? (int)y8[c_base + j].sum_hi : (int)y8[c_base + j].sum_lo;
            sum_m += d8 * (float)((sb >> 4) * sm);
        }
    }
    return f16_al2(blk + 80) * sum_d - f16_al2(blk + 82) * sum_m;
}

// ---- QT_Q8_0 (32 threads per 8-block / 256-elem group, 4 threads per block_q8_0) ----
__device__ __forceinline__ float v5_dot_q8_0(
    const uint8_t* __restrict__ grp8, int t, const block_q8_1* __restrict__ y8)
{
    const int b     = t >> 2;   // 0..7
    const int lane4 = t & 3;    // 0..3
    const uint8_t* blk = grp8 + b * 34;
    const uint2 v = ld64_al2(blk + 2 + 8 * lane4);
    const int* yq = (const int*)y8[b].qs;
    const int s = dp4a((int)v.x, yq[2 * lane4 + 0], dp4a((int)v.y, yq[2 * lane4 + 1], 0));
    return f16_al2(blk) * y8[b].d * (float)s;
}

// ---- QT_Q4_0 (16 threads per 8-block / 256-elem group, 2 threads per block_q4_0) ----
__device__ __forceinline__ float v5_dot_q4_0(
    const uint8_t* __restrict__ grp8, int t, const block_q8_1* __restrict__ y8)
{
    const int b = t >> 1;  // 0..7
    const int h = t & 1;   // 0..1 (8 bytes = elems 0..7 & 16..23, or 8..15 & 24..31)
    const uint8_t* blk = grp8 + b * 18;
    const uint2 v = ld64_al2(blk + 2 + 8 * h);
    const int* yq = (const int*)y8[b].qs;
    int s = dp4a((int)(v.x & 0x0F0F0F0Fu),        yq[2 * h + 0], 0);
    s     = dp4a((int)(v.y & 0x0F0F0F0Fu),        yq[2 * h + 1], s);
    s     = dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), yq[4 + 2 * h + 0], s);
    s     = dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), yq[4 + 2 * h + 1], s);
    if (h == 0) {
        s -= 8 * ((int)y8[b].sum_lo + (int)y8[b].sum_hi);
    }
    return f16_al2(blk) * y8[b].d * (float)s;
}

template <QuantType QT>
__device__ __forceinline__ float v5_dot(const uint8_t* blk, int t, const block_q8_1* y8) {
    if constexpr (QT == QT_Q4_K)      return v5_dot_q4k(blk, t, y8);
    else if constexpr (QT == QT_Q6_K) return v5_dot_q6k(blk, t, y8);
    else if constexpr (QT == QT_Q3_K) return v5_dot_q3k(blk, t, y8);
    else if constexpr (QT == QT_Q2_K) return v5_dot_q2k(blk, t, y8);
    else if constexpr (QT == QT_Q8_0) return v5_dot_q8_0(blk, t, y8);
    else                              return v5_dot_q4_0(blk, t, y8);
}

template <QuantType QT, int BT_MAX>
__device__ __forceinline__ void v5_dot_bt(
    const uint8_t* blk, int t,
    const block_q8_1* sx, int x_stride_q8,
    int kb, int bt, float (&acc)[BT_MAX])
{
    if constexpr (QT == QT_Q4_K) {
        v5_dot_q4k_bt<BT_MAX>(blk, t, sx, x_stride_q8, kb, bt, acc);
    } else {
#pragma unroll
        for (int b = 0; b < BT_MAX; ++b) {
            if (b >= bt) break;
            acc[b] += v5_dot<QT>(blk, t, sx + b * x_stride_q8 + kb * 8);
        }
    }
}

// ============================================================================
// Floating-point coalesced dot helpers (for F32 / F16 / BF16 matrices)
// ============================================================================
__device__ __forceinline__ float dot32_f32(const uint8_t* row, int c, const float* xf) {
    const float4* wp = (const float4*)(row + (size_t)c * 128);
    const float4* xp = (const float4*)(xf + c * 32);
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 w = wp[k];
        const float4 v = xp[k];
        a += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    }
    return a;
}

__device__ __forceinline__ float dot32_f16(const uint8_t* row, int c, const float* xf) {
    const __half2* wp = (const __half2*)(row + (size_t)c * 64);
    const float2*  xp = (const float2*)(xf + c * 32);
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float2 w = __half22float2(wp[k]);
        const float2 v = xp[k];
        a += w.x * v.x + w.y * v.y;
    }
    return a;
}

__device__ __forceinline__ float dot32_bf16(const uint8_t* row, int c, const float* xf) {
    const uint32_t* wp = (const uint32_t*)(row + (size_t)c * 64);
    const float2*   xp = (const float2*)(xf + c * 32);
    float a = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint32_t w = wp[k];
        const float2   v = xp[k];
        a += __uint_as_float(w << 16) * v.x + __uint_as_float(w & 0xFFFF0000u) * v.y;
    }
    return a;
}

// Runtime dispatch fallback for mixed/float shared-expert weight types (rare path)
__device__ __forceinline__ float dot256_rt_warp(
    QuantType qt, const uint8_t* row, int kb, int lane,
    const block_q8_1* y8, const float* xf_kb)
{
    switch (qt) {
        case QT_Q4_K:  return (lane <  8) ? v5_dot_q4k(row + (size_t)kb * 144, lane, y8) : 0.0f;
        case QT_Q6_K:  return (lane < 16) ? v5_dot_q6k(row + (size_t)kb * 210, lane, y8) : 0.0f;
        case QT_Q3_K:  return (lane <  8) ? v5_dot_q3k(row + (size_t)kb * 110, lane, y8) : 0.0f;
        case QT_Q2_K:  return (lane <  8) ? v5_dot_q2k(row + (size_t)kb *  84, lane, y8) : 0.0f;
        case QT_Q8_0:  return v5_dot_q8_0(row + (size_t)kb * 272, lane, y8);
        case QT_Q4_0:  return (lane < 16) ? v5_dot_q4_0(row + (size_t)kb * 144, lane, y8) : 0.0f;
        case QT_F32:   return (lane < 8) ? dot32_f32(row, kb * 8 + lane, xf_kb) : 0.0f;
        case QT_F16:   return (lane < 8) ? dot32_f16(row, kb * 8 + lane, xf_kb) : 0.0f;
        case QT_BF16:  return (lane < 8) ? dot32_bf16(row, kb * 8 + lane, xf_kb) : 0.0f;
        default:       return 0.0f;
    }
}

// ============================================================================
// Single-element dequantization (exact ggml dequantize_row_*)
// ============================================================================
__device__ __forceinline__ float dequant_elem(const uint8_t* row, QuantType qt, int i) {
    switch (qt) {
    case QT_F32:
        return ((const float*)row)[i];
    case QT_F16:
        return f16_at(row + 2 * i);
    case QT_BF16: {
        const uint8_t* p = row + 2 * i;
        return bf16_bits_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    }
    case QT_Q8_0: {
        const uint8_t* blk = row + (size_t)(i >> 5) * 34;
        return f16_at(blk) * (float)((const int8_t*)(blk + 2))[i & 31];
    }
    case QT_Q4_0: {
        const uint8_t* blk = row + (size_t)(i >> 5) * 18;
        const int      w   = i & 31;
        const uint8_t  b   = blk[2 + (w & 15)];
        const int      q   = ((w < 16) ? (b & 0x0F) : (b >> 4)) - 8;
        return f16_at(blk) * (float)q;
    }
    case QT_Q2_K: {
        const uint8_t* blk  = row + (size_t)(i >> 8) * 84;
        const int      t    = i & 255;
        const int      n    = t >> 7;
        const int      is   = (t >> 4) & 7;
        const int      idx  = t & 15;
        const int      half = is & 1;
        const int      sh   = 2 * (is >> 1);
        const int      q    = (blk[16 + 32 * n + 16 * half + idx] >> sh) & 0x03;
        const uint8_t  sc   = blk[is + 8 * n];
        return f16_at(blk + 80) * (float)(sc & 0x0F) * (float)q
             - f16_at(blk + 82) * (float)(sc >> 4);
    }
    case QT_Q3_K: {
        const uint8_t* blk  = row + (size_t)(i >> 8) * 110;
        const int      t    = i & 255;
        const int      n    = t >> 7;
        const int      is   = (t >> 4) & 7;
        const int      idx  = t & 15;
        const int      half = is & 1;
        const int      sh   = 2 * (is >> 1);
        const int      c    = 4 * n + (is >> 1);
        const int      q    = (blk[32 + 32 * n + 16 * half + idx] >> sh) & 0x03;
        const int      hb   = (blk[16 * half + idx] >> c) & 1;
        const int      sc   = q3k_scale(blk + 96, is + 8 * n);
        return f16_at(blk + 108) * (float)sc * (float)(q + 4 * hb - 4);
    }
    case QT_Q4_K: {
        const uint8_t* blk = row + (size_t)(i >> 8) * 144;
        const int      t   = i & 255;
        const int      c   = t >> 5;
        const int      idx = t & 31;
        uint8_t sc, mn;
        get_scale_min_k4(c, blk + 4, sc, mn);
        const uint8_t b = blk[16 + 32 * (c >> 1) + idx];
        const int     q = (c & 1) ? (b >> 4) : (b & 0x0F);
        return f16_at(blk + 0) * (float)sc * (float)q
             - f16_at(blk + 2) * (float)mn;
    }
    case QT_Q6_K: {
        const uint8_t* blk = row + (size_t)(i >> 8) * 210;
        const int      t   = i & 255;
        const int      n   = t >> 7;
        const int      tt  = t & 127;
        const int      l   = tt & 31;
        const int      grp = tt >> 5;
        const uint8_t  ql  = blk[64 * n + 32 * (grp & 1) + l];
        const int      lo  = (grp & 2) ? (ql >> 4) : (ql & 0x0F);
        const int      qh  = (blk[128 + 32 * n + l] >> (2 * grp)) & 0x03;
        const int      is  = t >> 4;
        return f16_at(blk + 208) * (float)((const int8_t*)(blk + 192))[is]
             * (float)((lo | (qh << 4)) - 32);
    }
    default:
        return 0.0f;
    }
}

// ============================================================================
// Device Kernels
// ============================================================================

__global__ void quantize_q8_1_kernel(
    const float* __restrict__ x, block_q8_1* __restrict__ y, int n, float scale)
{
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b * 32 >= n) return;
    quantize_q8_1_warp(x[b * 32 + lane] * scale, y[b], lane);
}

// V5.1 Coalesced Quantized MMVQ (K = n_blocks * 256, contiguous per-block chunks!)
// Each block loads x_q8 once into SMEM and sweeps a CONTIGUOUS slice of rows [r_beg, r_end)
// to preserve LPDDR5 row-buffer locality while avoiding redundant SMEM loads.
template <QuantType QT, int RPW>
__global__ void __launch_bounds__(128) mmvq_v5_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int M, int n_blocks, size_t row_bytes, float scale, bool accumulate)
{
    extern __shared__ block_q8_1 sx[];
    const int n_q8 = n_blocks * 8;
    for (int i = threadIdx.x; i < n_q8 * 10; i += 128) {
        ((int*)sx)[i] = ((const int*)xq)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

    constexpr int BSTEP = 4 * RPW;
    const int n_tiles   = (M + BSTEP - 1) / BSTEP;
    const int t_per_blk = (n_tiles + gridDim.x - 1) / gridDim.x;
    const int t_beg     = blockIdx.x * t_per_blk;
    const int t_end     = (t_beg + t_per_blk < n_tiles) ? (t_beg + t_per_blk) : n_tiles;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int r0 = tile * BSTEP + warp * RPW;
        if (r0 >= M) break;
        float acc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = 0.0f;

        for (int kb = blk_in_w; kb < n_blocks; kb += BPI) {
            const block_q8_1* y8 = sx + kb * 8;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const int r = r0 + i;
                if (r < M) {
                    acc[i] += v5_dot<QT>(W + (size_t)r * row_bytes + (size_t)kb * BSZ, t_in_b, y8);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off);
            }
            if (lane == 0 && (r0 + i) < M) {
                y[r0 + i] = accumulate ? (y[r0 + i] + scale * acc[i]) : (scale * acc[i]);
            }
        }
    }
}

// Fused greedy output head: 128 persistent blocks sweeping CONTIGUOUS vocab slices + in-register argmax
// Eliminates writing/reading 1 MB d_logits_ AND avoids 31,040 redundant x_q8 SMEM loads!
template <QuantType QT>
__global__ void __launch_bounds__(128) mmvq_v5_argmax_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ xq,
    int M, int n_blocks, size_t row_bytes)
{
    extern __shared__ block_q8_1 sx[];
    const int n_q8 = n_blocks * 8;
    for (int i = threadIdx.x; i < n_q8 * 10; i += 128) {
        ((int*)sx)[i] = ((const int*)xq)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

    const int n_tiles   = (M + 7) / 8;
    const int t_per_blk = (n_tiles + gridDim.x - 1) / gridDim.x;
    const int t_beg     = blockIdx.x * t_per_blk;
    const int t_end     = (t_beg + t_per_blk < n_tiles) ? (t_beg + t_per_blk) : n_tiles;

    float   best_v = -3.402823466e+38f;
    int32_t best_i = 0x7fffffff;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int r0 = tile * 8 + warp * 2;
        if (r0 >= M) break;
        float a0 = 0.0f, a1 = 0.0f;
        const bool has1 = (r0 + 1 < M);
        for (int kb = blk_in_w; kb < n_blocks; kb += BPI) {
            const block_q8_1* y8 = sx + kb * 8;
            a0 += v5_dot<QT>(W + (size_t)r0 * row_bytes + (size_t)kb * BSZ, t_in_b, y8);
            if (has1) a1 += v5_dot<QT>(W + (size_t)(r0 + 1) * row_bytes + (size_t)kb * BSZ, t_in_b, y8);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
        }
        if (lane == 0) {
            if (a0 > best_v || (a0 == best_v && r0 < best_i)) { best_v = a0; best_i = r0; }
            if (has1 && (a1 > best_v || (a1 == best_v && (r0 + 1) < best_i))) { best_v = a1; best_i = r0 + 1; }
        }
    }

    __shared__ float   sv[4];
    __shared__ int32_t si[4];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float   bv = sv[0];
        int32_t bi = si[0];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        g_head_argmax_val[blockIdx.x] = bv;
        g_head_argmax_idx[blockIdx.x] = bi;
    }
}

__global__ void mmvq_v5_argmax_finish_kernel(int n_blocks, int32_t* __restrict__ out_token) {
    if (threadIdx.x != 0) return;
    float   bv = g_head_argmax_val[0];
    int32_t bi = g_head_argmax_idx[0];
    for (int i = 1; i < n_blocks; ++i) {
        const float   v  = g_head_argmax_val[i];
        const int32_t ix = g_head_argmax_idx[i];
        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
    }
    *out_token = bi;
    __threadfence_system();
}

// Fast contiguous-chunk kernel for K=256 (hc_up [8192x256]): 1 super-group per row, 4x+ SMEM reuse!
template <QuantType QT>
__global__ void __launch_bounds__(128) mmvq_v5_k256_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int M, size_t row_bytes, float scale, bool accumulate)
{
    __shared__ block_q8_1 sx[8];
    if (threadIdx.x < 8 * 10) {
        ((int*)sx)[threadIdx.x] = ((const int*)xq)[threadIdx.x];
    }
    __syncthreads();

    constexpr int TPB = V5Info<QT>::TPB;
    constexpr int RPB = 128 / TPB;
    const int t = threadIdx.x & (TPB - 1);
    const int g = threadIdx.x / TPB;
    const int n_tiles   = (M + RPB - 1) / RPB;
    const int t_per_blk = (n_tiles + gridDim.x - 1) / gridDim.x;
    const int t_beg     = blockIdx.x * t_per_blk;
    const int t_end     = (t_beg + t_per_blk < n_tiles) ? (t_beg + t_per_blk) : n_tiles;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int r = tile * RPB + g;
        if (r >= M) break;
        float acc = v5_dot<QT>(W + (size_t)r * row_bytes, t, sx);
#pragma unroll
        for (int off = TPB / 2; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (t == 0) {
            y[r] = accumulate ? (y[r] + scale * acc) : (scale * acc);
        }
    }
}

// Floating-point MMVQ (F32 / F16 / BF16): coalesced 1 warp per row
template <QuantType QT>
__global__ void __launch_bounds__(128) mmvq_float_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ xf,
    float* __restrict__ y,
    int M, int K, size_t row_bytes, float scale, bool accumulate)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r    = blockIdx.x * 4 + warp;
    if (r >= M) return;

    const uint8_t* row = W + (size_t)r * row_bytes;
    float acc = 0.0f;
    if constexpr (QT == QT_F32) {
        const float4* wp = (const float4*)row;
        const float4* xp = (const float4*)xf;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 w = wp[i], v = xp[i];
            acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    } else if constexpr (QT == QT_F16) {
        const uint4*  wp = (const uint4*)row;
        const float4* xp = (const float4*)xf;
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4   w  = wp[i];
            const float4  v0 = xp[2 * i + 0];
            const float4  v1 = xp[2 * i + 1];
            const float2  h0 = __half22float2(*(const __half2*)&w.x);
            const float2  h1 = __half22float2(*(const __half2*)&w.y);
            const float2  h2 = __half22float2(*(const __half2*)&w.z);
            const float2  h3 = __half22float2(*(const __half2*)&w.w);
            acc += h0.x * v0.x + h0.y * v0.y + h1.x * v0.z + h1.y * v0.w
                 + h2.x * v1.x + h2.y * v1.y + h3.x * v1.z + h3.y * v1.w;
        }
    } else { // QT_BF16
        const uint4*  wp = (const uint4*)row;
        const float4* xp = (const float4*)xf;
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4  w  = wp[i];
            const float4 v0 = xp[2 * i + 0];
            const float4 v1 = xp[2 * i + 1];
            acc += __uint_as_float(w.x << 16) * v0.x + __uint_as_float(w.x & 0xFFFF0000u) * v0.y
                 + __uint_as_float(w.y << 16) * v0.z + __uint_as_float(w.y & 0xFFFF0000u) * v0.w
                 + __uint_as_float(w.z << 16) * v1.x + __uint_as_float(w.z & 0xFFFF0000u) * v1.y
                 + __uint_as_float(w.w << 16) * v1.z + __uint_as_float(w.w & 0xFFFF0000u) * v1.w;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[r] = accumulate ? (y[r] + scale * acc) : (scale * acc);
    }
}

// ============================================================================
// V5 Fused MoE Pass 1: gate + up + SwiGLU -> block_q8_1[N * 16]
//   grid = (16, batch.count), block = 128 (4 warps).
//   Each warp handles 8 rows, 2 rows at a time (keeps regs tiny -> max occupancy!).
// ============================================================================
template <QuantType QT>
__global__ void __launch_bounds__(128) moe_p1_v5_kernel(
    const ExpertBatchDesc batch,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ h_q8,
    size_t row_bytes)
{
    __shared__ block_q8_1 sx[MOE_CHUNKS_IN];
    __shared__ float      sh[32];
    for (int i = threadIdx.x; i < MOE_CHUNKS_IN * 10; i += 128) {
        ((int*)sx)[i] = ((const int*)x_q8)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int e = blockIdx.y;
    const int b = blockIdx.x;
    const uint8_t* base = (const uint8_t*)batch.expert_ptrs[e];

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

#pragma unroll
    for (int j0 = 0; j0 < 8; j0 += 2) {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        const int r0 = b * 32 + warp * 8 + j0;
        const int r1 = r0 + 1;
        const uint8_t* g0_row = base + (size_t)(2 * r0 + 0) * row_bytes;
        const uint8_t* u0_row = base + (size_t)(2 * r0 + 1) * row_bytes;
        const uint8_t* g1_row = base + (size_t)(2 * r1 + 0) * row_bytes;
        const uint8_t* u1_row = base + (size_t)(2 * r1 + 1) * row_bytes;

        for (int kb = blk_in_w; kb < 8; kb += BPI) {
            const block_q8_1* y8 = sx + kb * 8;
            const size_t off = (size_t)kb * BSZ;
            g0 += v5_dot<QT>(g0_row + off, t_in_b, y8);
            u0 += v5_dot<QT>(u0_row + off, t_in_b, y8);
            g1 += v5_dot<QT>(g1_row + off, t_in_b, y8);
            u1 += v5_dot<QT>(u1_row + off, t_in_b, y8);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, off);
            u0 += __shfl_down_sync(0xffffffffu, u0, off);
            g1 += __shfl_down_sync(0xffffffffu, g1, off);
            u1 += __shfl_down_sync(0xffffffffu, u1, off);
        }
        if (lane == 0) {
            sh[warp * 8 + j0 + 0] = (g0 / (1.0f + expf(-g0))) * u0;
            sh[warp * 8 + j0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        quantize_q8_1_warp(sh[threadIdx.x], h_q8[e * 16 + b], threadIdx.x);
    }
}

// ============================================================================
// V5 Fused MoE Pass 2: multi-expert weighted down projection (K = 512 = 2 blocks)
//   128 threads/block, RPG = 4 contiguous rows per thread-group, ZERO atomicAdd!
//   - TPB =  8 (Q4_K, Q3_K, Q2_K): TPR = 16 (8 groups/blk x 4 rows = 32 rows/blk -> 64 blocks)
//   - TPB = 16 (Q6_K, Q4_0):       TPR = 32 (4 warps/blk  x 4 rows = 16 rows/blk -> 128 blocks)
//   - TPB = 32 (Q8_0):             TPR = 32 (4 warps/blk  x 4 rows = 16 rows/blk -> 128 blocks, 2 iters)
// ============================================================================
template <QuantType QT>
__global__ void __launch_bounds__(128) moe_p2_v5_kernel(
    const ExpertBatchDesc batch,
    const block_q8_1* __restrict__ h_q8,
    float* __restrict__ out,
    uint32_t gate_up_bytes,
    size_t down_row_bytes,
    bool accumulate)
{
    __shared__ block_q8_1 sh[8 * 16];
    const int n = batch.count;
    for (int i = threadIdx.x; i < n * 16 * 10; i += 128) {
        ((int*)sh)[i] = ((const int*)h_q8)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    TPR = (TPB == 8) ? 16 : 32;
    constexpr int    GPB = 128 / TPR;
    constexpr int    RPG = 4;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int t_row = threadIdx.x & (TPR - 1);
    const int grp   = threadIdx.x / TPR;
    const int r0    = (blockIdx.x * GPB + grp) * RPG;
    if (r0 >= MOE_N_OUT) return;

    float acc[RPG];
#pragma unroll
    for (int i = 0; i < RPG; ++i) acc[i] = 0.0f;

    for (int e = 0; e < n; ++e) {
        const uint8_t* ep = (const uint8_t*)batch.expert_ptrs[e] + gate_up_bytes;
        const float w = batch.weights[e];
        if constexpr (TPB == 32) {
            const block_q8_1* y0 = sh + e * 16;
            const block_q8_1* y1 = sh + e * 16 + 8;
#pragma unroll
            for (int i = 0; i < RPG; ++i) {
                const uint8_t* row = ep + (size_t)(r0 + i) * down_row_bytes;
                acc[i] += w * (v5_dot<QT>(row, t_row, y0) + v5_dot<QT>(row + BSZ, t_row, y1));
            }
        } else {
            const int kb     = t_row / TPB;
            const int t_in_b = t_row % TPB;
            const block_q8_1* y8 = sh + e * 16 + kb * 8;
#pragma unroll
            for (int i = 0; i < RPG; ++i) {
                const uint8_t* blk = ep + (size_t)(r0 + i) * down_row_bytes + (size_t)kb * BSZ;
                acc[i] += w * v5_dot<QT>(blk, t_in_b, y8);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPG; ++i) {
#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
            acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off);
        }
        if (t_row == 0) {
            out[r0 + i] = accumulate ? (out[r0 + i] + acc[i]) : acc[i];
        }
    }
}

// ============================================================================
// V5 Fused Shared Expert Pass 1 (templated fast path for matching quant types)
//   grid = 17 (16 row-groups of 32 + block 16 computes g_shexp_gate_scalar)
//   block = 128 (4 warps)
// ============================================================================
__device__ __forceinline__ void shexp_compute_gate_scalar(
    const float* __restrict__ w_gate_inp, const float* __restrict__ x_f32)
{
    __shared__ float ssum[4];
    float a = 0.0f;
    for (int i = threadIdx.x; i < MOE_N_IN; i += 128) {
        a += w_gate_inp[i] * x_f32[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = ssum[0] + ssum[1] + ssum[2] + ssum[3];
        g_shexp_gate_scalar = 1.0f / (1.0f + expf(-v));
    }
}

template <QuantType QT>
__global__ void __launch_bounds__(128) shexp_p1_v5_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ h_q8,
    size_t row_bytes)
{
    if (blockIdx.x == 16) {
        shexp_compute_gate_scalar(w_gate_inp, x_f32);
        return;
    }

    __shared__ block_q8_1 sx[MOE_CHUNKS_IN];
    __shared__ float      sh[32];
    for (int i = threadIdx.x; i < MOE_CHUNKS_IN * 10; i += 128) {
        ((int*)sx)[i] = ((const int*)x_q8)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int b        = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

#pragma unroll
    for (int j0 = 0; j0 < 8; j0 += 2) {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        const int r0 = b * 32 + warp * 8 + j0;
        const int r1 = r0 + 1;
        const uint8_t* g0_row = Wg + (size_t)r0 * row_bytes;
        const uint8_t* u0_row = Wu + (size_t)r0 * row_bytes;
        const uint8_t* g1_row = Wg + (size_t)r1 * row_bytes;
        const uint8_t* u1_row = Wu + (size_t)r1 * row_bytes;

        for (int kb = blk_in_w; kb < 8; kb += BPI) {
            const block_q8_1* y8 = sx + kb * 8;
            const size_t off = (size_t)kb * BSZ;
            g0 += v5_dot<QT>(g0_row + off, t_in_b, y8);
            u0 += v5_dot<QT>(u0_row + off, t_in_b, y8);
            g1 += v5_dot<QT>(g1_row + off, t_in_b, y8);
            u1 += v5_dot<QT>(u1_row + off, t_in_b, y8);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, off);
            u0 += __shfl_down_sync(0xffffffffu, u0, off);
            g1 += __shfl_down_sync(0xffffffffu, g1, off);
            u1 += __shfl_down_sync(0xffffffffu, u1, off);
        }
        if (lane == 0) {
            sh[warp * 8 + j0 + 0] = (g0 / (1.0f + expf(-g0))) * u0;
            sh[warp * 8 + j0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        quantize_q8_1_warp(sh[threadIdx.x], h_q8[b], threadIdx.x);
    }
}

// Generic fallback Pass 1 for mixed or floating-point shared expert gate/up types
__global__ void __launch_bounds__(128) shexp_p1_generic_kernel(
    const uint8_t* __restrict__ Wg, QuantType qg, size_t g_row_bytes,
    const uint8_t* __restrict__ Wu, QuantType qu, size_t u_row_bytes,
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_f32,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ h_q8)
{
    if (blockIdx.x == 16) {
        shexp_compute_gate_scalar(w_gate_inp, x_f32);
        return;
    }

    __shared__ block_q8_1 sx[MOE_CHUNKS_IN];
    __shared__ float      sh[32];
    for (int i = threadIdx.x; i < MOE_CHUNKS_IN * 10; i += 128) {
        ((int*)sx)[i] = ((const int*)x_q8)[i];
    }
    __syncthreads();

    const int b    = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int j = 0; j < 8; ++j) {
        const int r = b * 32 + warp * 8 + j;
        const uint8_t* gr = Wg + (size_t)r * g_row_bytes;
        const uint8_t* ur = Wu + (size_t)r * u_row_bytes;
        float g = 0.0f, u = 0.0f;
        for (int kb = 0; kb < 8; ++kb) {
            g += dot256_rt_warp(qg, gr, kb, lane, sx + kb * 8, x_f32);
            u += dot256_rt_warp(qu, ur, kb, lane, sx + kb * 8, x_f32);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xffffffffu, g, off);
            u += __shfl_down_sync(0xffffffffu, u, off);
        }
        if (lane == 0) sh[warp * 8 + j] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        quantize_q8_1_warp(sh[threadIdx.x], h_q8[b], threadIdx.x);
    }
}

// V5 Fused Shared Expert Pass 2 (templated fast path for quantized W_down)
template <QuantType QT>
__global__ void __launch_bounds__(128) shexp_p2_v5_kernel(
    const uint8_t* __restrict__ Wd,
    const block_q8_1* __restrict__ h_q8,
    float* __restrict__ out,
    size_t d_row_bytes,
    bool accumulate)
{
    __shared__ block_q8_1 sh[16];
    __shared__ float      sgate;
    for (int i = threadIdx.x; i < 16 * 10; i += 128) {
        ((int*)sh)[i] = ((const int*)h_q8)[i];
    }
    if (threadIdx.x == 0) sgate = g_shexp_gate_scalar;
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    TPR = (TPB == 8) ? 16 : 32;
    constexpr int    GPB = 128 / TPR;
    constexpr int    RPG = 4;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int t_row = threadIdx.x & (TPR - 1);
    const int grp   = threadIdx.x / TPR;
    const int r0    = (blockIdx.x * GPB + grp) * RPG;
    if (r0 >= MOE_N_OUT) return;

    const float gate = sgate;
    float acc[RPG];
    if constexpr (TPB == 32) {
#pragma unroll
        for (int i = 0; i < RPG; ++i) {
            const uint8_t* row = Wd + (size_t)(r0 + i) * d_row_bytes;
            acc[i] = v5_dot<QT>(row, t_row, sh) + v5_dot<QT>(row + BSZ, t_row, sh + 8);
        }
    } else {
        const int kb     = t_row / TPB;
        const int t_in_b = t_row % TPB;
        const block_q8_1* y8 = sh + kb * 8;
#pragma unroll
        for (int i = 0; i < RPG; ++i) {
            acc[i] = v5_dot<QT>(Wd + (size_t)(r0 + i) * d_row_bytes + (size_t)kb * BSZ, t_in_b, y8);
        }
    }
#pragma unroll
    for (int i = 0; i < RPG; ++i) {
#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
            acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off);
        }
        if (t_row == 0) {
            const float v = gate * acc[i];
            out[r0 + i] = accumulate ? (out[r0 + i] + v) : v;
        }
    }
}

// Generic fallback Pass 2 for floating-point W_down
__global__ void __launch_bounds__(128) shexp_p2_float_kernel(
    const uint8_t* __restrict__ Wd, QuantType qd, size_t d_row_bytes,
    const block_q8_1* __restrict__ h_q8, float* __restrict__ out, bool accumulate)
{
    __shared__ float shf[512];
    __shared__ float sgate;
    for (int i = threadIdx.x; i < 512; i += 128) {
        const block_q8_1& y = h_q8[i >> 5];
        shf[i] = y.d * (float)y.qs[i & 31];
    }
    if (threadIdx.x == 0) sgate = g_shexp_gate_scalar;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r    = blockIdx.x * 4 + warp;
    if (r >= MOE_N_OUT) return;
    const uint8_t* row = Wd + (size_t)r * d_row_bytes;
    float acc = 0.0f;
    if (lane < 16) {
        acc = (qd == QT_F32) ? dot32_f32(row, lane, shf)
            : (qd == QT_F16) ? dot32_f16(row, lane, shf)
                             : dot32_bf16(row, lane, shf);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        const float v = sgate * acc;
        out[r] = accumulate ? (out[r] + v) : v;
    }
}

// ============================================================================
// Row dequantization & PLE 16-row dequantization
// ============================================================================
__global__ void dequant_row_kernel(
    const uint8_t* __restrict__ src, int qtype, float* __restrict__ dst, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dequant_elem(src, (QuantType)qtype, i);
}

struct PleOffsetsByVal {
    uint32_t o[16];
};

__global__ void dequant_ple_kernel(
    const uint8_t* __restrict__ staging_base,
    PleOffsetsByVal row_offsets,
    int qtype, float scale, float* __restrict__ dst)
{
    const int h = blockIdx.x;   // 0..15
    const int w = threadIdx.x;  // 0..127
    const uint8_t* row = staging_base + row_offsets.o[h];
    const int bi = w >> 5;
    const int x  = w & 31;

    float v;
    if (qtype == (int)QT_Q5_0) {
        const uint8_t* blk = row + (size_t)bi * 22;
        const uint32_t qh  = ld32_any(blk + 2);
        const int      j   = x & 15;
        const int      lo  = (x < 16) ? (blk[6 + j] & 0x0F) : (blk[6 + j] >> 4);
        const int      hb  = (x < 16) ? ((qh >> j) & 1) : ((qh >> (j + 16)) & 1);
        v = f16_at(blk) * (float)((lo | (hb << 4)) - 16);
    } else { // QT_IQ4_NL
        const uint8_t* blk = row + (size_t)bi * 18;
        const int      j   = x & 15;
        const int      q   = (x < 16) ? (blk[2 + j] & 0x0F) : (blk[2 + j] >> 4);
        v = f16_at(blk) * (float)orin_kvalues_iq4nl[q];
    }
    dst[h * 128 + w] = scale * v;
}

// Persistent grids must not exceed the number of blocks that can be resident
// at once (sm_87 Orin Nano: 8 SMs, ~9-12 resident 128-thread blocks depending
// on register use). An overcommitted persistent grid serializes whole waves of
// blocks: the late blocks only start after early ones finish their full tile
// loop, wasting up to ~50% of the kernel (observed on the output-head matvec).
template <QuantType QT, typename K>
inline int resident_grid_128(K kernel, size_t smem = 1024) {
    // Occupancy depends on the (kernel, dynamic shared memory) pair. Cache per
    // pair: a single cached value per template instantiation would mix the
    // 1,024 B default with 20-40 KiB prefill launches and overcommit the
    // persistent grid, serializing whole waves of blocks.
    static std::map<std::pair<const void*, size_t>, int> cache;
    const auto key = std::make_pair(reinterpret_cast<const void*>(kernel), smem);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int dev = 0, sms = 0, per_sm = 0;
    int g;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        g = 128;  // conservative fallback: previous hardcoded value
    } else if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 128, smem) != cudaSuccess || per_sm < 1) {
        g = 12 * sms;
    } else {
        g = sms * per_sm;
    }
    cache[key] = g;
    return g;
}

template <QuantType QT>
inline void dispatch_mmvq_v5(
    const uint8_t* Wb, const block_q8_1* x_q8, float* y,
    int M, int K, size_t rb, float scale, bool accumulate, cudaStream_t stream)
{
    const int n_blocks = K / 256;
    if (n_blocks == 1) {
        constexpr int RPB = 128 / V5Info<QT>::TPB;
        int grid = (M + RPB - 1) / RPB;
        const int cap = resident_grid_128<QT>(mmvq_v5_k256_kernel<QT>);
        if (grid > cap) grid = cap; // never exceed residency -> no serialized waves
        mmvq_v5_k256_kernel<QT><<<grid, 128, 0, stream>>>(Wb, x_q8, y, M, rb, scale, accumulate);
        return;
    }
    const size_t smem = (size_t)n_blocks * 8 * sizeof(block_q8_1);
    if (M > 512) {
        int grid = (M + 7) / 8;
        const int cap = resident_grid_128<QT>(mmvq_v5_kernel<QT, 2>, smem);
        if (grid > cap) grid = cap; // persistent grid-stride eliminates 79MB redundant x_q8 SMEM loads!
        mmvq_v5_kernel<QT, 2><<<grid, 128, smem, stream>>>(Wb, x_q8, y, M, n_blocks, rb, scale, accumulate);
    } else {
        const int grid = (M + 3) / 4;
        mmvq_v5_kernel<QT, 1><<<grid, 128, smem, stream>>>(Wb, x_q8, y, M, n_blocks, rb, scale, accumulate);
    }
}

template <QuantType QT>
inline void dispatch_moe_v5(
    const ExpertBatchDesc& batch, uint32_t exp_gate_up_bytes,
    const block_q8_1* x_q8, block_q8_1* scratch_h_q8, float* moe_out,
    size_t row_bytes, size_t down_bytes, bool accumulate, cudaStream_t stream)
{
    const dim3 g1(MOE_FF_ROWS / 32, batch.count);
    moe_p1_v5_kernel<QT><<<g1, 128, 0, stream>>>(batch, x_q8, scratch_h_q8, row_bytes);

    constexpr int TPR = (V5Info<QT>::TPB == 8) ? 16 : 32;
    constexpr int RPB = (128 / TPR) * 4;
    const int g2 = (MOE_N_OUT + RPB - 1) / RPB;
    moe_p2_v5_kernel<QT><<<g2, 128, 0, stream>>>(
        batch, scratch_h_q8, moe_out, exp_gate_up_bytes, down_bytes, accumulate);
}

// ============================================================================
// BATCHED PREFILL KERNELS (Reads each weight row ONCE across BT_MAX tokens!)
// ============================================================================

template <QuantType QT, int BT_MAX>
__global__ void __launch_bounds__(128) mmvq_batch_v5_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    int M, int n_blocks, int bt, size_t row_bytes, float scale, bool accumulate)
{
    extern __shared__ block_q8_1 sx[];
    const int x_stride_q8 = n_blocks * 8;
    const int total_ints  = bt * x_stride_q8 * 10;
    for (int i = threadIdx.x; i < total_ints; i += 128) {
        ((int*)sx)[i] = ((const int*)xq_batch)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

    const int n_tiles   = (M + 3) / 4;
    const int t_per_blk = (n_tiles + gridDim.x - 1) / gridDim.x;
    const int t_beg     = blockIdx.x * t_per_blk;
    const int t_end     = (t_beg + t_per_blk < n_tiles) ? (t_beg + t_per_blk) : n_tiles;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int r = tile * 4 + warp;
        if (r >= M) break;
        float acc[BT_MAX];
#pragma unroll
        for (int b = 0; b < BT_MAX; ++b) acc[b] = 0.0f;

        const uint8_t* wrow = W + (size_t)r * row_bytes;
        for (int kb = blk_in_w; kb < n_blocks; kb += BPI) {
            v5_dot_bt<QT, BT_MAX>(wrow + (size_t)kb * BSZ, t_in_b, sx, x_stride_q8, kb, bt, acc);
        }
#pragma unroll
        for (int b = 0; b < BT_MAX; ++b) {
            if (b >= bt) break;
            float v = acc[b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                float* dst = y_batch + (size_t)b * M + r;
                *dst = accumulate ? (*dst + scale * v) : (scale * v);
            }
        }
    }
}

template <QuantType QT>
__global__ void __launch_bounds__(128) mmvq_batch_k256_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    int M, int bt, size_t row_bytes, float scale, bool accumulate)
{
    __shared__ block_q8_1 sx[8 * 8];
    const int total_ints = bt * 8 * 10;
    for (int i = threadIdx.x; i < total_ints; i += 128) {
        ((int*)sx)[i] = ((const int*)xq_batch)[i];
    }
    __syncthreads();

    constexpr int TPB = V5Info<QT>::TPB;
    constexpr int RPB = 128 / TPB;
    const int t = threadIdx.x & (TPB - 1);
    const int g = threadIdx.x / TPB;
    const int n_tiles   = (M + RPB - 1) / RPB;
    const int t_per_blk = (n_tiles + gridDim.x - 1) / gridDim.x;
    const int t_beg     = blockIdx.x * t_per_blk;
    const int t_end     = (t_beg + t_per_blk < n_tiles) ? (t_beg + t_per_blk) : n_tiles;

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int r = tile * RPB + g;
        float acc[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
        if (r < M) {
            v5_dot_bt<QT, 8>(W + (size_t)r * row_bytes, t, sx, 8, 0, bt, acc);
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= bt) break;
            float v = acc[b];
#pragma unroll
            for (int off = TPB / 2; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (t == 0 && r < M) {
                float* dst = y_batch + (size_t)b * M + r;
                *dst = accumulate ? (*dst + scale * v) : (scale * v);
            }
        }
    }
}

template <QuantType QT>
__global__ void __launch_bounds__(128) mmvq_batch_float_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ xf_batch,
    float* __restrict__ y_batch,
    int M, int K, int bt, size_t row_bytes, float scale, bool accumulate)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r    = blockIdx.x * 4 + warp;
    if (r >= M) return;

    const uint8_t* row = W + (size_t)r * row_bytes;
    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    if constexpr (QT == QT_F32) {
        const float4* wp = (const float4*)row;
        const int n4 = K >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 w = wp[i];
            for (int b = 0; b < bt; ++b) {
                const float4 v = ((const float4*)(xf_batch + (size_t)b * K))[i];
                acc[b] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
            }
        }
    } else if constexpr (QT == QT_F16) {
        const uint4* wp = (const uint4*)row;
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4  w  = wp[i];
            const float2 h0 = __half22float2(*(const __half2*)&w.x);
            const float2 h1 = __half22float2(*(const __half2*)&w.y);
            const float2 h2 = __half22float2(*(const __half2*)&w.z);
            const float2 h3 = __half22float2(*(const __half2*)&w.w);
            for (int b = 0; b < bt; ++b) {
                const float4* xp = (const float4*)(xf_batch + (size_t)b * K);
                const float4 v0 = xp[2 * i + 0];
                const float4 v1 = xp[2 * i + 1];
                acc[b] += h0.x * v0.x + h0.y * v0.y + h1.x * v0.z + h1.y * v0.w
                        + h2.x * v1.x + h2.y * v1.y + h3.x * v1.z + h3.y * v1.w;
            }
        }
    } else { // QT_BF16
        const uint4* wp = (const uint4*)row;
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4 w = wp[i];
            const float w0 = __uint_as_float(w.x << 16), w1 = __uint_as_float(w.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(w.y << 16), w3 = __uint_as_float(w.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(w.z << 16), w5 = __uint_as_float(w.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(w.w << 16), w7 = __uint_as_float(w.w & 0xFFFF0000u);
            for (int b = 0; b < bt; ++b) {
                const float4* xp = (const float4*)(xf_batch + (size_t)b * K);
                const float4 v0 = xp[2 * i + 0];
                const float4 v1 = xp[2 * i + 1];
                acc[b] += w0 * v0.x + w1 * v0.y + w2 * v0.z + w3 * v0.w
                        + w4 * v1.x + w5 * v1.y + w6 * v1.z + w7 * v1.w;
            }
        }
    }

    for (int b = 0; b < bt; ++b) {
        float v = acc[b];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            float* dst = y_batch + (size_t)b * M + r;
            *dst = accumulate ? (*dst + scale * v) : (scale * v);
        }
    }
}

template <QuantType QT>
inline void dispatch_mmvq_batch_v5(
    const uint8_t* Wb, const block_q8_1* x_q8_batch, float* y_batch,
    int M, int K, int B, size_t rb, float scale, bool accumulate, cudaStream_t stream)
{
    const int n_blocks = K / 256;
    const int x_stride_q8 = K / 32;
    if (n_blocks == 1) {
        constexpr int RPB = 128 / V5Info<QT>::TPB;
        int grid = (M + RPB - 1) / RPB;
        const int cap = resident_grid_128<QT>(mmvq_batch_k256_kernel<QT>);
        if (grid > cap) grid = cap;
        for (int t0 = 0; t0 < B; t0 += 8) {
            int bt = (B - t0 < 8) ? (B - t0) : 8;
            mmvq_batch_k256_kernel<QT><<<grid, 128, 0, stream>>>(
                Wb, x_q8_batch + (size_t)t0 * x_stride_q8, y_batch + (size_t)t0 * M,
                M, bt, rb, scale, accumulate);
        }
        return;
    }
    if (K <= 4096) {
        int grid = (M + 3) / 4;
        const size_t smem_max = (size_t)8 * x_stride_q8 * sizeof(block_q8_1);
        const int cap = resident_grid_128<QT>(mmvq_batch_v5_kernel<QT, 8>, smem_max);
        if (grid > cap) grid = cap;
        for (int t0 = 0; t0 < B; t0 += 8) {
            int bt = (B - t0 < 8) ? (B - t0) : 8;
            const size_t smem = (size_t)bt * x_stride_q8 * sizeof(block_q8_1);
            mmvq_batch_v5_kernel<QT, 8><<<grid, 128, smem, stream>>>(
                Wb, x_q8_batch + (size_t)t0 * x_stride_q8, y_batch + (size_t)t0 * M,
                M, n_blocks, bt, rb, scale, accumulate);
        }
    } else { // K == 8192 -> BT_MAX = 4 fits in 40,960 B SMEM
        int grid = (M + 3) / 4;
        const size_t smem_max = (size_t)4 * x_stride_q8 * sizeof(block_q8_1);
        const int cap = resident_grid_128<QT>(mmvq_batch_v5_kernel<QT, 4>, smem_max);
        if (grid > cap) grid = cap;
        for (int t0 = 0; t0 < B; t0 += 4) {
            int bt = (B - t0 < 4) ? (B - t0) : 4;
            const size_t smem = (size_t)bt * x_stride_q8 * sizeof(block_q8_1);
            mmvq_batch_v5_kernel<QT, 4><<<grid, 128, smem, stream>>>(
                Wb, x_q8_batch + (size_t)t0 * x_stride_q8, y_batch + (size_t)t0 * M,
                M, n_blocks, bt, rb, scale, accumulate);
        }
    }
}

// Batched Shared Expert Pass 1 (bt <= 8 tokens per launch, reads W_gate & W_up ONCE!)
template <QuantType QT>
__global__ void __launch_bounds__(128) shexp_p1_batch_v5_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const float* __restrict__ w_gate_inp,
    const float* __restrict__ x_f32_batch,
    const block_q8_1* __restrict__ x_q8_batch,
    block_q8_1* __restrict__ h_q8,
    int bt, size_t row_bytes)
{
    if (blockIdx.x == 16) {
        __shared__ float ssum[4];
        for (int b = 0; b < bt; ++b) {
            const float* xf = x_f32_batch + (size_t)b * MOE_N_IN;
            float a = 0.0f;
            for (int i = threadIdx.x; i < MOE_N_IN; i += 128) a += w_gate_inp[i] * xf[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = a;
            __syncthreads();
            if (threadIdx.x == 0) {
                float v = ssum[0] + ssum[1] + ssum[2] + ssum[3];
                g_shexp_gate_batch[b] = 1.0f / (1.0f + expf(-v));
            }
            __syncthreads();
        }
        return;
    }

    __shared__ block_q8_1 sx[8 * MOE_CHUNKS_IN]; // 20,480 B
    __shared__ float      sh[8][32];             // 1,024 B
    const int total_ints = bt * MOE_CHUNKS_IN * 10;
    for (int i = threadIdx.x; i < total_ints; i += 128) {
        ((int*)sx)[i] = ((const int*)x_q8_batch)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int blk      = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

    for (int j = 0; j < 8; ++j) {
        const int r = blk * 32 + warp * 8 + j;
        const uint8_t* gr = Wg + (size_t)r * row_bytes;
        const uint8_t* ur = Wu + (size_t)r * row_bytes;
        float g[8], u[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) { g[b] = 0.0f; u[b] = 0.0f; }

        for (int kb = blk_in_w; kb < 8; kb += BPI) {
            const size_t off = (size_t)kb * BSZ;
            v5_dot_bt<QT, 8>(gr + off, t_in_b, sx, MOE_CHUNKS_IN, kb, bt, g);
            v5_dot_bt<QT, 8>(ur + off, t_in_b, sx, MOE_CHUNKS_IN, kb, bt, u);
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= bt) break;
            float gv = g[b], uv = u[b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xffffffffu, gv, off);
                uv += __shfl_down_sync(0xffffffffu, uv, off);
            }
            if (lane == 0) {
                sh[b][warp * 8 + j] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
    __syncthreads();
    for (int b = warp; b < bt; b += 4) {
        quantize_q8_1_warp(sh[b][lane], h_q8[b * 16 + blk], lane);
    }
}

template <QuantType QT>
__global__ void __launch_bounds__(128) shexp_p2_batch_v5_kernel(
    const uint8_t* __restrict__ Wd,
    const block_q8_1* __restrict__ h_q8,
    float* __restrict__ out_batch,
    int bt, size_t d_row_bytes, bool accumulate)
{
    __shared__ block_q8_1 sh[8 * 16];
    __shared__ float      sgate[8];
    const int total_ints = bt * 16 * 10;
    for (int i = threadIdx.x; i < total_ints; i += 128) {
        ((int*)sh)[i] = ((const int*)h_q8)[i];
    }
    if (threadIdx.x < bt) sgate[threadIdx.x] = g_shexp_gate_batch[threadIdx.x];
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    TPR = (TPB == 8) ? 16 : 32;
    constexpr int    GPB = 128 / TPR;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int t_row = threadIdx.x & (TPR - 1);
    const int grp   = threadIdx.x / TPR;
    const int r     = blockIdx.x * GPB + grp;
    if (r >= MOE_N_OUT) return;

    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    const uint8_t* row = Wd + (size_t)r * d_row_bytes;
    if constexpr (TPB == 32) {
        v5_dot_bt<QT, 8>(row,       t_row, sh, 16, 0, bt, acc);
        v5_dot_bt<QT, 8>(row + BSZ, t_row, sh, 16, 1, bt, acc);
    } else {
        const int kb     = t_row / TPB;
        const int t_in_b = t_row % TPB;
        v5_dot_bt<QT, 8>(row + (size_t)kb * BSZ, t_in_b, sh, 16, kb, bt, acc);
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b >= bt) break;
        float v = acc[b];
#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (t_row == 0) {
            const float val = sgate[b] * v;
            float* dst = out_batch + (size_t)b * MOE_N_OUT + r;
            *dst = accumulate ? (*dst + val) : val;
        }
    }
}

// ============================================================================
// Single-Expert Batched MoE Pass 1 + Pass 2 (reads 1 expert ONCE for 1..8 tokens!)
// ============================================================================
template <QuantType QT>
__global__ void __launch_bounds__(128) moe_exp_p1_batch_kernel(
    const uint8_t* __restrict__ exp_base,
    const block_q8_1* __restrict__ all_x_q8,
    const MoeTokenBatch tb,
    block_q8_1* __restrict__ h_q8,
    size_t row_bytes,
    int use_stage)
{
    __shared__ block_q8_1 sx[8 * MOE_CHUNKS_IN]; // 20,480 B
    __shared__ float      sh[8][32];             // 1,024 B
    extern __shared__ uint8_t w_stage[];         // 64 rows x row_bytes (optional)
    const bool stage_w = use_stage != 0;
    // Bulk-stage this block's 64 gate/up rows into shared memory once: turns the
    // per-row mapped-memory latency stalls (the dominant cost at 16K windows)
    // into one independent-parallel bulk load followed by smem-only compute.
    const uint8_t* rows_base = stage_w ? w_stage
                                       : (exp_base + (size_t)blockIdx.x * 64 * row_bytes);
    if (stage_w) {
        const uint8_t* src64 = exp_base + (size_t)blockIdx.x * 64 * row_bytes;
        const size_t stage_bytes = 64 * row_bytes;
        for (size_t i = threadIdx.x * 16; i + 16 <= stage_bytes; i += 128 * 16) {
            *(uint4*)(w_stage + i) = *(const uint4*)(src64 + i);
        }
    }
    const int bt = tb.count;
    for (int b = 0; b < bt; ++b) {
        const int* src = (const int*)(all_x_q8 + (size_t)tb.tok_idx[b] * MOE_CHUNKS_IN);
        int*       dst = (int*)(sx + b * MOE_CHUNKS_IN);
        for (int i = threadIdx.x; i < MOE_CHUNKS_IN * 10; i += 128) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    BPI = 32 / TPB;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int blk      = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    const int blk_in_w = lane / TPB;
    const int t_in_b   = lane % TPB;

    for (int j = 0; j < 8; ++j) {
        const int lr = warp * 8 + j;                 // local r within this block
        const uint8_t* g_row = rows_base + (size_t)(2 * lr + 0) * row_bytes;
        const uint8_t* u_row = rows_base + (size_t)(2 * lr + 1) * row_bytes;
        float g[8], u[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) { g[b] = 0.0f; u[b] = 0.0f; }

        for (int kb = blk_in_w; kb < 8; kb += BPI) {
            const size_t off = (size_t)kb * BSZ;
            v5_dot_bt<QT, 8>(g_row + off, t_in_b, sx, MOE_CHUNKS_IN, kb, bt, g);
            v5_dot_bt<QT, 8>(u_row + off, t_in_b, sx, MOE_CHUNKS_IN, kb, bt, u);
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= bt) break;
            float gv = g[b], uv = u[b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xffffffffu, gv, off);
                uv += __shfl_down_sync(0xffffffffu, uv, off);
            }
            if (lane == 0) {
                sh[b][warp * 8 + j] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
    __syncthreads();
    for (int b = warp; b < bt; b += 4) {
        quantize_q8_1_warp(sh[b][lane], h_q8[b * 16 + blk], lane);
    }
}

template <QuantType QT>
__global__ void __launch_bounds__(128) moe_exp_p2_batch_kernel(
    const uint8_t* __restrict__ exp_down,
    const block_q8_1* __restrict__ h_q8,
    const MoeTokenBatch tb,
    float* __restrict__ all_moe_out,
    size_t down_row_bytes)
{
    __shared__ block_q8_1 sh[8 * 16];
    const int bt = tb.count;
    const int total_ints = bt * 16 * 10;
    for (int i = threadIdx.x; i < total_ints; i += 128) {
        ((int*)sh)[i] = ((const int*)h_q8)[i];
    }
    __syncthreads();

    constexpr int    TPB = V5Info<QT>::TPB;
    constexpr int    TPR = (TPB == 8) ? 16 : 32;
    constexpr int    GPB = 128 / TPR;
    constexpr size_t BSZ = V5Info<QT>::B;

    const int t_row = threadIdx.x & (TPR - 1);
    const int grp   = threadIdx.x / TPR;
    const int r     = blockIdx.x * GPB + grp;
    if (r >= MOE_N_OUT) return;

    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    const uint8_t* row = exp_down + (size_t)r * down_row_bytes;
    if constexpr (TPB == 32) {
        v5_dot_bt<QT, 8>(row,       t_row, sh, 16, 0, bt, acc);
        v5_dot_bt<QT, 8>(row + BSZ, t_row, sh, 16, 1, bt, acc);
    } else {
        const int kb     = t_row / TPB;
        const int t_in_b = t_row % TPB;
        v5_dot_bt<QT, 8>(row + (size_t)kb * BSZ, t_in_b, sh, 16, kb, bt, acc);
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b >= bt) break;
        float v = acc[b];
#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (t_row == 0) {
            all_moe_out[(size_t)tb.tok_idx[b] * MOE_N_OUT + r] += tb.weights[b] * v;
        }
    }
}

template <QuantType QT>
inline void dispatch_moe_single_exp_batch(
    const uint8_t* ep, uint32_t exp_gate_up_bytes,
    const block_q8_1* all_x_q8, const MoeTokenBatch& tb,
    block_q8_1* scratch_h_q8, float* all_moe_out,
    size_t row_bytes, size_t down_bytes, cudaStream_t stream)
{
    // Stage the whole expert's gate+up weights into dynamic shared memory once
    // (per block: 32 pairs x 2 rows x row_bytes). Falls back to global reads if
    // the device cannot carve the SMEM (older arch / oversized rows).
    static size_t smem_cap = 0;                  // 0 = unknown
    if (smem_cap == 0) {
        int dev = 0, max_dyn = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_dyn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (cudaFuncSetAttribute(moe_exp_p1_batch_kernel<QT>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 181504) != cudaSuccess) {
            smem_cap = 49152;                    // default SMEM limit
        } else {
            smem_cap = (size_t)(max_dyn > 0 ? max_dyn : 49152);
        }
    }
    const size_t stage_bytes = 64 * (size_t)row_bytes;
    if (stage_bytes + 21504 <= smem_cap) {
        moe_exp_p1_batch_kernel<QT><<<MOE_FF_ROWS / 32, 128, stage_bytes + 21504, stream>>>(
            ep, all_x_q8, tb, scratch_h_q8, row_bytes, 1);
    } else {
        moe_exp_p1_batch_kernel<QT><<<MOE_FF_ROWS / 32, 128, 0, stream>>>(
            ep, all_x_q8, tb, scratch_h_q8, row_bytes, 0);
    }

    constexpr int TPR = (V5Info<QT>::TPB == 8) ? 16 : 32;
    constexpr int GPB = 128 / TPR;
    const int g2 = (MOE_N_OUT + GPB - 1) / GPB;
    moe_exp_p2_batch_kernel<QT><<<g2, 128, 0, stream>>>(
        ep + exp_gate_up_bytes, scratch_h_q8, tb, all_moe_out, down_bytes);
}

} // namespace

// ============================================================================
// Public API
// ============================================================================

void launch_quantize_q8_1(
    const float* x, block_q8_1* y_q8, int n, float scale, cudaStream_t stream)
{
    if (n <= 0) return;
    const int nb   = n / 32;
    const int grid = (nb + 3) / 4;
    quantize_q8_1_kernel<<<grid, 128, 0, stream>>>(x, y_q8, n, scale);
}

void launch_dequant_row(
    const void* src_row, QuantType qtype, float* dst, int n, cudaStream_t stream)
{
    if (n <= 0) return;
    const int grid = (n + 255) / 256;
    dequant_row_kernel<<<grid, 256, 0, stream>>>((const uint8_t*)src_row, (int)qtype, dst, n);
}

void launch_dequant_ple_16rows(
    const uint8_t* staging_base, const uint32_t row_byte_offsets[16],
    QuantType qtype, float ple_scale, float* dst_2048, cudaStream_t stream)
{
    PleOffsetsByVal offs;
    for (int i = 0; i < 16; ++i) offs.o[i] = row_byte_offsets[i];
    dequant_ple_kernel<<<16, 128, 0, stream>>>(staging_base, offs, (int)qtype, ple_scale, dst_2048);
}

void launch_mmvq(
    const void* W, QuantType qtype, const float* x_f32, const block_q8_1* x_q8,
    float* y, int M, int K, float scale, bool accumulate, cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    const size_t   rb = qt_row_bytes(qtype, (size_t)K);
    const uint8_t* Wb = (const uint8_t*)W;

    switch (qtype) {
        case QT_Q4_K: dispatch_mmvq_v5<QT_Q4_K>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_Q6_K: dispatch_mmvq_v5<QT_Q6_K>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_Q3_K: dispatch_mmvq_v5<QT_Q3_K>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_Q2_K: dispatch_mmvq_v5<QT_Q2_K>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_Q8_0: dispatch_mmvq_v5<QT_Q8_0>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_Q4_0: dispatch_mmvq_v5<QT_Q4_0>(Wb, x_q8, y, M, K, rb, scale, accumulate, stream); return;
        case QT_F32:  mmvq_float_kernel<QT_F32> <<<(M + 3) / 4, 128, 0, stream>>>(Wb, x_f32, y, M, K, rb, scale, accumulate); return;
        case QT_F16:  mmvq_float_kernel<QT_F16> <<<(M + 3) / 4, 128, 0, stream>>>(Wb, x_f32, y, M, K, rb, scale, accumulate); return;
        case QT_BF16: mmvq_float_kernel<QT_BF16><<<(M + 3) / 4, 128, 0, stream>>>(Wb, x_f32, y, M, K, rb, scale, accumulate); return;
        default: return;
    }
}

void launch_mmvq_argmax(
    const void* W, QuantType qtype, const float* x_f32, const block_q8_1* x_q8,
    float* fallback_logits, int M, int K, int32_t* out_token_dev, cudaStream_t stream)
{
    const int      n_blocks = K / 256;
    const size_t   rb       = qt_row_bytes(qtype, (size_t)K);
    const size_t   smem     = (size_t)n_blocks * 8 * sizeof(block_q8_1);
    const uint8_t* Wb       = (const uint8_t*)W;

    switch (qtype) {
        case QT_Q6_K: {
            // Grid sized to actual residency (overcommit serializes whole waves).
            const int grid = resident_grid_128<QT_Q6_K>(mmvq_v5_argmax_kernel<QT_Q6_K>, smem);
            mmvq_v5_argmax_kernel<QT_Q6_K><<<grid, 128, smem, stream>>>(Wb, x_q8, M, n_blocks, rb);
            mmvq_v5_argmax_finish_kernel<<<1, 1, 0, stream>>>(grid, out_token_dev);
            return; }
        case QT_Q4_K: {
            const int grid = resident_grid_128<QT_Q4_K>(mmvq_v5_argmax_kernel<QT_Q4_K>, smem);
            mmvq_v5_argmax_kernel<QT_Q4_K><<<grid, 128, smem, stream>>>(Wb, x_q8, M, n_blocks, rb);
            mmvq_v5_argmax_finish_kernel<<<1, 1, 0, stream>>>(grid, out_token_dev);
            return; }
        case QT_Q8_0: {
            const int grid = resident_grid_128<QT_Q8_0>(mmvq_v5_argmax_kernel<QT_Q8_0>, smem);
            mmvq_v5_argmax_kernel<QT_Q8_0><<<grid, 128, smem, stream>>>(Wb, x_q8, M, n_blocks, rb);
            mmvq_v5_argmax_finish_kernel<<<1, 1, 0, stream>>>(grid, out_token_dev);
            return; }
        default:
            launch_mmvq(W, qtype, x_f32, x_q8, fallback_logits, M, K, 1.0f, false, stream);
            return;
    }
}

void launch_moe_experts_fused(
    const ExpertBatchDesc& batch, QuantType exp_qtype, uint32_t exp_gate_up_bytes,
    const block_q8_1* x_q8, block_q8_1* scratch_h_q8, float* moe_out,
    bool accumulate, cudaStream_t stream)
{
    if (batch.count <= 0) return;
    const size_t row_bytes  = qt_row_bytes(exp_qtype, (size_t)MOE_N_IN);
    const size_t down_bytes = qt_row_bytes(exp_qtype, (size_t)MOE_FF_ROWS);

    switch (exp_qtype) {
        case QT_Q3_K: dispatch_moe_v5<QT_Q3_K>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        case QT_Q4_K: dispatch_moe_v5<QT_Q4_K>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        case QT_Q2_K: dispatch_moe_v5<QT_Q2_K>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        case QT_Q6_K: dispatch_moe_v5<QT_Q6_K>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        case QT_Q8_0: dispatch_moe_v5<QT_Q8_0>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        case QT_Q4_0: dispatch_moe_v5<QT_Q4_0>(batch, exp_gate_up_bytes, x_q8, scratch_h_q8, moe_out, row_bytes, down_bytes, accumulate, stream); return;
        default: return;
    }
}

void launch_shared_expert_fused(
    const void* W_gate, QuantType qt_gate,
    const void* W_up,   QuantType qt_up,
    const void* W_down, QuantType qt_down,
    const float* w_shexp_gate_inp, const float* x_f32,
    const block_q8_1* x_q8, block_q8_1* scratch_h_q8,
    float* out, bool accumulate, cudaStream_t stream)
{
    const uint8_t* Wgb = (const uint8_t*)W_gate;
    const uint8_t* Wub = (const uint8_t*)W_up;
    const uint8_t* Wdb = (const uint8_t*)W_down;
    const size_t g_rb  = qt_row_bytes(qt_gate, (size_t)MOE_N_IN);
    const size_t u_rb  = qt_row_bytes(qt_up,   (size_t)MOE_N_IN);
    const size_t d_rb  = qt_row_bytes(qt_down, (size_t)MOE_FF_ROWS);

    // Pass 1: fast templated path when gate & up share a quantized type
    if (qt_gate == qt_up) {
        switch (qt_gate) {
            case QT_Q4_K: shexp_p1_v5_kernel<QT_Q4_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            case QT_Q6_K: shexp_p1_v5_kernel<QT_Q6_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            case QT_Q8_0: shexp_p1_v5_kernel<QT_Q8_0><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            case QT_Q3_K: shexp_p1_v5_kernel<QT_Q3_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            case QT_Q2_K: shexp_p1_v5_kernel<QT_Q2_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            case QT_Q4_0: shexp_p1_v5_kernel<QT_Q4_0><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8, g_rb); goto pass2;
            default: break;
        }
    }
    shexp_p1_generic_kernel<<<17, 128, 0, stream>>>(
        Wgb, qt_gate, g_rb, Wub, qt_up, u_rb, w_shexp_gate_inp, x_f32, x_q8, scratch_h_q8);

pass2:
    switch (qt_down) {
        case QT_Q4_K: shexp_p2_v5_kernel<QT_Q4_K><<<64,  128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        case QT_Q6_K: shexp_p2_v5_kernel<QT_Q6_K><<<128, 128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        case QT_Q8_0: shexp_p2_v5_kernel<QT_Q8_0><<<128, 128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        case QT_Q3_K: shexp_p2_v5_kernel<QT_Q3_K><<<64,  128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        case QT_Q2_K: shexp_p2_v5_kernel<QT_Q2_K><<<64,  128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        case QT_Q4_0: shexp_p2_v5_kernel<QT_Q4_0><<<128, 128, 0, stream>>>(Wdb, scratch_h_q8, out, d_rb, accumulate); return;
        default:
            shexp_p2_float_kernel<<<MOE_N_OUT / 4, 128, 0, stream>>>(Wdb, qt_down, d_rb, scratch_h_q8, out, accumulate);
            return;
    }
}

void launch_mmvq_batch(
    const void* W, QuantType qtype, const float* x_f32_batch, const block_q8_1* x_q8_batch,
    float* y_batch, int M, int K, int B, float scale, bool accumulate, cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || B <= 0) return;
    if (B == 1) {
        launch_mmvq(W, qtype, x_f32_batch, x_q8_batch, y_batch, M, K, scale, accumulate, stream);
        return;
    }
    const size_t   rb = qt_row_bytes(qtype, (size_t)K);
    const uint8_t* Wb = (const uint8_t*)W;

    switch (qtype) {
        case QT_Q4_K: dispatch_mmvq_batch_v5<QT_Q4_K>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_Q6_K: dispatch_mmvq_batch_v5<QT_Q6_K>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_Q3_K: dispatch_mmvq_batch_v5<QT_Q3_K>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_Q2_K: dispatch_mmvq_batch_v5<QT_Q2_K>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_Q8_0: dispatch_mmvq_batch_v5<QT_Q8_0>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_Q4_0: dispatch_mmvq_batch_v5<QT_Q4_0>(Wb, x_q8_batch, y_batch, M, K, B, rb, scale, accumulate, stream); return;
        case QT_F32:
            for (int t0 = 0; t0 < B; t0 += 8) {
                int bt = (B - t0 < 8) ? (B - t0) : 8;
                mmvq_batch_float_kernel<QT_F32><<<(M + 3) / 4, 128, 0, stream>>>(
                    Wb, x_f32_batch + (size_t)t0 * K, y_batch + (size_t)t0 * M, M, K, bt, rb, scale, accumulate);
            }
            return;
        case QT_F16:
            for (int t0 = 0; t0 < B; t0 += 8) {
                int bt = (B - t0 < 8) ? (B - t0) : 8;
                mmvq_batch_float_kernel<QT_F16><<<(M + 3) / 4, 128, 0, stream>>>(
                    Wb, x_f32_batch + (size_t)t0 * K, y_batch + (size_t)t0 * M, M, K, bt, rb, scale, accumulate);
            }
            return;
        case QT_BF16:
            for (int t0 = 0; t0 < B; t0 += 8) {
                int bt = (B - t0 < 8) ? (B - t0) : 8;
                mmvq_batch_float_kernel<QT_BF16><<<(M + 3) / 4, 128, 0, stream>>>(
                    Wb, x_f32_batch + (size_t)t0 * K, y_batch + (size_t)t0 * M, M, K, bt, rb, scale, accumulate);
            }
            return;
        default: return;
    }
}

void launch_shared_expert_batch(
    const void* W_gate, QuantType qt_gate,
    const void* W_up,   QuantType qt_up,
    const void* W_down, QuantType qt_down,
    const float* w_shexp_gate_inp,
    const float* x_f32_batch,
    const block_q8_1* x_q8_batch,
    block_q8_1* scratch_h_q8,
    float* out_batch,
    int B, bool accumulate, cudaStream_t stream)
{
    if (B <= 0) return;
    if (B == 1) {
        launch_shared_expert_fused(W_gate, qt_gate, W_up, qt_up, W_down, qt_down,
                                   w_shexp_gate_inp, x_f32_batch, x_q8_batch, scratch_h_q8, out_batch, accumulate, stream);
        return;
    }
    auto is_v5_qt = [](QuantType q) {
        return q == QT_Q4_K || q == QT_Q6_K || q == QT_Q3_K || q == QT_Q2_K || q == QT_Q8_0 || q == QT_Q4_0;
    };
    if (qt_gate != qt_up || !is_v5_qt(qt_gate) || !is_v5_qt(qt_down)) {
        for (int b = 0; b < B; ++b) {
            launch_shared_expert_fused(
                W_gate, qt_gate, W_up, qt_up, W_down, qt_down,
                w_shexp_gate_inp,
                x_f32_batch + (size_t)b * MOE_N_IN,
                x_q8_batch  + (size_t)b * MOE_CHUNKS_IN,
                scratch_h_q8,
                out_batch   + (size_t)b * MOE_N_OUT,
                accumulate, stream);
        }
        return;
    }

    const uint8_t* Wgb = (const uint8_t*)W_gate;
    const uint8_t* Wub = (const uint8_t*)W_up;
    const uint8_t* Wdb = (const uint8_t*)W_down;
    const size_t g_rb  = qt_row_bytes(qt_gate, (size_t)MOE_N_IN);
    const size_t d_rb  = qt_row_bytes(qt_down, (size_t)MOE_FF_ROWS);

    for (int t0 = 0; t0 < B; t0 += 8) {
        int bt = (B - t0 < 8) ? (B - t0) : 8;
        const float*      xf = x_f32_batch + (size_t)t0 * MOE_N_IN;
        const block_q8_1* xq = x_q8_batch  + (size_t)t0 * MOE_CHUNKS_IN;
        float*            ob = out_batch   + (size_t)t0 * MOE_N_OUT;

        switch (qt_gate) {
            case QT_Q4_K: shexp_p1_batch_v5_kernel<QT_Q4_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            case QT_Q6_K: shexp_p1_batch_v5_kernel<QT_Q6_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            case QT_Q8_0: shexp_p1_batch_v5_kernel<QT_Q8_0><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            case QT_Q3_K: shexp_p1_batch_v5_kernel<QT_Q3_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            case QT_Q2_K: shexp_p1_batch_v5_kernel<QT_Q2_K><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            case QT_Q4_0: shexp_p1_batch_v5_kernel<QT_Q4_0><<<17, 128, 0, stream>>>(Wgb, Wub, w_shexp_gate_inp, xf, xq, scratch_h_q8, bt, g_rb); break;
            default: break;
        }
        switch (qt_down) {
            case QT_Q4_K: shexp_p2_batch_v5_kernel<QT_Q4_K><<<256, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            case QT_Q6_K: shexp_p2_batch_v5_kernel<QT_Q6_K><<<512, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            case QT_Q8_0: shexp_p2_batch_v5_kernel<QT_Q8_0><<<512, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            case QT_Q3_K: shexp_p2_batch_v5_kernel<QT_Q3_K><<<256, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            case QT_Q2_K: shexp_p2_batch_v5_kernel<QT_Q2_K><<<256, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            case QT_Q4_0: shexp_p2_batch_v5_kernel<QT_Q4_0><<<512, 128, 0, stream>>>(Wdb, scratch_h_q8, ob, bt, d_rb, accumulate); break;
            default: break;
        }
    }
}

void launch_moe_single_expert_batch(
    const void* expert_ptr, QuantType exp_qtype, uint32_t exp_gate_up_bytes,
    const block_q8_1* all_x_q8, const MoeTokenBatch& tok_batch,
    block_q8_1* scratch_h_q8, float* all_moe_out, cudaStream_t stream)
{
    if (tok_batch.count <= 0) return;
    const uint8_t* ep         = (const uint8_t*)expert_ptr;
    const size_t   row_bytes  = qt_row_bytes(exp_qtype, (size_t)MOE_N_IN);
    const size_t   down_bytes = qt_row_bytes(exp_qtype, (size_t)MOE_FF_ROWS);

    switch (exp_qtype) {
        case QT_Q4_K: dispatch_moe_single_exp_batch<QT_Q4_K>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        case QT_Q3_K: dispatch_moe_single_exp_batch<QT_Q3_K>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        case QT_Q2_K: dispatch_moe_single_exp_batch<QT_Q2_K>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        case QT_Q6_K: dispatch_moe_single_exp_batch<QT_Q6_K>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        case QT_Q8_0: dispatch_moe_single_exp_batch<QT_Q8_0>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        case QT_Q4_0: dispatch_moe_single_exp_batch<QT_Q4_0>(ep, exp_gate_up_bytes, all_x_q8, tok_batch, scratch_h_q8, all_moe_out, row_bytes, down_bytes, stream); return;
        default: return;
    }
}

} // namespace orin
