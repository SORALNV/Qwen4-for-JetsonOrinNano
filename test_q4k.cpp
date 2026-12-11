// test_q4k.cpp — verify orin_q6toq4.hpp against verbatim ggml reference code.
// Reference functions below are copied verbatim from
// src/llama.cpp-qwen4/ggml/src/ggml-quants.c (QK_K = 256).
#include "orin_q6toq4.hpp"

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cmath>

#define QK_K 256

#ifndef MAX
#define MAX(a,b) ((a) > (b) ? (a) : (b))
#endif
#ifndef MIN
#define MIN(a,b) ((a) < (b) ? (a) : (b))
#endif

// ---- verbatim ggml types ----
typedef uint16_t ggml_fp16_t;
typedef struct { ggml_fp16_t d; ggml_fp16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; ggml_fp16_t d; } block_q6_K;

// ---- verbatim ggml helpers (ggml-quants.c) ----
static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}
#define GGML_FP16_TO_FP32(x) q6to4_fp16_to_float(x)
#define GGML_FP32_TO_FP16(x) q6to4_float_to_fp16(x)

// verbatim make_qkx2_quants
static float make_qkx2_quants(int n, int nmax, const float * x, const float * weights,
        uint8_t * L, float * the_min, uint8_t * Laux,
        float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax/(max - min);
    float scale = 1/iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale*(x[i] - min));
        L[i] = MAX(0, MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta*is + nmax)/(max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale*(x[i] - min));
            l = MAX(0, MIN(nmax, l));
            Laux[i] = l;
            float w = weights[i];
            sum_l += w*l;
            sum_l2 += w*l*l;
            sum_xl += w*l*x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l)/D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl)/D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights[i];
                cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) {
                    L[i] = Laux[i];
                }
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

// verbatim quantize_row_q4_K_ref
static void quantize_row_q4_K_ref(const float * x, block_q4_K * y, int64_t k) {
    const int nb = k / QK_K;
    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K/32];
    float   scales[QK_K/32];
    for (int i = 0; i < nb; i++) {
        float max_scale = 0;
        float max_min = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32*j + l] * x[32*j + l];
            float av_x = sqrtf(sum_x2/32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32*j + l]);
            scales[j] = make_qkx2_quants(32, 15, x + 32*j, weights, L + 32*j, &mins[j], Laux, -1.f, 0.1f, 20, false);
            float scale = scales[j];
            if (scale > max_scale) {
                max_scale = scale;
            }
            float min = mins[j];
            if (min > max_min) {
                max_min = min;
            }
        }
        float inv_scale = max_scale > 0 ? 63.f/max_scale : 0.f;
        float inv_min   = max_min   > 0 ? 63.f/max_min   : 0.f;
        for (int j = 0; j < QK_K/32; ++j) {
            uint8_t ls = nearest_int(inv_scale*scales[j]);
            uint8_t lm = nearest_int(inv_min*mins[j]);
            ls = MIN(63, ls);
            lm = MIN(63, lm);
            if (j < 4) {
                y[i].scales[j] = ls;
                y[i].scales[j+4] = lm;
            } else {
                y[i].scales[j+4] = (ls & 0xF) | ((lm & 0xF) << 4);
                y[i].scales[j-4] |= ((ls >> 4) << 6);
                y[i].scales[j-0] |= ((lm >> 4) << 6);
            }
        }
        y[i].d = GGML_FP32_TO_FP16(max_scale/63.f);
        y[i].dmin = GGML_FP32_TO_FP16(max_min/63.f);
        uint8_t sc, m;
        for (int j = 0; j < QK_K/32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = GGML_FP16_TO_FP32(y[i].d) * sc;
            if (!d) continue;
            const float dm = GGML_FP16_TO_FP32(y[i].dmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32*j + ii] + dm)/d);
                l = MAX(0, MIN(15, l));
                L[32*j + ii] = l;
            }
        }
        uint8_t * q = y[i].qs;
        for (int j = 0; j < QK_K; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = L[j + l] | (L[j + l + 32] << 4);
            q += 32;
        }
        x += QK_K;
    }
}

// verbatim dequantize_row_q6_K
static void dequantize_row_q6_K(const block_q6_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// xorshift32 PRNG for deterministic inputs
static uint32_t xs = 0x12345678u;
static uint32_t xrnd() { xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5; return xs; }

int main() {
    const int NROWS = 512;
    int rows_with_diff = 0;
    float worst_rel = 0;
    for (int row = 0; row < NROWS; ++row) {
        float x[256];
        for (int i = 0; i < 256; ++i) {
            // mixture: gaussian-ish + occasional big spikes + exact zeros
            float a = (int)(xrnd() % 2001) - 1000;      // -1000..1000
            float b = (int)(xrnd() % 2001);
            float v = (a / 1000.f) * (b / 1000.f) * 0.05f;
            if ((xrnd() & 63) == 0) v *= 37.f;
            if ((xrnd() & 31) == 0) v = 0.f;
            x[i] = v;
        }
        block_q4_K ref{};
        uint8_t mine[144];
        quantize_row_q4_K_ref(x, &ref, 256);
        q4k_quant_block(x, mine);
        int bd = 0;
        for (int i = 0; i < 144; ++i) if (((uint8_t*)&ref)[i] != mine[i]) ++bd;
        if (bd) ++rows_with_diff;
        if (bd > 0) {
            // fall back to numeric comparison of dequantized outputs
            float yr[256], ym[256];
            {
                const uint8_t * q = ref.qs;
                const float d = GGML_FP16_TO_FP32(ref.d);
                const float mn = GGML_FP16_TO_FP32(ref.dmin);
                int is = 0; uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, ref.scales, &sc, &m);
                    float d1 = d*sc, m1 = mn*m;
                    get_scale_min_k4(is + 1, ref.scales, &sc, &m);
                    float d2 = d*sc, m2 = mn*m;
                    for (int l = 0; l < 32; ++l) yr[j + l] = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) yr[j + l + 32] = d2 * (q[l] >> 4) - m2;
                    q += 32; is += 2;
                }
            }
            {
                const uint8_t * q = mine + 16;
                const float dd = q6to4_fp16_to_float(q6to4_load_u16(mine + 0));
                const float mn = q6to4_fp16_to_float(q6to4_load_u16(mine + 2));
                int is = 0; uint8_t sc, m;
                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, mine + 4, &sc, &m);
                    float d1 = dd*sc, m1 = mn*m;
                    get_scale_min_k4(is + 1, mine + 4, &sc, &m);
                    float d2 = dd*sc, m2 = mn*m;
                    for (int l = 0; l < 32; ++l) ym[j + l] = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) ym[j + l + 32] = d2 * (q[l] >> 4) - m2;
                    q += 32; is += 2;
                }
            }
            float num = 0, den = 0;
            for (int i = 0; i < 256; ++i) { float df = yr[i] - ym[i]; num += df*df; den += yr[i]*yr[i]; }
            float rel = sqrtf(num / (den + 1e-30f));
            if (rel > worst_rel) worst_rel = rel;
            if (rel > 1e-3f)
                printf("row %d: %d byte diffs, rel RMS err %.3e\n", row, bd, rel);
        }
    }
    printf("q4_K quant: %d/%d blocks byte-identical, worst numeric rel err %.3e\n",
           NROWS - rows_with_diff, NROWS, worst_rel);

    // q6_K dequant cross-check on synthetic blocks built like real quantized data
    int q6_bad = 0;
    for (int t = 0; t < 256; ++t) {
        block_q6_K b{};
        for (int i = 0; i < 128; ++i) b.ql[i] = (uint8_t)xrnd();
        for (int i = 0; i < 64; ++i)  b.qh[i] = (uint8_t)xrnd();
        for (int i = 0; i < 16; ++i)  b.scales[i] = (int8_t)(xrnd() & 0xFF);
        b.d = GGML_FP32_TO_FP16((float)(xrnd() % 100) / 1000.f * 8.f);
        float yr[256], ym[256];
        dequantize_row_q6_K(&b, yr, 256);
        q6k_dequant_block((const uint8_t*)&b, ym);
        for (int i = 0; i < 256; ++i) if (yr[i] != ym[i]) { ++q6_bad; break; }
    }
    printf("q6_K dequant: %d/256 blocks mismatched\n", q6_bad);
    return (rows_with_diff > 0 && worst_rel > 1e-3f) || q6_bad;
}
