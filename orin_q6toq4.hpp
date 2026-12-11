// orin_q6toq4.hpp — exact ggml Q6_K -> Q4_K block requantization (shared by
// orin-pack --head-q4k and orin-rehead).
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

inline uint16_t q6to4_load_u16(const uint8_t* p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}

inline float q6to4_fp16_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &x, 4); return f;
}

inline uint16_t q6to4_float_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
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

// ============================================================================
// --head-q4k: requantize the Q6_K output head to Q4_K during packing.
// Exact ports of ggml's dequantize_row_q6_K / quantize_row_q4_K_impl so the
// packed rows match what the GPU kernels dequantize.
// ============================================================================
inline int q4k_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

inline void q4k_get_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

inline float q4k_make_qkx3_quants(int n, int nmax, const float* x, const float* weights,
                                  uint8_t* L, float* the_min, uint8_t* Laux,
                                  float rmin, float rdelta, int nstep, bool use_mad) {
    float mn = x[0];
    float mx = x[0];
    float sum_w = weights ? weights[0] : x[0] * x[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        float w = weights ? weights[i] : x[i] * x[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (mn > 0) mn = 0;
    if (mx <= mn) {
        memset(L, 0, n);
        *the_min = -mn;
        return 0.f;
    }
    float iscale = nmax / (mx - mn);
    float scale = 1 / iscale;
    float best_mad = 0;
    for (int i = 0; i < n; ++i) {
        int l = q4k_nearest_int(iscale * (x[i] - mn));
        l = std::max(0, std::min(nmax, l));
        L[i] = (uint8_t)l;
        float diff = scale * L[i] + mn - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights ? weights[i] : x[i] * x[i];
        best_mad += w * diff;
    }
    if (nstep < 1) {
        *the_min = -mn;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (mx - mn);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            const float v = iscale * (x[i] - mn);
            const int l = v > 0 ? q4k_nearest_int(std::min(v, (float)nmax)) : 0;
            Laux[i] = (uint8_t)l;
            float w = weights ? weights[i] : x[i] * x[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights ? weights[i] : x[i] * x[i];
                mad += w * diff;
            }
            if (mad < best_mad) {
                memcpy(L, Laux, n);
                best_mad = mad;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

inline float q4k_make_qp_quants(int n, int nmax, const float* x, uint8_t* L, const float* quant_weights) {
    float mx = 0;
    for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    if (mx < 1e-15f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = nmax / mx;
    for (int i = 0; i < n; ++i) L[i] = (uint8_t)q4k_nearest_int(iscale * x[i]);
    float scale = 1 / iscale;
    float best_mse = 0;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale * L[i];
        float w = quant_weights[i];
        best_mse += w * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f * is + nmax) / mx;
        float scale_is = 1 / iscale_is;
        float mse = 0;
        for (int i = 0; i < n; ++i) {
            int l = q4k_nearest_int(iscale_is * x[i]);
            l = std::min(nmax, l);
            float diff = x[i] - scale_is * l;
            float w = quant_weights[i];
            mse += w * diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = q4k_nearest_int(iscale * x[i]);
        l = std::min(nmax, l);
        L[i] = (uint8_t)l;
        float w = quant_weights[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = quant_weights[i];
            float slx = sumlx - w * x[i] * L[i];
            float sl2 = suml2 - w * L[i] * L[i];
            if (slx > 0 && sl2 > 0) {
                int new_l = q4k_nearest_int(x[i] * sl2 / slx);
                new_l = std::min(nmax, new_l);
                if (new_l != L[i]) {
                    slx += w * x[i] * new_l;
                    sl2 += w * new_l * new_l;
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

// Exact port of ggml's make_qkx2_quants (used by quantize_row_q4_K_ref, the
// no-imatrix path llama-quantize takes for plain Q4_K).
inline float q4k_make_qkx2_quants(int n, int nmax, const float* x, const float* weights,
                                  uint8_t* L, float* the_min, uint8_t* Laux,
                                  float rmin, float rdelta, int nstep, bool use_mad) {
    float mn = x[0];
    float mx = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (mn > 0) mn = 0;
    if (mx == mn) {
        memset(L, 0, n);
        *the_min = -mn;
        return 0.f;
    }
    float iscale = nmax / (mx - mn);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = q4k_nearest_int(iscale * (x[i] - mn));
        l = std::max(0, std::min(nmax, l));
        L[i] = (uint8_t)l;
        float diff = scale * L[i] + mn - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    if (nstep < 1) {
        *the_min = -mn;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (mx - mn);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = q4k_nearest_int(iscale * (x[i] - mn));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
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
                memcpy(L, Laux, n);
                best_error = cur_error;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

// Exact ggml dequantize_row_q6_K for one 256-element block (210 bytes).
inline void q6k_dequant_block(const uint8_t* blk, float y[256]) {
    const float d = q6to4_fp16_to_float(q6to4_load_u16(blk + 208));
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = (const int8_t*)(blk + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l + 0]  = d * sc[is + 0] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64; qh += 32; sc += 8;
    }
}

// Exact ggml quantize_row_q4_K_ref for one 256-element block -> 144 bytes.
// Block layout (ggml block_q4_K): d fp16 @0, dmin fp16 @2, scales[12] @4, qs[128] @16.
inline void q4k_quant_block(const float x[256], uint8_t out[144]) {
    uint8_t L[256];
    uint8_t Laux[32];
    float weights[32];
    float mins[8], scales[8];

    memset(out, 0, 144);

    float max_scale = 0;
    float max_min = 0;
    for (int j = 0; j < 8; ++j) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32);
        for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32 * j + l]);
        scales[j] = q4k_make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j,
                                         &mins[j], Laux, -1.f, 0.1f, 20, false);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    float inv_min   = max_min   > 0 ? 63.f / max_min   : 0.f;
    for (int j = 0; j < 8; ++j) {
        int ls = q4k_nearest_int(inv_scale * scales[j]);
        int lm = q4k_nearest_int(inv_min * mins[j]);
        ls = std::min(63, ls);
        lm = std::min(63, lm);
        if (j < 4) {
            out[4 + j] = (uint8_t)ls;
            out[4 + j + 4] = (uint8_t)lm;
        } else {
            out[4 + j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
            out[4 + j - 4] |= (uint8_t)((ls >> 4) << 6);
            out[4 + j - 0] |= (uint8_t)((lm >> 4) << 6);
        }
    }
    uint16_t d_h = q6to4_float_to_fp16(max_scale / 63.f);
    uint16_t m_h = q6to4_float_to_fp16(max_min / 63.f);
    memcpy(out + 0, &d_h, 2);
    memcpy(out + 2, &m_h, 2);

    for (int j = 0; j < 8; ++j) {
        uint8_t sc, m;
        q4k_get_scale_min(j, out + 4, &sc, &m);
        const float d = q6to4_fp16_to_float(q6to4_load_u16(out + 0)) * sc;
        if (d == 0) continue;
        const float dm = q6to4_fp16_to_float(q6to4_load_u16(out + 2)) * m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = q4k_nearest_int((x[32 * j + ii] + dm) / d);
            l = std::max(0, std::min(15, l));
            L[32 * j + ii] = (uint8_t)l;
        }
    }
    uint8_t* q = out + 16;
    for (int j = 0; j < 256; j += 64) {
        for (int l = 0; l < 32; ++l) q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
        q += 32;
    }
}

