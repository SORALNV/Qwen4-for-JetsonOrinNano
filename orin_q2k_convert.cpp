// Fast 6-thread Q4_K -> Q2_K expert pack converter (exact ggml quantize_row_q2_K_ref)
// Usage: orin-q2k-convert <src_q4km.orin_exp> <dst_expQ2.orin_exp> <src_dense> <dst_dense>
#include "orin_types.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>

using namespace orin;

static inline int nearest_int(float fval) {
    return (int)std::lrintf(fval);
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint16_t s = (uint16_t)((x >> 16) & 0x8000u);
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t res = (m + half_bit + ((m >> shift) & 1u) - 1u) >> shift;
        return (uint16_t)(s | res);
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t round = (m + 0x00000FFFu + ((m >> 13) & 1u)) >> 13;
    if (round == 0x0400u) { round = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    return (uint16_t)(s | ((uint32_t)e << 10) | round);
}

static inline void dequant_block_q4k(const block_q4_K& blk, float y[256]) {
    uint16_t dm16[2];
    std::memcpy(dm16, &blk.dm, 4);
    float d   = fp16_to_fp32(dm16[0]);
    float min = fp16_to_fp32(dm16[1]);
    const uint8_t* q = blk.qs;
    const uint8_t* sc = blk.scales;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t d1, m1, d2, m2;
        if (is < 4) {
            d1 = sc[is] & 63; m1 = sc[is + 4] & 63;
            d2 = sc[is + 1] & 63; m2 = sc[is + 5] & 63;
        } else {
            d1 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
            m1 = (sc[is + 4] >> 4)  | ((sc[is]     >> 6) << 4);
            d2 = (sc[is + 5] & 0xF) | ((sc[is - 3] >> 6) << 4);
            m2 = (sc[is + 5] >> 4)  | ((sc[is + 1] >> 6) << 4);
        }
        float fd1 = d * d1, fm1 = min * m1;
        float fd2 = d * d2, fm2 = min * m2;
        for (int l = 0; l < 32; ++l) y[j + l]      = fd1 * (q[l] & 0xF) - fm1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = fd2 * (q[l] >> 4)  - fm2;
        q += 32;
        is += 2;
    }
}

static float make_qkx2_quants(int n, int nmax, const float* x, const float* weights,
                              uint8_t* L, float* the_min, uint8_t* Laux,
                              float rmin, float rdelta, int nstep, bool use_mad) {
    float mn = x[0], mx = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (mn > 0) mn = 0;
    if (mx == mn) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -mn;
        return 0.f;
    }
    float iscale = nmax / (mx - mn);
    float scale = 1.f / iscale;
    float best_error = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - mn));
        l = std::max(0, std::min(nmax, l));
        L[i] = (uint8_t)l;
        float diff = scale * l + mn - x[i];
        best_error += weights[i] * (use_mad ? fabsf(diff) : diff * diff);
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (mx - mn);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - mn));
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
                cur_error += weights[i] * (use_mad ? fabsf(diff) : diff * diff);
            }
            if (cur_error < best_error) {
                std::memcpy(L, Laux, n);
                best_error = cur_error;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

static void quantize_block_q2k(const float x[256], block_q2_K& y) {
    uint8_t L[256], Laux[16];
    float weights[16], mins[16], scales[16];
    const float q4scale = 15.f;
    float max_scale = 0.f, max_min = 0.f;
    for (int j = 0; j < 16; ++j) {
        for (int l = 0; l < 16; ++l) weights[l] = fabsf(x[16 * j + l]);
        scales[j] = make_qkx2_quants(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], Laux, -0.5f, 0.1f, 15, true);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min)     max_min = mins[j];
    }
    uint16_t dm16[2] = {0, 0};
    if (max_scale > 0) {
        float iscale = q4scale / max_scale;
        for (int j = 0; j < 16; ++j) y.scales[j] = (uint8_t)std::max(0, std::min(15, nearest_int(iscale * scales[j])));
        dm16[0] = fp32_to_fp16(max_scale / q4scale);
    } else {
        std::memset(y.scales, 0, 16);
    }
    if (max_min > 0) {
        float iscale = q4scale / max_min;
        for (int j = 0; j < 16; ++j) y.scales[j] |= (uint8_t)(std::max(0, std::min(15, nearest_int(iscale * mins[j]))) << 4);
        dm16[1] = fp32_to_fp16(max_min / q4scale);
    }
    std::memcpy(&y.dm, dm16, 4);
    float d0 = fp16_to_fp32(dm16[0]);
    float m0 = fp16_to_fp32(dm16[1]);
    for (int j = 0; j < 16; ++j) {
        float d = d0 * (y.scales[j] & 0xF);
        if (d <= 0.f) continue;
        float dm = m0 * (y.scales[j] >> 4);
        for (int ii = 0; ii < 16; ++ii) {
            int l = nearest_int((x[16 * j + ii] + dm) / d);
            L[16 * j + ii] = (uint8_t)std::max(0, std::min(3, l));
        }
    }
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            y.qs[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <src_q4km.orin_exp> <dst_expQ2.orin_exp> <src_dense> <dst_dense>\n", argv[0]);
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();

    // 1. Copy & patch .orin_dense header
    {
        int sfd = open(argv[3], O_RDONLY);
        int dfd = open(argv[4], O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (sfd < 0 || dfd < 0) { perror("open dense"); return 1; }
        std::vector<uint8_t> buf(4 * 1024 * 1024);
        bool first = true;
        while (true) {
            ssize_t r = read(sfd, buf.data(), buf.size());
            if (r < 0) { perror("read dense"); return 1; }
            if (r == 0) break;
            if (first) {
                OrinDenseHeader* h = (OrinDenseHeader*)buf.data();
                h->exp_qtype         = (uint32_t)QT_Q2_K;
                h->exp_gate_up_bytes = 1024u * 8u * 84u;   // 688128
                h->exp_stride_bytes  = 1032192u;           // 688128 + 344064 (4KB exact!)
                first = false;
            }
            ssize_t off = 0;
            while (off < r) {
                ssize_t w = write(dfd, buf.data() + off, (size_t)(r - off));
                if (w <= 0) { perror("write dense"); return 1; }
                off += w;
            }
        }
        close(sfd); close(dfd);
        printf("[expQ2] Patched %s -> %s\n", argv[3], argv[4]);
    }

    // 2. Convert 10,240 experts from Q4_K (1,769,472 B/exp) -> Q2_K (1,032,192 B/exp)
    // Each expert has 1024*8 + 2048*2 = 12,288 super-blocks of 256 weights (exact contiguous Q4_K blocks!)
    constexpr int TOTAL_EXP = 40 * 256; // 10,240
    constexpr size_t SRC_STRIDE = 1769472;
    constexpr size_t DST_STRIDE = 1032192;
    constexpr int BLKS_PER_EXP  = 1024 * 8 + 2048 * 2; // 12,288

    int in_fd  = open(argv[1], O_RDONLY);
    int out_fd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (in_fd < 0 || out_fd < 0) { perror("open exp"); return 1; }
    if (ftruncate(out_fd, (off_t)((uint64_t)TOTAL_EXP * DST_STRIDE)) != 0) { perror("ftruncate"); return 1; }

    int n_threads = std::max(1, (int)std::thread::hardware_concurrency());
    printf("[expQ2] Converting %d experts (%d blocks/exp) with %d threads...\n", TOTAL_EXP, BLKS_PER_EXP, n_threads);
    fflush(stdout);

    std::atomic<int> next_exp{0};
    std::atomic<int> done_exp{0};
    auto worker = [&]() {
        std::vector<uint8_t> src_buf(SRC_STRIDE);
        std::vector<uint8_t> dst_buf(DST_STRIDE);
        float tmp[256];
        while (true) {
            int e = next_exp.fetch_add(1);
            if (e >= TOTAL_EXP) break;
            if (pread(in_fd, src_buf.data(), SRC_STRIDE, (off_t)((uint64_t)e * SRC_STRIDE)) != (ssize_t)SRC_STRIDE) {
                fprintf(stderr, "pread failed at expert %d\n", e);
                exit(1);
            }
            const block_q4_K* sb = (const block_q4_K*)src_buf.data();
            block_q2_K*       db = (block_q2_K*)dst_buf.data();
            for (int b = 0; b < BLKS_PER_EXP; ++b) {
                dequant_block_q4k(sb[b], tmp);
                quantize_block_q2k(tmp, db[b]);
            }
            if (pwrite(out_fd, dst_buf.data(), DST_STRIDE, (off_t)((uint64_t)e * DST_STRIDE)) != (ssize_t)DST_STRIDE) {
                fprintf(stderr, "pwrite failed at expert %d\n", e);
                exit(1);
            }
            int d = done_exp.fetch_add(1) + 1;
            if (d % 1024 == 0 || d == TOTAL_EXP) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  %d / %d (%.1f%%) in %.1fs\n", d, TOTAL_EXP, 100.0 * d / TOTAL_EXP, sec);
                fflush(stdout);
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker);
    for (auto& th : ts) th.join();
    close(in_fd); close(out_fd);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[expQ2] DONE in %.1f s -> %s (%.2f GiB)\n", sec, argv[2], (double)TOTAL_EXP * DST_STRIDE / (1024.0*1024.0*1024.0));
    return 0;
}
