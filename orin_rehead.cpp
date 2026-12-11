// orin-rehead: requantize the Q6_K output head inside an existing .orin_dense
// to Q4_K, rewriting the dense arena (rows compacted, later offsets shifted).
//
//   orin-rehead <in.orin_dense> <out_prefix> [--q4k]
//
// Produces <out_prefix>.orin_dense. The .orin_exp must be linked/copied
// separately (the tool never touches it). Only the head section changes;
// every other byte of the dense arena and the vocab section is copied
// verbatim.
#include "orin_types.hpp"
#include "orin_q6toq4.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

using namespace orin;

static void die(const char* msg) { fprintf(stderr, "orin-rehead: %s\n", msg); exit(1); }

static void pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) die("short read");
        done += (size_t)r;
    }
}

static void write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w <= 0) die("write failed");
        done += (size_t)w;
    }
}

static void copy_range(int in_fd, int out_fd, uint64_t src, uint64_t n) {
    std::vector<uint8_t> buf(1 << 22);
    while (n > 0) {
        size_t chunk = n < buf.size() ? (size_t)n : buf.size();
        pread_exact(in_fd, buf.data(), chunk, src);
        write_exact(out_fd, buf.data(), chunk);
        src += chunk;
        n -= chunk;
    }
}

static void shift_ref(WeightRef& r, uint64_t head_off, int64_t delta) {
    if (r.offset > head_off && r.nbytes > 0) r.offset = (uint64_t)((int64_t)r.offset - delta);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.orin_dense> <out_prefix>\n", argv[0]);
        return 1;
    }
    std::string in_path = argv[1];
    std::string out_path = std::string(argv[2]) + ".orin_dense";

    int in_fd = open(in_path.c_str(), O_RDONLY);
    if (in_fd < 0) die("cannot open input dense");

    OrinDenseHeader hdr{};
    if (sizeof(hdr) != 44952) die("unexpected header size (struct mismatch)");
    pread_exact(in_fd, &hdr, sizeof(hdr), 0);

    WeightRef& ow = hdr.output_weight;
    if (ow.qtype != QT_Q6_K) die("output head is not Q6_K");
    const uint64_t rows = ow.rows;
    const uint64_t cols = ow.cols;
    const uint64_t k_blocks = cols / 256;
    if (k_blocks * 256 != cols || rows == 0) die("bad head shape");
    const uint64_t src_rb = 210 * k_blocks;
    const uint64_t dst_rb = 144 * k_blocks;
    const uint64_t src_nbytes = rows * src_rb;
    if (ow.nbytes != src_nbytes) die("head nbytes mismatch");

    const int64_t delta = (int64_t)(src_nbytes - rows * dst_rb);
    printf("Head: %llu rows x %llu cols, Q6_K %llu B -> Q4_K %llu B (delta %lld bytes)\n",
           (unsigned long long)rows, (unsigned long long)cols,
           (unsigned long long)src_nbytes, (unsigned long long)(rows * dst_rb),
           (long long)delta);

    const uint64_t head_off = ow.offset;   // arena-relative
    const uint64_t arena0 = hdr.dense_data_offset;

    // Patch header: head type/size + shift every ref placed after the head.
    ow.qtype = QT_Q4_K;
    ow.nbytes = rows * dst_rb;
    auto shift_layer = [&](LayerWeightsHeader& L) {
        shift_ref(L.hc_attn_norm, head_off, delta);
        shift_ref(L.hc_attn_down_inject, head_off, delta);
        shift_ref(L.hc_attn_up, head_off, delta);
        shift_ref(L.hc_ffn_norm, head_off, delta);
        shift_ref(L.hc_ffn_down_inject, head_off, delta);
        shift_ref(L.hc_ffn_up, head_off, delta);
        shift_ref(L.wqkv_z, head_off, delta);
        shift_ref(L.ssm_beta_alpha, head_off, delta);
        shift_ref(L.ssm_conv1d, head_off, delta);
        shift_ref(L.ssm_dt, head_off, delta);
        shift_ref(L.ssm_a, head_off, delta);
        shift_ref(L.ssm_norm, head_off, delta);
        shift_ref(L.ssm_out, head_off, delta);
        shift_ref(L.wq, head_off, delta);
        shift_ref(L.wk, head_off, delta);
        shift_ref(L.wv, head_off, delta);
        shift_ref(L.wo, head_off, delta);
        shift_ref(L.attn_q_norm, head_off, delta);
        shift_ref(L.attn_k_norm, head_off, delta);
        shift_ref(L.idx_q_proj, head_off, delta);
        shift_ref(L.idx_k_proj, head_off, delta);
        shift_ref(L.idx_q_norm, head_off, delta);
        shift_ref(L.idx_k_norm, head_off, delta);
        shift_ref(L.ple_key, head_off, delta);
        shift_ref(L.ple_value, head_off, delta);
        shift_ref(L.ple_norm_key, head_off, delta);
        shift_ref(L.ple_norm_query, head_off, delta);
        shift_ref(L.ple_norm_conv, head_off, delta);
        shift_ref(L.ple_conv1d, head_off, delta);
        shift_ref(L.ffn_gate_inp, head_off, delta);
        shift_ref(L.ffn_gate_inp_shexp, head_off, delta);
        shift_ref(L.ffn_gate_shexp, head_off, delta);
        shift_ref(L.ffn_up_shexp, head_off, delta);
        shift_ref(L.ffn_down_shexp, head_off, delta);
    };
    for (int il = 0; il < (int)Q4_N_LAYERS; ++il) shift_layer(hdr.layers[il]);
    if (hdr.vocab_offset > arena0 + head_off + src_nbytes)
        hdr.vocab_offset = (uint64_t)((int64_t)hdr.vocab_offset - delta);
    hdr.dense_data_bytes = (uint64_t)((int64_t)hdr.dense_data_bytes - delta);

    int out_fd = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) die("cannot open output dense");

    // Header + alignment padding up to the arena
    write_exact(out_fd, &hdr, sizeof(hdr));
    const uint64_t pad = arena0 - sizeof(hdr);
    if (pad > 0) {
        std::vector<uint8_t> zeros(pad, 0);
        write_exact(out_fd, zeros.data(), pad);
    }

    // Arena before the head
    copy_range(in_fd, out_fd, arena0, head_off);

    // Requantized head, streamed row-block-wise
    {
        const uint64_t rows_per_chunk = 4096;
        std::vector<uint8_t> src_chunk(src_rb * rows_per_chunk);
        std::vector<uint8_t> dst_chunk(dst_rb * rows_per_chunk);
        std::vector<float>  xf((size_t)k_blocks * 256);
        printf("Requantizing %llu head rows...\n", (unsigned long long)rows);
        for (uint64_t r0 = 0; r0 < rows; r0 += rows_per_chunk) {
            uint64_t nr = rows - r0 < rows_per_chunk ? rows - r0 : rows_per_chunk;
            pread_exact(in_fd, src_chunk.data(), (size_t)(src_rb * nr), arena0 + head_off + r0 * src_rb);
            for (uint64_t r = 0; r < nr; ++r) {
                const uint8_t* srow = src_chunk.data() + r * src_rb;
                uint8_t* drow = dst_chunk.data() + r * dst_rb;
                for (uint64_t b = 0; b < k_blocks; ++b)
                    q6k_dequant_block(srow + 210 * b, xf.data() + 256 * b);
                for (uint64_t b = 0; b < k_blocks; ++b)
                    q4k_quant_block(xf.data() + 256 * b, drow + 144 * b);
            }
            write_exact(out_fd, dst_chunk.data(), (size_t)(dst_rb * nr));
        }
    }

    // Everything after the head (arena tail + any padding + vocab) to
    // end-of-file shifts down uniformly by delta.
    {
        off_t end = lseek(in_fd, 0, SEEK_END);
        uint64_t tail = arena0 + head_off + src_nbytes;
        if ((uint64_t)end > tail)
            copy_range(in_fd, out_fd, tail, (uint64_t)end - tail);
    }

    close(in_fd);
    if (close(out_fd) != 0) die("close failed");
    printf("Wrote %s\n", out_path.c_str());
    return 0;
}
