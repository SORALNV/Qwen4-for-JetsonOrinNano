// A client of stock llama.cpp 1.1.1. Keep the allocated context at 16K even
// when evaluating separate 512-token excerpts, and time the same forced IDs
// as score-reference. No model implementation or llama.cpp changes here.
#include "common.h"
#include "reference.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <string>

namespace {
using namespace reference;
constexpr int window = 512, chunks = 8, first = window / 2;
static_assert(sizeof(llama_token) == sizeof(int32_t));
using Clock = std::chrono::steady_clock;

void evaluate(llama_context * ctx, common_batch & batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("llama_process failed");
    }
    llama_synchronize(ctx);
}

void time_decode(llama_context * ctx, const Input & ref) {
    const int prefix = ref.decode_prefix();
    common_batch batch(ctx);
    llama_sampler_ptr greedy(llama_sampler_init_greedy());
    for (int chunk = 0; chunk < std::min(timing_windows, ref.chunks); ++chunk) {
        const auto * tokens = ref.ids.data() + size_t(chunk) * ref.window;
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        auto start = Clock::now();
        batch.clear();
        for (int i = 0; i < prefix; ++i) batch.add(tokens[i], i, 0, false);
        evaluate(ctx, batch);
        double pp = std::chrono::duration<double>(Clock::now() - start).count();
        for (int i = 0; i < warmup + steps; ++i) {
            if (i == warmup) start = Clock::now();
            batch.clear();
            batch.add(tokens[prefix + i], prefix + i, 0, true);
            evaluate(ctx, batch);
            llama_sampler_sample(greedy.get(), ctx, -1);  // Compute greedy, then force the next corpus ID.
        }
        double sec = std::chrono::duration<double>(Clock::now() - start).count();
        printf("window=%d steps=%d seconds=%.6f tps=%.4f prefill=%d prefill_seconds=%.6f\n",
               chunk + 1, steps, sec, steps / sec, prefix, pp);
        fflush(stdout);
    }
}

// Same _logits_ layout as llama-perplexity --save-all-logits. Actual NLL
// uses uncompressed logits. Only the reference greedy IDs use packed rows.
void score(llama_context * ctx, const llama_tokens & ids, const char * path) {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    const int32_t shape[] = {window, vocab, chunks};
    file.write("_logits_", 8);
    file.write(reinterpret_cast<const char *>(shape), sizeof(shape));
    file.write(reinterpret_cast<const char *>(ids.data()), chunks * window * sizeof(llama_token));
    std::vector<uint16_t> packed(vocab);
    double nll = 0;
    int count = 0, correct = 0;
    common_batch batch(ctx);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const auto * tokens = ids.data() + chunk * window;
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int start = 0; start < window; start += 128) {
            batch.clear();
            for (int pos = start; pos < start + 128; ++pos)
                batch.add(tokens[pos], pos, 0, pos >= first);
            evaluate(ctx, batch);
            if (start < first) continue;
            for (int pos = start; pos < std::min(start + 128, window - 1); ++pos) {
                const float * row = llama_get_logits_ith(ctx, pos - start);
                if (!row) throw std::runtime_error("missing reference logits");
                const auto range = std::minmax_element(row, row + vocab);
                const float high = *range.second, low = std::max(*range.first, high - 16.f);
                double z = 0;
                for (int j = 0; j < vocab; ++j) z += std::exp(row[j] - high);
                if (!std::isfinite(z)) throw std::runtime_error("non-finite reference logits");
                const float log_z = std::log(z);
                const float scale = (high - low) / 65535.f;
                const float inv = scale ? 1 / scale : 0;
                for (int j = 0; j < vocab; ++j)
                    packed[j] = std::nearbyint(std::max(0.f, row[j] - low) * inv);
                const float header[] = {scale, low - high - log_z};
                file.write(reinterpret_cast<const char *>(header), sizeof(header));
                file.write(reinterpret_cast<const char *>(packed.data()), vocab * sizeof(uint16_t));
                const int target = tokens[pos + 1];
                nll += high + log_z - row[target];
                correct += std::max_element(packed.begin(), packed.end()) - packed.begin() == target;
                ++count;
            }
        }
        printf("chunks=%d positions=%d ppl=%.5f top1=%d\n", chunk + 1, count, std::exp(nll / count), correct);
        fflush(stdout);
    }
    file.close();
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s Q4_K_M.gguf {CORPUS OUTPUT.bin | REFERENCE.bin --time-decode}\n", argv[0]);
        return 1;
    }
    try {
        const bool timing = std::string(argv[3]) == "--time-decode";
        llama_backend_init();
        if (!llama_supports_gpu_offload()) throw std::runtime_error("GPU backend unavailable");
        const llama_model_tensor_buft_override cpu_moe[] = {llm_ffn_exps_cpu_override(), {}};
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.tensor_buft_overrides = cpu_moe;
        llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != vocab)
            throw std::runtime_error("expected a Qwen4-35B model");
        if (llama_vocab_get_add_bos(llama_model_get_vocab(model.get())))
            throw std::runtime_error("expected a Qwen4 GGUF without automatic BOS");
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_seq_max = 1;
        cp.n_batch = cp.n_ubatch = timing ? 512 : 128;
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx || llama_n_ctx_seq(ctx.get()) != context) throw std::runtime_error("expected 16K context");
        if (timing) {
            time_decode(ctx.get(), Input(argv[2]));
        } else {
            std::ifstream corpus(argv[2], std::ios::binary);
            if (!corpus) throw std::runtime_error("could not open corpus");
            std::string text((std::istreambuf_iterator<char>(corpus)), {});
            const auto ids = common_tokenize(ctx.get(), text, true);
            if (ids.size() < chunks * window) throw std::runtime_error("corpus too short");
            score(ctx.get(), ids, argv[3]);
        }
        ctx.reset();
        model.reset();
        llama_backend_free();
    } catch (const std::exception & e) {
        fprintf(stderr, "llama-reference: %s\n", e.what());
        return 1;
    }
}
