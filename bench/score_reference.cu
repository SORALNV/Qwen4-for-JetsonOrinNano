// Compare Orin with the qwen4exp llama-perplexity --save-all-logits reference.
// The Qwen4 GGUF used for this benchmark has add_bos_token=false.
#include "../engine.cu"
#include <fstream>
#include <stdexcept>

using namespace orin;

// Feed fixed corpus tokens through the normal greedy decode path so different
// generated answers cannot change the work or the requested weight precision.
static void time_decode(OrinEngine& engine, const std::vector<int32_t>& ids, int window, int chunks) {
    constexpr int warmup = 8, steps = 128;
    int prefix = window / 2 + 1;
    if (prefix + warmup + steps > window) throw std::runtime_error("Decode timing needs a longer window");
    for (int chunk = 0; chunk < std::min(chunks, 4); ++chunk) {
        const int32_t* tokens = ids.data() + size_t(chunk) * window;
        engine.reset_state();
        engine.prefill_tokens(tokens, prefix, false, true);
        for (int i = 0; i < warmup; ++i) engine.forward_token(tokens[prefix + i], true, true);
        engine.cache.reset_stats();
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; ++i) engine.forward_token(tokens[prefix + warmup + i], true, true);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("window=%d steps=%d seconds=%.6f tps=%.4f misses_per_step=%.3f\n", chunk + 1, steps,
               seconds, steps / seconds, double(engine.cache.stats().total_misses) / steps);
        fflush(stdout);
    }
}

int main(int argc, char** argv) {
    bool timing = argc == 4 && std::string(argv[3]) == "--time-decode";
    if (argc != 3 && !timing) {
        fprintf(stderr, "Usage: %s MODEL_PREFIX LLAMA_LOGITS_FILE [--time-decode]\n", argv[0]);
        return 1;
    }
    try {
        std::ifstream ref(argv[2], std::ios::binary);
        ref.exceptions(std::ios::failbit | std::ios::badbit);
        char magic[8];
        int32_t shape[3];
        ref.read(magic, sizeof(magic));
        ref.read(reinterpret_cast<char*>(shape), sizeof(shape));
        const int window = shape[0], vocab = shape[1], chunks = shape[2];
        constexpr int context = 16384;
        if (memcmp(magic, "_logits_", 8) || window < 4 || window > context ||
            vocab != Q4_N_VOCAB || chunks < 1) {
            throw std::runtime_error("Incompatible Qwen4 reference header");
        }

        // Each packed reference row starts with two floats followed by one uint16 per token.
        const int row_words = 4 + ((vocab + 1) / 2) * 2;
        const int predictions = window - window / 2 - 1;
        const int64_t per_chunk = int64_t(window) * sizeof(int32_t)
                                + int64_t(predictions) * row_words * sizeof(uint16_t);
        ref.seekg(0, std::ios::end);
        if (ref.tellg() != 20 + per_chunk * chunks) {
            throw std::runtime_error("Incomplete reference or unexpected row layout");
        }
        ref.seekg(20);
        std::vector<int32_t> ids(size_t(chunks) * window);
        ref.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(ids[0]));
        for (int32_t id : ids) {
            if (id < 0 || id >= vocab) throw std::runtime_error("Token outside model vocabulary");
        }
        OrinEngine engine;
        if (!engine.init(argv[1], context, timing ? 1800 : 0, 850)) return 1;
        if (timing) {
            time_decode(engine, ids, window, chunks);
            engine.destroy();
            return 0;
        }
        std::vector<uint16_t> row(row_words);
        uint64_t unused_rng = 1;
        int64_t correct = 0, reference_correct = 0, agree = 0, scored = 0;
        double nll = 0;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            engine.reset_state();
            const int32_t* tokens = ids.data() + size_t(chunk) * window;
            const int first = window / 2;
            engine.prefill_tokens(tokens, first + 1, true, false);
            for (int pos = first; pos < window - 1; ++pos) {
                ref.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(row[0]));
                const auto begin = row.begin() + 4;
                const int reference_top = std::max_element(begin, begin + vocab) - begin;
                const int target = tokens[pos + 1];
                const int top = engine.sample_logits(0, 1, 1, unused_rng);
                nll -= engine.token_logprob(target);
                correct += top == target;
                reference_correct += reference_top == target;
                agree += top == reference_top;
                ++scored;
                if (pos + 1 < window - 1) engine.forward_token(target, true, false);
            }
            printf("chunks=%d positions=%lld ppl=%.5f top1=%lld ref_top1=%lld agree=%lld\n",
                   chunk + 1, (long long)scored, std::exp(nll / scored), (long long)correct,
                   (long long)reference_correct, (long long)agree);
            fflush(stdout);
        }
        engine.destroy();
    } catch (const std::exception& error) {
        fprintf(stderr, "Reference scoring failed: %s\n", error.what());
        return 1;
    }
}
