// Compare Orin with the qwen4exp llama-perplexity --save-all-logits reference.
// The Qwen4 GGUF used for this benchmark has add_bos_token=false.
#include "../engine.cu"
#include <charconv>
#include "reference.hpp"

using namespace orin;
using namespace reference;
static_assert(Q4_N_VOCAB == vocab);

// Feed fixed corpus tokens through the normal greedy decode path so different
// generated answers cannot change the work or the requested weight precision.
static void time_decode(OrinEngine& engine, const Input& ref) {
    const int prefix = ref.decode_prefix();
    for (int chunk = 0; chunk < std::min(ref.chunks, timing_windows); ++chunk) {
        const int32_t* tokens = ref.ids.data() + size_t(chunk) * ref.window;
        engine.reset_state();
        auto pp_start = std::chrono::steady_clock::now();
        engine.prefill_tokens(tokens, prefix, false, true);
        double pp = std::chrono::duration<double>(std::chrono::steady_clock::now() - pp_start).count();
        for (int i = 0; i < warmup; ++i) engine.forward_token(tokens[prefix + i], true, true);
        engine.cache.reset_stats();
        StepProfile profile{};
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; ++i)
            engine.forward_token(tokens[prefix + warmup + i], true, true, nullptr, &profile);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("window=%d steps=%d seconds=%.6f tps=%.4f prefill=%d prefill_seconds=%.6f "
               "misses_per_step=%.3f router_ms=%.4f io_ms=%.4f head_ms=%.4f\n", chunk + 1, steps,
               seconds, steps / seconds, prefix, pp, double(engine.cache.stats().total_misses) / steps,
               profile.router_wait_ms / steps, profile.io_wait_ms / steps, profile.head_ms / steps);
        fflush(stdout);
    }
}

int main(int argc, char** argv) {
    bool timing = false;
    int slots = -1;
    auto usage = [&] {
        fprintf(stderr, "Usage: %s MODEL_PREFIX LLAMA_LOGITS_FILE [--time-decode] [--slots N]\n", argv[0]);
        return 1;
    };
    if (argc < 3) return usage();
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--time-decode") {
            timing = true;
        } else if (std::string(argv[i]) == "--slots" && i + 1 < argc) {
            const char* arg = argv[++i];
            const char* end = arg + strlen(arg);
            auto result = std::from_chars(arg, end, slots);
            if (result.ec != std::errc() || result.ptr != end || slots < 32 ||
                slots > Q4_N_LAYERS * Q4_N_EXPERT) return usage();
        } else {
            return usage();
        }
    }
    if (slots < 0) slots = timing ? 1800 : 0;
    try {
        Input ref(argv[2]);
        const int window = ref.window;
        OrinEngine engine;
        if (!engine.init(argv[1], context, slots, 850)) return 1;
        if (slots && engine.cache.num_slots() != slots) {
            engine.destroy();
            throw std::runtime_error("Could not allocate the requested expert slots");
        }
        if (timing) {
            time_decode(engine, ref);
            engine.destroy();
            return 0;
        }
        std::vector<uint16_t> row(Input::row_words);
        uint64_t unused_rng = 1;
        int64_t correct = 0, reference_correct = 0, agree = 0, scored = 0;
        double nll = 0;
        for (int chunk = 0; chunk < ref.chunks; ++chunk) {
            engine.reset_state();
            const int32_t* tokens = ref.ids.data() + size_t(chunk) * window;
            const int first = window / 2;
            engine.prefill_tokens(tokens, first + 1, true, false);
            for (int pos = first; pos < window - 1; ++pos) {
                ref.file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(row[0]));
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
