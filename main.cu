// Standalone Jetson Orin Nano Super Specialized Qwen4-35B-A3B Inference CLI
#include "engine.cu"
#include <sys/resource.h>
#include <sstream>

using namespace orin;

static std::vector<int32_t> parse_csv_tokens(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(atoi(item.c_str()));
    }
    return out;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_prefix;
    std::string prompt = "日本の首都は";
    std::string raw_tokens_csv;
    std::string dump_ref_path;
    int   n_gen       = 64;
    int   max_ctx     = 16384;
    int   max_slots   = 0;     // 0 = auto from MemAvailable - reserve_mb
    int   reserve_mb  = 550;   // safe OS reserve on 7.4 GiB Jetson Orin Nano
    float temp        = 0.0f;
    int   top_k       = 20;
    float top_p       = 0.95f;
    bool  ignore_eos  = false;
    bool  profile     = false;
    bool  quiet       = false;
    bool  use_graphs  = true;
    bool  use_batch   = true;
    int   prefetch_k  = 0;     // 0=off, 1..2=pre-attention speculative prefetch
    int   repeat_runs = 1;
    std::string ppl_path;
    int   ppl_tokens = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_prefix = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) raw_tokens_csv = argv[++i];
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (a == "--slots" && i + 1 < argc) max_slots = atoi(argv[++i]);
        else if (a == "--reserve-mb" && i + 1 < argc) reserve_mb = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--profile") profile = true;
        else if (a == "--quiet") quiet = true;
        else if (a == "--no-graphs") use_graphs = false;
        else if (a == "--no-batch") use_batch = false;
        else if (a == "--prefetch" && i + 1 < argc) prefetch_k = atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat_runs = atoi(argv[++i]);
        else if (a == "--ppl" && i + 1 < argc) ppl_path = argv[++i];
        else if (a == "--ppl-tokens" && i + 1 < argc) ppl_tokens = atoi(argv[++i]);
        else if (a == "--dump-ref" && i + 1 < argc) dump_ref_path = argv[++i];
        else if (a == "-h" || a == "--help") {
            printf("Usage: %s -m <model_prefix> [-p prompt | --tokens id,id,...] [-n 64] [--ctx 16384] [--temp 0] [--slots N] [--reserve-mb 550] [--ignore-eos] [--profile] [--repeat 2] [--ppl <file> [--ppl-tokens 4096]] [--dump-ref path]\n", argv[0]);
            return 0;
        }
    }

    if (model_prefix.empty()) {
        fprintf(stderr, "Error: -m <model_prefix> is required\n");
        return 1;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    OrinEngine eng;
    eng.use_graphs_ = use_graphs;
    eng.prefetch_k_ = prefetch_k;
    if (!eng.init(model_prefix, max_ctx, max_slots, reserve_mb)) {
        fprintf(stderr, "Engine init failed\n");
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    printf("[Init] Loaded in %.2f s | Cache: %d slots (%.2f GiB) | Expert qtype=%u (%.3f MiB/exp)\n",
           std::chrono::duration<double>(t_load1 - t_load0).count(),
           eng.cache.num_slots(), eng.cache.pool_bytes() / (1024.0*1024.0*1024.0),
           eng.hdr.exp_qtype, eng.hdr.exp_stride_bytes / (1024.0*1024.0));

    std::vector<int32_t> prompt_toks = raw_tokens_csv.empty()
        ? eng.tokenizer.encode(prompt)
        : parse_csv_tokens(raw_tokens_csv);

    printf("[Prompt] %zu tokens:", prompt_toks.size());
    for (size_t i = 0; i < std::min<size_t>(prompt_toks.size(), 16); ++i) printf(" %d", prompt_toks[i]);
    if (prompt_toks.size() > 16) printf(" ...");
    printf("\n");

    FILE* dump_f = nullptr;
    if (!dump_ref_path.empty()) {
        dump_f = fopen(dump_ref_path.c_str(), "w");
    }

    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

    // ---- Perplexity scoring mode (--ppl <corpus>) ----
    if (!ppl_path.empty()) {
        FILE* f = fopen(ppl_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Error: cannot open %s\n", ppl_path.c_str()); return 1; }
        std::string text;
        char buf[65536];
        size_t r;
        while ((r = fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, r);
        fclose(f);
        std::vector<int32_t> toks = eng.tokenizer.encode(text);
        if ((int)toks.size() > ppl_tokens + 1) toks.resize(ppl_tokens + 1);
        const int n = (int)toks.size() - 1; // scored positions
        printf("[PPL] corpus=%s (%zu tokens, scoring %d positions)\n", ppl_path.c_str(), toks.size(), n);
        eng.reset_state();
        double nll = 0.0;
        int scored = 0;
        auto tp0 = std::chrono::steady_clock::now();
        // Feed token 0 with logits ON: d_logits_ now holds the distribution for position 1
        eng.forward_token(toks[0], true, false); // greedy=false -> full logits into d_logits_
        for (int i = 1; i <= n; ++i) {
            double lp = eng.token_logprob(toks[i]);
            nll += -lp;
            ++scored;
            if (i < n) {
                // advance: process token i, compute logits for position i+1
                eng.forward_token(toks[i], true, false);
            }
            if (scored % 512 == 0) {
                auto tp1 = std::chrono::steady_clock::now();
                double el = std::chrono::duration<double>(tp1 - tp0).count();
                printf("  [%d/%d] running PPL = %.4f (%.1f tok/s)\n", scored, n, std::exp(nll / scored), scored / el);
                fflush(stdout);
            }
        }
        printf("[PPL] tokens=%d | NLL/token=%.4f | PPL=%.4f\n", scored, nll / scored, std::exp(nll / scored));
        return 0;
    }

    for (int run = 0; run < repeat_runs; ++run) {
        if (run > 0) {
            printf("\n================ RUN %d / %d (WARM GPU LRU CACHE) ================\n", run + 1, repeat_runs);
            eng.reset_state();
        }
        eng.cache.reset_stats();
        StepProfile pp_prof{}, gen_prof{};

        // Prefill
        int32_t next_tok = -1;
        auto tp0 = std::chrono::steady_clock::now();
        if (use_batch && !dump_f && prompt_toks.size() > 1) {
            next_tok = eng.prefill_tokens(prompt_toks.data(), (int)prompt_toks.size(), true, temp <= 0.0f, -1, &pp_prof);
        } else {
            for (size_t i = 0; i < prompt_toks.size(); ++i) {
                bool is_last = (i + 1 == prompt_toks.size());
                FILE* df = (run == 0 && dump_f && i < 3) ? dump_f : nullptr;
                next_tok = eng.forward_token(prompt_toks[i], is_last, temp <= 0.0f, df, &pp_prof);
            }
        }
        if (temp > 0.0f) {
            next_tok = eng.sample_logits(temp, top_k, top_p, rng_state);
        }
        auto tp1 = std::chrono::steady_clock::now();
        double pp_sec = std::chrono::duration<double>(tp1 - tp0).count();

        // Reset stats after prefill so gen stats measure decode cleanly
        CacheStats pp_stats = eng.cache.stats();
        eng.cache.reset_stats();

        // Decode
        std::vector<int32_t> gen_toks;
        gen_toks.reserve(n_gen);
        if (!quiet) {
            printf("\n> %s", prompt.c_str());
            fflush(stdout);
        }
        auto tg0 = std::chrono::steady_clock::now();
        for (int g = 0; g < n_gen; ++g) {
            gen_toks.push_back(next_tok);
            if (!quiet) {
                std::string piece = eng.tokenizer.decode_token(next_tok);
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
            }
            if (!ignore_eos && ((uint32_t)next_tok == eng.hdr.eos_token_id || (uint32_t)next_tok == eng.hdr.ple_eos_token_id)) {
                break;
            }
            if (g + 1 == n_gen) break;
            FILE* df = (run == 0 && dump_f && g == 0) ? dump_f : nullptr;
            next_tok = eng.forward_token(next_tok, true, temp <= 0.0f, df, &gen_prof);
            if (temp > 0.0f) {
                next_tok = eng.sample_logits(temp, top_k, top_p, rng_state);
            }
        }
        auto tg1 = std::chrono::steady_clock::now();
        double tg_sec = std::chrono::duration<double>(tg1 - tg0).count();
        int n_decode_steps = std::max(1, (int)gen_toks.size() - 1);
        double gen_tps = (gen_toks.size() > 1) ? ((gen_toks.size() - 1) / tg_sec) : 0.0;
        double pp_tps  = prompt_toks.size() / std::max(1e-6, pp_sec);

        const auto& st = eng.cache.stats();
        double hit_pct = st.total_lookups ? (100.0 * st.total_hits / st.total_lookups) : 0.0;
        double zmiss_pct = st.total_layers ? (100.0 * st.zero_miss_layers / st.total_layers) : 0.0;
        double miss_per_tok = st.total_misses / (double)n_decode_steps;

        struct rusage ru{};
        getrusage(RUSAGE_SELF, &ru);

        printf("\n\n=== RUN %d RESULTS ===\n", run + 1);
        printf("  Prompt:     %zu tok in %.2f s  (%.2f tok/s, cache hit=%.1f%%)\n",
               prompt_toks.size(), pp_sec, pp_tps,
               pp_stats.total_lookups ? 100.0 * pp_stats.total_hits / pp_stats.total_lookups : 0.0);
        printf("  Generation: %zu tok (%d decode steps) in %.2f s -> %.2f tok/s (%.2f ms/tok)\n",
               gen_toks.size(), n_decode_steps, tg_sec, gen_tps, 1000.0 / std::max(1e-6, gen_tps));
        printf("  GPU Cache:  hit=%.2f%% | misses/tok=%.1f (%.2f/layer) | 0-miss layers=%.1f%%\n",
               hit_pct, miss_per_tok, miss_per_tok / 40.0, zmiss_pct);
        if (st.spec_submitted > 0) {
            printf("  SpecPref:   submitted=%llu | hits=%llu (%.1f%%) | instant-0ms=%llu (%.1f%% of hits)\n",
                   (unsigned long long)st.spec_submitted,
                   (unsigned long long)st.spec_hits,
                   100.0 * st.spec_hits / st.spec_submitted,
                   (unsigned long long)st.spec_instant,
                   st.spec_hits ? 100.0 * st.spec_instant / st.spec_hits : 0.0);
        }
        printf("  Memory:     MaxRSS=%.1f MiB | majflt=%ld | minflt=%ld\n",
               ru.ru_maxrss / 1024.0, ru.ru_majflt, ru.ru_minflt);
        if (profile) {
            printf("  Breakdown:  total=%.2f ms/tok | router_wait(denseGPU)=%.2f ms | io_wait=%.2f ms | ple_wait=%.2f ms | head=%.2f ms\n",
                   gen_prof.total_ms / n_decode_steps,
                   gen_prof.router_wait_ms / n_decode_steps,
                   gen_prof.io_wait_ms / n_decode_steps,
                   gen_prof.ple_wait_ms / n_decode_steps,
                   gen_prof.head_ms / n_decode_steps);
        }
        if (dump_f && run == 0) {
            fprintf(dump_f, "GEN_TOKENS:");
            for (auto t : gen_toks) fprintf(dump_f, " %d", t);
            fprintf(dump_f, "\n");
        }
    }

    if (dump_f) fclose(dump_f);
    eng.destroy();
    return 0;
}
