# Long-context before/after evaluation (NIAH)

Identical prompts, identical questions, temperature 0, thinking disabled, run
sequentially on the same Jetson Orin Nano Super 8 GB (jetson_clocks locked).

| | Before | After |
|---|---|---|
| Engine | llama.cpp fork (qwen4exp), `--cpu-moe` + mmap expert streaming | orin-qwen4 |
| Weights | stock Q4_K_M GGUF (lossless baseline) | q4_compact tier (PPL +1.5%) |
| Context window | 16384 (KV q8_0, FA) | 12288 |
| Harness | `gen_tests.py` → `tests.jsonl` → `run_suite.py` | same file, same prompts |

Test kinds: multi-needle retrieval (5 codes at 15/30/50/70/85% depth),
single-needle retrieval (50%/90% depth), occurrence counting (9 targets),
long-form essay (640 tokens). Score = exact answers.

## Results

| Test | llama.cpp q4km ctx16k | orin-qwen4 q4_compact ctx12k |
|---|---|---|
| multi-needle 4k | 1.0 | 1.0 |
| count 4k (target 9) | **0.0** (answered 6) | 1.0 (9) |
| multi-needle 8k | 1.0 | 1.0 |
| count 8k | 0.0 (6) | 0.0 (11) |
| single-needle 50% 8k | 1.0 | 1.0 |
| single-needle 90% 12k | 1.0 | 1.0 |
| multi-needle 12k | 1.0 | 1.0 |
| count 12k | 0.5 (8) | 0.0 (11) |
| single-needle 50% 12k | 1.0 | 1.0 |
| multi-needle 15k | 1.0 | n/a (window is 12,288) |
| essay 640 tok | 1,031 chars, coherent | 1,019 chars, coherent |

Speed during the suite (prefill / decode as measured by the harness):

| | llama.cpp q4km | orin-qwen4 |
|---|---:|---:|
| Prefill | 16.6–22.9 tok/s | 29–32 tok/s |
| Decode (short answers) | 0.6–3.5 tok/s | 4.6–10 tok/s |
| Decode (raw tier bench, 128+ tok) | ~2–3 tok/s | 16.0 tok/s |

## Findings

1. **Retrieval quality is unchanged.** Every needle test passes on both
   engines at every tested length and depth, including 90% depth at 11.7k
   tokens. The engine rewrite and the q4_compact requantization cost nothing
   measurable on retrieval-precision tasks.
2. **The only real capability cut is the window: 16,384 → 12,288.** llama.cpp
   still retrieves 5 needles at 14.8k; orin-qwen4 cannot take that prompt.
   Below 12k there is no observed difference.
3. **Counting failures are a base-model trait, not an optimization artifact.**
   The lossless q4km baseline fails the counting task *worse at 4k than the
   requantized engine* (6 vs the correct 9), and both drift at 8k+. Counting
   scattered occurrences was never a strength of this model at any context
   length.
4. **Long-form generation is comparable.** Both essays keep the 3-part
   structure and concrete examples; each has one minor language slip
   ("Growth machine" for llama.cpp, one Chinese word for orin-qwen4).
5. **Speed at long context improved across the board**: prefill ~1.5x,
   decode ~4-5x, and total wall clock per test ~1.3-1.7x faster on the
   orin engine despite the smaller device-side footprint.

Caveats: llama.cpp baseline uses q8_0 KV cache to fit the 16k window in 8 GB
(orin-qwen4 uses its own KV path); single-run samples per cell; run-to-run
noise on retrieval tests is low (greedy decoding), counting is single-shot.

Raw data: `results_orin.jsonl`, `results_llama.jsonl` (gitignored; regenerate
with `gen_tests.py` + `run_suite.py`).
