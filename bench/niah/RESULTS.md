# Long-context before/after evaluation (NIAH)

Identical prompts, identical questions, temperature 0, thinking disabled, run
sequentially on the same Jetson Orin Nano Super 8 GB (jetson_clocks locked).

| | Before | After |
|---|---|---|
| Engine | Upstream llama.cpp (qwen4exp), `--cpu-moe` + mmap expert streaming | orin-qwen4 |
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

1. Both engines recovered every requested code within their tested windows, including the single needle at 90% depth in an approximately 12K-token passage.
2. The original custom run used a 12,288-token limit. The follow-up below reran the 15K case at 16,384.
3. Both engines missed the count at 8K and 12K. The custom engine gave the correct count at 4K. These are single examples at each length.
4. Both essays contained three sections and concrete examples. Essay quality was inspected manually.
5. In the original suite the custom engine processed inputs about 1.5 times as fast, generated short answers about 4–5 times as fast, and reduced end-to-end wall time by a factor of about 1.3–1.7 on the matched tasks.

Caveats: llama.cpp baseline uses q8_0 KV cache to fit the 16k window in 8 GB
(orin-qwen4 uses its own KV path); single-run samples per cell; run-to-run
noise on retrieval tests is low (greedy decoding), counting is single-shot.

Raw data: `results_orin.jsonl`, `results_llama.jsonl` (gitignored; regenerate
with `gen_tests.py` + `run_suite.py`).

## Follow-up at 16,384 tokens

The launcher and Pi configuration now default to 16,384 tokens. On the same
Jetson, q4_compact with an 850 MiB reserve repeated the original
`multi_15360` case at temperature 0 with thinking disabled. It recovered all
five codes from a 15,201-token prompt and generated 39 tokens. With zero
cached prompt tokens, prefill ran at 30.44 tok/s and generation at 9.58 tok/s.
This is one run at the new setting, with 1,997 GPU expert cache slots.

The final measurement drive reran the same fixture after the prefill kernel
rework with 1,800 expert slots: all five codes recovered again, prefill
39.43 tok/s, generation 8.94 tok/s. The `q4km` tier passed the same fixture
at 14,813 tokens with prefill 35.19 tok/s and generation 7.55 tok/s.

The [current benchmark](../README.md) compares both engines with 16,384-token serving windows and a common token-level quality reference.
