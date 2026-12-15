# Qwen4-for-JetsonOrinNano (`orin-qwen4`)

English | [日本語](README.ja.md)

A purpose-built CUDA inference engine that runs **Qwen4-35B-A3B** (hybrid MoE) on a
**Jetson Orin Nano Super 8 GB** at practical coding-agent speed — with the full
16,384-token context window, where stock llama.cpp decodes at 1.2–1.4 tok/s on
the same device.

## Speed and accuracy vs stock llama.cpp

Same device, same Q4_K_M-derived weights, same 16,384-token window, exclusive
use of the machine, thinking off, temperature 0. Full methodology:
[bench/README.md](bench/README.md).

**Speed**

| Configuration | Prefill | Decode | 3 × 6k-char summaries (median wall) |
|---|---:|---:|---:|
| Stock llama.cpp (official 1.1.1 CUDA build, experts on CPU via mmap, KV q8_0) | 12.1–17.7 tok/s | 1.20–1.42 tok/s | 191.0 s |
| **orin-qwen4, `q4km` tier** (lossless re-pack) | 36.1–38.6 tok/s | 5.96–8.03 tok/s | 57.1 s |
| **orin-qwen4, `q4_compact` (default)** | 40.8–43.1 tok/s | 4.5–10.5 tok/s (deterministic fixed-token protocol: 8.78) | 56.5 s |

That is ~2.4x faster prefill, ~5–7x faster decode and 3.4x lower wall time than
stock llama.cpp. Decode varies with the expert-cache hit pattern at the 16K
window (1,800 slots); the fixed-token protocol (1,024 steps, identical token
stream) measures 8.78 tok/s on this build vs 8.15 on the previous one.
Identical-prompt retries return byte-identical answers with warm TTFT near
zero (prefix cache with exact token replay).

**Accuracy** — scored on the exact token stream llama.cpp reads from wikitext-2
(2,040 next-token predictions, up to 511 tokens of context each):

| Configuration | PPL | Top-1 next token | Greedy agreement with llama.cpp |
|---|---:|---:|---:|
| Stock llama.cpp (reference) | 7.026 | 57.6% | — |
| orin-qwen4 `q4km` | 6.98–7.11 | 57.6–58.2% | 93.7% |
| orin-qwen4 `q4_compact` | 7.254 | 57.6% | 86.9% |

The lossless tier matches llama.cpp within measurement noise (identical top-1
counts, 93.7% of greedy choices identical); the default `q4_compact` tier pays
~2% PPL for its speed. Further quality gates:

- **Tokenizer parity**: 626,296 token IDs across 24 streams (corpus, Japanese,
  emoji, code, whitespace runs) are bit-identical to the upstream GGUF
  vocabulary (`make check-tokenizer`).
- **Long-context retrieval**: 5/5 needles found at 15,201 tokens
  (`q4_compact`) and 14,813 tokens (`q4km`) on the 16K window; llama.cpp and
  orin-qwen4 both score 100% at every length and depth up to 12k
  ([bench/niah/RESULTS.md](bench/niah/RESULTS.md)).
- **Short-answer suite** (12 literal-match prompts): stock llama.cpp 4/12,
  orin `q4km` 5/12, orin `q4_compact` 6/12 — within run-to-run noise; the
  strict scorer fails Markdown-wrapped values, so both engines score ~5–7
  higher when formatting is ignored.

All numbers are from a single Jetson Orin Nano Super 8 GB (jetson_clocks locked);
expect run-to-run noise of a few percent.

### Tier comparison across workloads (Dec 13, 2026)

Same engine binary, same server settings (`EFFORT=off`, ctx 16,384, greedy,
thinking disabled) for every tier. Quality vs the stock-llama.cpp 16K
reference logits (`score-reference`, 2,040 positions on wikitext-2):

| Tier | PPL (16K ref) | Greedy agree | Coding (10 tasks / 30 asserts) | Agent JSON calls (6) | Japanese: CN-char intrusion / empty outputs (8 prompts) |
|---|---:|---:|---:|---:|---|
| `q4km` | **7.067** | **94.1%** | 9 / 29 | 5 / 6 | 0 / 0 |
| `q4_compact` | 7.232 | 87.0% | 9 / 29 | **6 / 6** | 0 / 0 |
| `q4_compact_h4` | 7.292 | 85.2% | 9 / 29 | **6 / 6** | 0 / 0 |

- **Coding**: generated Python is executed against assert suites — all three
  tiers pass 9/10 tasks and 29/30 asserts (the same `flatten` task fails on
  every tier).
- **Agent**: JSON tool-call format compliance; `q4km` miscalls a tool once on
  a Japanese no-tool prompt, the compact tiers score 6/6.
- **Japanese**: 8 free-form prompts scored for kana ratio, simplified-Chinese
  character intrusion and foreign-script tokens — no intrusion on any tier.
- **Essay** (single greedy sample, unified `max_tokens=2048`, all finish
  normally; scored by an external LLM judge, 5 criteria x 10):
  `q4km` 8.0, `q4_compact` **8.2**, `q4_compact_h4` 6.0 — the judge penalized
  `q4_compact_h4` for broken foreign-word intrusions ("コラベーション" etc.).
  One greedy sample per tier; treat as indicative, not a mean score.
- Count-style arithmetic-in-context tasks swing 0–1 per tier between runs —
  treat single runs as noise (raw data in `bench/jetson_sweep/`).

### Design choices and measured trade-offs

At the full 16K window, profiling showed decode constrained by expert-cache misses on NVMe and dense-weight reads near the Orin Nano's memory-bandwidth limit. Speculative prefetch, alternate cache-insertion policies, eviction aging and buffered/page-cache reads were measured and reverted when they reduced throughput. For prefill, staging the MoE gate/up weights in shared memory raised the measured median from 45.9 to 47.7 tok/s (+3.9%) while keeping the per-row math and operation order. The matched PPL check was 7.239 against a 7.231–7.232 reference band. `score-reference` evaluates both engines on the same upstream GGUF token IDs, which avoids mixing tokenizer differences into the quality comparison. See the [optimization notes](bench/jetson_sweep/OPT-NOTES.md), [scorer](bench/score_reference.cu) and [prefill A/B record](https://github.com/SORALNV/Qwen4-for-JetsonOrinNano/commit/755e7c3).

**Speed/quality ladder** (raw CLI bench, 12,288-token window, smaller reserve —
decode climbs as the window shrinks):

| Tier | Decode | PPL (CLI `--ppl` protocol, 4,096 tokens) | vs baseline |
|---|---:|---:|---:|
| `q4km` | 11.2 tok/s | 5.127 | — |
| `q4_compact` | 16.0 tok/s | 5.207 | +1.5% |
| `expQ3` | 19.6 tok/s | 5.472 | +6.7% |
| `expQ2` | 26.5 tok/s | 6.043 | +17.9% |

**Head-requant tier (`q4_compact_h4`)** — identical to `q4_compact` except the
417 MB Q6_K output head is requantized to Q4_K (286 MB, read every decode
step). Produced in place, keeping the expert pack shared:

```bash
make orin-rehead
./orin-rehead ~/models/qwen4-orin/q4_compact.orin_dense ~/models/qwen4-orin/q4_compact_h4
ln -s q4_compact.orin_exp ~/models/qwen4-orin/q4_compact_h4.orin_exp
```

Measured at the 16,384-token window: head argmax kernel 6.58 -> 4.00 ms/step,
interleaved greedy decode median ~13.0 -> ~13.9 tok/s (h4 won all 6 rounds);
score-reference PPL 7.280 vs 7.227 for `q4_compact` (+0.7%), greedy agreement
with llama.cpp 1759/1765, top-1 1173/1176, and the 15k multi-needle retrieval
still finds 5/5 needles at 14,813 prompt tokens. The requantizer is an exact
port of ggml's `quantize_row_q4_K_ref` — byte-identical output on 512/512
verified blocks (`test_q4k.cpp`).

## How it reaches that speed

- **NVMe expert streaming + GPU-resident LRU expert cache.** The 10,240 MoE expert
  tensors never fit in 8 GB, so experts are memory-mapped on NVMe and hot experts
  are promoted into a GPU cache sized from the memory actually left over.
- **CUDA graphs** for the per-token decode step, with graph capture-safe batching.
- **Fused/custom kernels** for the compact quant formats, RMSNorm/SiLU/gated
  ops, head argmax and sampling — no cuBLAS dependency for decode, and a fused
  batch-prefill path that sustains ~43 tok/s on 16K prompts.
- **Prefix caching with exact token replay** on the OpenAI-compatible server:
  repeated coding-agent requests only prefill the new suffix.
- **Per-request metrics** (`GET /metrics`: TTFT, prefill/gen tok/s, cache hit).
- **Optional Pi coding agent integration** (`bin/pi-orin.sh`, status-bar
  extension) — the engine serves a local agent at ~9 tok/s decode with 2–5 s
  warm TTFT.

## Requirements

- Jetson Orin (sm_87; tested on Orin Nano Super 8 GB), JetPack CUDA toolkit at
  `/usr/local/cuda` (override `NVCC` in the Makefile otherwise)
- g++ with C++17
- NVMe SSD (strongly recommended — expert streaming is I/O bound at the low tiers)
- A Qwen4-35B-A3B GGUF (any Q4_K_M split; the packer accepts multi-shard files)

## Build

```bash
make            # orin-pack, orin-q2k-convert, orin-qwen4, orin-server
```

## Convert a model

```bash
# 1. Re-pack the GGUF into the engine's .orin_dense / .orin_exp format
./orin-pack Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf ~/models/qwen4-orin/q4km

# 2. (optional) build the turbo tier (experts Q4_K -> Q2_K)
./orin-q2k-convert ~/models/qwen4-orin/q4km.orin_exp \
                   ~/models/qwen4-orin/expQ2.orin_exp \
                   ~/models/qwen4-orin/q4km.orin_dense \
                   ~/models/qwen4-orin/expQ2.orin_dense
```

The intermediate tiers (`expQ3`, `q4_compact`) were produced with one-off
conversion scripts during development; their wire formats (dense Q4/Q6 codes,
expert Q3/Q2 codes) are defined in `orin_types.hpp` and `kernels_quant.cu`, and
packaging them with the same CLI as `orin-q2k-convert` is on the roadmap.

## Run

```bash
# One-shot generation
./orin-qwen4 -m ~/models/qwen4-orin/q4_compact -p "日本の技術について解説してください" \
    -n 128 --ctx 16384 --reserve-mb 700 --profile

# OpenAI-compatible server (used by coding agents)
bin/start-server.sh                      # defaults: q4_compact, ctx 16384, port 8082
MODEL=q4km CTX=8192 bin/start-server.sh   # overrides via env

# Quality gate: perplexity on a raw-text corpus
./orin-qwen4 -m ~/models/qwen4-orin/q4_compact --ppl corpus.raw --ppl-tokens 4096
```

Server endpoints: `POST /v1/chat/completions` (streaming + non-streaming),
`GET /health`, `GET /metrics`, `GET /v1/models`. Thinking/effort levels are
mapped per request (`off | low | high`).

## Long-context evaluation harness

`bench/niah/` contains a needle-in-a-haystack style harness (multi-needle
retrieval, counting, long-form generation) that runs the identical prompts
against orin-qwen4 and llama.cpp for before/after comparisons:

```bash
python3 bench/niah/gen_tests.py  --url http://127.0.0.1:8082 --out tests.jsonl
python3 bench/niah/run_suite.py --url http://127.0.0.1:8082 --tests tests.jsonl \
    --out results_orin.jsonl --engine orin
```

## Repository layout

```
engine.cu            core engine: layers, MoE dispatch, graphs, prefix cache
kernels_quant.cu     dequant/matvec kernels for the compact formats
kernels_ops.cu       RMSNorm / SiLU / gated / head kernels
expert_cache.cpp     LRU GPU expert cache with NVMe streaming
main.cu              CLI (generation, profiling, --ppl, --dump-ref)
server.cu            OpenAI-compatible HTTP server (mini_json.hpp, qwen4_chat.hpp)
orin_packer.cpp      GGUF → .orin_dense / .orin_exp converter
orin_q2k_convert.cpp expert/dense requantizer for the expQ2/Q3 tiers
bin/                 server start/stop + Pi agent launch scripts
pi-config/           Pi coding agent provider/model configuration
pi-extensions/       Pi status-bar extension (t/s, TTFT, ctx)
bench/niah/          long-context evaluation harness
```

## License

MIT — see [LICENSE](LICENSE).

## Disclaimer

This engine is tuned for one device profile (Orin Nano 8 GB, sm_87, unified
memory) and makes device-specific trade-offs (context window, quant tiers,
expert cache size). Numbers above are from a single device and are not
representative of data-center GPUs.
