# Qwen4-for-JetsonOrinNano (`orin-qwen4`)

English | [日本語](README.ja.md)

A purpose-built CUDA inference engine that runs **Qwen4-35B-A3B** (hybrid MoE) on a
**Jetson Orin Nano Super 8 GB** at practical coding-agent speed — where llama.cpp
manages ~1.5 tok/s on the same device.

| Setup (same device, same 8 GB unified memory) | Decode speed | Notes |
|---|---:|---|
| llama.cpp, Q4_K_M GGUF, experts on CPU/NVMe | ~1.5 tok/s | Unmodified weights |
| **orin-qwen4, `q4km` tier** | ~11.2 tok/s | Lossless re-pack of Q4_K_M |
| **orin-qwen4, `q4_compact` (default)** | ~16.0 tok/s | Dense layers requantized Q8→Q4/Q6 |
| orin-qwen4, `expQ3` tier | ~19.6 tok/s | Experts requantized to 3-bit |
| orin-qwen4, `expQ2` tier | ~26.5 tok/s | Experts requantized to 2-bit |

Quality cost of the default tier, measured with the built-in perplexity mode
(wikitext-2 test, 4,096 tokens, identical engine):

| Tier | PPL | vs baseline |
|---|---:|---:|
| q4km (baseline) | 5.127 | — |
| q4_compact | 5.207 | +1.5% |
| expQ3 | 5.472 | +6.7% |
| expQ2 | 6.043 | +17.9% |

All numbers are from a single Jetson Orin Nano Super 8 GB (jetson_clocks locked);
expect run-to-run noise of a few percent.

## How it reaches that speed

- **NVMe expert streaming + GPU-resident LRU expert cache.** The 10,240 MoE expert
  tensors never fit in 8 GB, so experts are memory-mapped on NVMe and hot experts
  are promoted into a GPU cache sized from the memory actually left over.
- **CUDA graphs** for the per-token decode step, with graph capture-safe batching.
- **Fused/custom kernels** for the compact quant formats, RMSNorm/SiLU/gated
  ops, head argmax and sampling — no cuBLAS dependency for decode.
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
