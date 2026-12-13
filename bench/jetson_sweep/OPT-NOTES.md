# Engine optimization notes — q4_compact decode (2026-12-13)

Goal: faster decode with results and stability unchanged (no model changes).
All runs: q4_compact, CLI, 16-token prompt, 192-token greedy generation,
ctx 16384, reserve-mb 850, HEAD engine (a117809). Numbers in ms/tok.

## Baseline profile (3 runs, identical workload)

| run | t/s | total | dense/router wait | io_wait | head |
|---|---:|---:|---:|---:|---:|
| 1 | 15.05 | 66.4 | 23.6 | 29.8 | 6.65 |
| 2 | 13.71 | 73.0 | 23.0 | 35.5 | 6.65 |
| 3 | 12.99 | 76.9 | 22.7 | 39.8 | 6.63 |

- Misses/tok vary 25.8-34.8 on an identical token stream: async io completion
  timing perturbs LRU victim choice — this is the documented run-to-run noise.
- io_wait matches NVMe bandwidth exactly: ~32 misses x 2.9 MB / ~2.4 GB/s
  ≈ 38 ms. Decode at a full 16K window is NVMe-bandwidth-bound on expert
  capacity misses (hit rate ~89-92%).
- Dense path reads the whole 1.4 GB mapped dense file per step at 93.4 GB/s
  (92% of the 102 GB/s LPDDR5 peak) — also near hardware ceiling.
- Head Q6_K: 417 MB streamed per step ≈ 4.5 ms minimum (h4 tier trades this
  to 4.0 ms but was ruled out as a model change).

## Knob A/B (all quality-neutral; results unchanged by construction)

| Configuration | ms/tok | verdict |
|---|---|---|
| base (no prefetch, ORIN_LRU_INSERT=0) | 66.4 / 73.0 / 76.9 | current default — best |
| `ORIN_LRU_INSERT=1` (middle insert) | 77.9 / 76.9 | no gain |
| `ORIN_LRU_INSERT=2` (LIP) | 102.9 / 98.8 | much worse |
| `--prefetch 1` | 98.1 / 95.8 | much worse (NVMe contention) |
| `--prefetch 2` | 141.3 / 129.4 | terrible |
| `--prefetch 2 + INSERT=1` | 107.6 / 93.8 | worse |
| eviction aging `ORIN_EVICT_AGE` 24/48/96 ticks (code tried, reverted) | 77-80 / 77-80 / 79-91 | no effect (misses are capacity misses, not policy misses) |
| buffered reads `ORIN_NO_ODIRECT=1` (page cache; code tried, reverted) | 127 / 123 / 129 vs 76-78 | much worse (io_wait ~90 ms: no spare DRAM for a useful page cache; buffer copy + reclaim pressure) |

NVMe measured directly (dd, O_DIRECT, 1 MB blocks): 1.0 GB/s single stream,
~1.76 GB/s aggregated over 4-8 parallel readers. The engine's batched
io_uring miss reads already saturate the device; speculative prefetch only
adds traffic (1.1 GB/step of wrong guesses at k=8), and a page cache has no
DRAM to live in while the 2,084 pinned slots occupy it.

Confirms `server.cu` hardcoding `prefetch_k_ = 0` is correct: speculative
prefetch adds NVMe traffic without reducing misses at a full 16K window.

## Conclusion

At 16K context the engine is at the hardware wall: NVMe delivery caps
expert-miss streaming (~1.0-1.8 GB/s measured), mapped dense streaming runs
at 92% of LPDDR5 peak, and the cache slot DRAM budget is fixed by 8 GB RAM.
Every quality-neutral alternative measured (prefetch, insert policies,
eviction aging, page-cache reads) was neutral-to-worse; all were reverted.
Remaining code-level candidates are ≤0.5% (merging same-input mmvq pairs).
Meaningful further speedups at a full 16K window require hardware (RAM /
NVMe), not engine code.

Scripts: `spec_ab.sh`, `spec_ab2.sh`, `age_ab.sh`, `base_profile.sh` (this
directory). Raw logs on jetson: `~/orin-bench/opt3/`.
