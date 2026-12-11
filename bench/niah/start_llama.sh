#!/usr/bin/env bash
# Start the Qwen4-capable upstream llama.cpp baseline on the 8 GB Jetson.
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama-qwen4/build/bin}"
GGUF="${GGUF:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf}"
PORT="${PORT:-8081}"
LOG="${LOG:-$HOME/niah/llama-server.log}"
export LD_LIBRARY_PATH="$LLAMA_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "[llama] already running"
  exit 0
fi
mkdir -p "$(dirname "$LOG")"
exec "$LLAMA_DIR/llama-server" -m "$GGUF" -c 16384 -ngl 99 \
  --cpu-moe -lm mmap -fa on -ctk q8_0 -ctv q8_0 --reasoning off --perf \
  -to 200000 --host 127.0.0.1 --port "$PORT" --parallel 1 "$@" > "$LOG" 2>&1
