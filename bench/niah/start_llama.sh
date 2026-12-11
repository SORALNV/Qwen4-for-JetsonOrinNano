#!/usr/bin/env bash
# start_llama.sh — 改造前構成の llama.cpp サーバーを起動する
#   q4km GGUF (無劣化基準) + ctx 16384 + 専門家はCPU/SSDストリーム (当時の唯一の動かし方)
#   KV キャッシュは q8_0 (16k を 8GB に収めるため。オーバーヘッドは PPL 測定で別途確認済み概念だが
#   今回は「当時の実用上限」の再現として許容し、報告書に明記する)。
set -euo pipefail

# qwen4exp アーキテクチャ対応の llama.cpp フォークビルド
LLAMA_DIR="/home/jetson/llama-qwen4/build/bin"
export LD_LIBRARY_PATH="$LLAMA_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if curl -fs http://127.0.0.1:8081/health >/dev/null 2>&1; then
  echo "[llama] already running"
  exit 0
fi
mkdir -p /home/jetson/niah
exec "$LLAMA_DIR/llama-server" \
  -m /home/jetson/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  -c 16384 \
  -ngl 99 \
  --cpu-moe \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --reasoning off \
  --perf \
  -to 200000 \
  --host 127.0.0.1 --port 8081 --parallel 1 \
  "$@" \
  > /home/jetson/niah/llama-server.log 2>&1
