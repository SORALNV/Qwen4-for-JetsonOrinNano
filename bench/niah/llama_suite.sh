#!/usr/bin/env bash
# llama_suite.sh — llama.cpp (q4km GGUF, ctx 16384, 専門家CPU/SSDストリーム) 長文評価実行
# 事前に llama-server が 127.0.0.1:8081 で起動していること (start_llama.sh)。
set -uo pipefail
cd "$(dirname "$0")"
exec python3 run_suite.py \
  --url http://127.0.0.1:8081 \
  --tests tests.jsonl \
  --out results_llama.jsonl \
  --engine llama \
  --llama-log /home/jetson/niah/llama-server.log \
  --timeout 200000
