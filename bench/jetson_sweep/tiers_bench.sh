#!/usr/bin/env bash
# tiers_bench.sh — 3ティア (q4km / q4_compact / q4_compact_h4) の補完ベンチ。
#  Phase A: stock llama.cpp 参照ファイル ref16k.bin を llama-reference で作成
#  Phase B: ティアごとにサーバー(EFFORT=off)を起動し、count/essay 再実行(thinking off)
#           + coding / agent / japanese の3評価
#  Phase C: score-reference × 3ティア vs ref16k.bin (GPU独占)
#  Phase D: 日用サーバー (q4_compact_h4, EFFORT=low) を復旧して完了
# 進捗: ~/orin-bench/TIERS2_STATUS と ~/orin-bench/SWEEP_LOG
set -u
B="$HOME/orin-bench"; H="$B/history"; S="$B/tiers2"
Q="$HOME/models/qwen4-orin"
GGUF="$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
R="$HOME/orin-qwen4"
URL="http://127.0.0.1:8082"
mkdir -p "$S" "$H"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/TIERS2_STATUS"; }

wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }

log "start"
stop_orin

# ---------------- Phase A: llama.cpp reference (16K) ----------------
log "A-llama-ref-build"
( cd "$R" && make llama-reference LLAMA_SRC="$HOME/llama-qwen4" \
    LLAMA_LIBDIR="$HOME/llama-qwen4/build/bin" > "$S/llama-ref-build.log" 2>&1 )
if [ -x "$R/llama-reference" ]; then
  log "A-llama-ref-run"
  "$R/llama-reference" "$GGUF" "$HOME/models/wiki.test.raw" "$S/ref16k.bin" \
      > "$S/llama-ref.log" 2>&1 || log "A-llama-ref-FAIL"
  log "A-llama-ref-done"
else
  log "A-llama-ref-build-FAIL (skip ref, score-reference phases will fail)"
fi

# ---------------- Phase B: per-tier server evals ----------------
for TIER in q4km q4_compact q4_compact_h4; do
  log "B-$TIER-server-start"
  ( cd "$R" && MODEL=$TIER EFFORT=off PORT=8082 bash bin/start-server.sh \
      > "$S/$TIER-server.log" 2>&1 & )
  if ! wait_health "$URL"; then log "B-$TIER-HEALTH-FAIL"; stop_orin; continue; fi
  log "B-$TIER-counts-essay"
  ( cd "$R/bench/niah" && python3 run_suite.py --url "$URL" --tests tests.jsonl \
      --ids count_4096,count_8192,count_12288,essay \
      --out "$H/results_fill_$TIER.jsonl" --engine orin \
      > "$S/$TIER-fill.log" 2>&1 ) || log "B-$TIER-fill-FAIL"
  log "B-$TIER-coding"
  python3 "$R/bench/jetson_sweep/eval_coding.py" --url "$URL" --tier "$TIER" \
      --out "$H/eval-coding-$TIER.jsonl" > "$S/$TIER-coding.log" 2>&1 || log "B-$TIER-coding-FAIL"
  log "B-$TIER-agent"
  python3 "$R/bench/jetson_sweep/eval_agent.py" --url "$URL" --tier "$TIER" \
      --out "$H/eval-agent-$TIER.jsonl" > "$S/$TIER-agent.log" 2>&1 || log "B-$TIER-agent-FAIL"
  log "B-$TIER-japanese"
  python3 "$R/bench/jetson_sweep/eval_japanese.py" --url "$URL" --tier "$TIER" \
      --out "$H/eval-japanese-$TIER.jsonl" > "$S/$TIER-japanese.log" 2>&1 || log "B-$TIER-japanese-FAIL"
  stop_orin
  log "B-$TIER-done"
done

# ---------------- Phase C: score-reference vs ref16k ----------------
if [ -f "$S/ref16k.bin" ]; then
  for TIER in q4km q4_compact q4_compact_h4; do
    log "C-$TIER-scoreref"
    ( cd "$R" && ./score-reference "$Q/$TIER" "$S/ref16k.bin" \
        > "$H/scoreref16k-$TIER.log" 2>&1 ) || log "C-$TIER-scoreref-FAIL"
    log "C-$TIER-scoreref-done"
  done
else
  log "C-skipped-no-ref16k"
fi

# ---------------- Phase D: restore daily server ----------------
log "D-restore"
( cd "$R" && MODEL=q4_compact_h4 EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "$URL"; then log "done"; else log "RESTORE-FAIL"; fi
