#!/usr/bin/env bash
# sweep.sh — Q4-only benchmark sweep for orin-qwen4 + stock llama.cpp baseline.
# Phase 1: stock llama.cpp baseline (NIAH suite incl. 15k, 640-tok decode speed)
# Phase 2: historical engine versions (7a4cebd / 79c4b6f / e96880b) on q4_compact
# Phase 3: HEAD tiers (q4km / q4_compact / q4_compact_h4)
# Phase 4: restore daily server (q4_compact_h4) and mark done.
set -u
B="$HOME/orin-bench"
H="$B/history"
mkdir -p "$H"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/SWEEP_STATUS"; }

wait_health() { # url tries x2s
  local i; for i in $(seq 1 "${2:-300}"); do
    curl -fs "$1" >/dev/null 2>&1 && return 0; sleep 2
  done; return 1
}
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4; pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
PROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"

log "phase0-start"
stop_orin
pkill -f llama-server 2>/dev/null; sleep 2

# ---------------- Phase 1: stock llama.cpp ----------------
log "phase1-llama-server-start"
cd "$HOME/orin-qwen4/bench/niah" || exit 1
PORT=8081 LOG="$B/llama-server.log" bash start_llama.sh &
if wait_health http://127.0.0.1:8081/health 600; then
  log "phase1-llama-suite-start"
  python3 run_suite.py --url http://127.0.0.1:8081 --tests tests.jsonl \
      --out "$H/results_llama.jsonl" --engine llama --llama-log "$B/llama-server.log" \
      > "$H/llama-suite.log" 2>&1
  log "phase1-llama-suite-done"
  python3 "$B/llama-640.py" > "$H/llama-640.log" 2>&1
  log "phase1-llama-640-done"
else
  log "phase1-llama-HEALTH-FAIL"
fi
pkill -f llama-server 2>/dev/null; sleep 3

# ---------------- Phase 2: historical versions ----------------
for TAG in v1-7a4cebd v2-79c4b6f v3-e96880b; do
  log "phase2-$TAG-build-start"
  ( cd "$B/$TAG" && make -j4 > "$H/$TAG-build.log" 2>&1 )
  if [ ! -x "$B/$TAG/orin-qwen4" ]; then log "phase2-$TAG-BUILD-FAIL"; continue; fi
  log "phase2-$TAG-build-done"
  "$B/$TAG/orin-qwen4" -m "$HOME/models/qwen4-orin/q4_compact" \
      --ppl "$HOME/models/wiki.test.raw" --ppl-tokens 4096 > "$H/$TAG-ppl.log" 2>&1
  log "phase2-$TAG-ppl-done"
  for i in 1 2 3; do
    "$B/$TAG/orin-qwen4" -m "$HOME/models/qwen4-orin/q4_compact" -p "$PROMPT" \
        -n 96 --ctx 16384 --reserve-mb 850 --temp 0 > "$H/$TAG-speed$i.log" 2>&1
  done
  log "phase2-$TAG-speed-done"
  if [ -f "$B/$TAG/bench/score_reference.cu" ]; then
    ( cd "$B/$TAG" && make score-reference >> "$H/$TAG-build.log" 2>&1 && \
      ./score-reference "$HOME/models/qwen4-orin/q4_compact" /tmp/orin-tune.U4DzekYm/ref.bin \
      > "$H/$TAG-scoreref.log" 2>&1 )
    log "phase2-$TAG-scoreref-done"
  fi
  ( cd "$B/$TAG" && MODEL=q4_compact CTX=16384 PORT=8082 nohup bash bin/start-server.sh > "$H/$TAG-server.log" 2>&1 & )
  if wait_health http://127.0.0.1:8082/health 240; then
    log "phase2-$TAG-suite-start"
    python3 run_suite.py --url http://127.0.0.1:8082 --tests tests.jsonl \
        --out "$H/results_$TAG.jsonl" --engine orin > "$H/$TAG-suite.log" 2>&1
    log "phase2-$TAG-suite-done"
    ( cd "$HOME/orin-qwen4" && python3 bench/niah/retry_15k.py > "$H/$TAG-15k.log" 2>&1 )
    log "phase2-$TAG-15k-done"
  else
    log "phase2-$TAG-SERVER-FAIL"
  fi
  stop_orin
done

# ---------------- Phase 3: HEAD tiers ----------------
for M in q4km q4_compact q4_compact_h4; do
  log "phase3-$M-ppl-start"
  "$HOME/orin-qwen4/orin-qwen4" -m "$HOME/models/qwen4-orin/$M" \
      --ppl "$HOME/models/wiki.test.raw" --ppl-tokens 4096 > "$H/head-$M-ppl.log" 2>&1
  log "phase3-$M-ppl-done"
  for i in 1 2 3; do
    "$HOME/orin-qwen4/orin-qwen4" -m "$HOME/models/qwen4-orin/$M" -p "$PROMPT" \
        -n 96 --ctx 16384 --reserve-mb 850 --temp 0 > "$H/head-$M-speed$i.log" 2>&1
  done
  log "phase3-$M-speed-done"
  ( cd "$HOME/orin-qwen4" && MODEL=$M CTX=16384 PORT=8082 nohup bash bin/start-server.sh > "$H/head-$M-server.log" 2>&1 & )
  if wait_health http://127.0.0.1:8082/health 240; then
    log "phase3-$M-suite-start"
    python3 run_suite.py --url http://127.0.0.1:8082 --tests tests.jsonl \
        --out "$H/results-head-$M.jsonl" --engine orin > "$H/head-$M-suite.log" 2>&1
    log "phase3-$M-suite-done"
    ( cd "$HOME/orin-qwen4" && python3 bench/niah/retry_15k.py > "$H/head-$M-15k.log" 2>&1 )
    log "phase3-$M-15k-done"
  else
    log "phase3-$M-SERVER-FAIL"
  fi
  stop_orin
done
for M in q4_compact q4_compact_h4; do
  ( cd "$HOME/orin-qwen4" && ./score-reference "$HOME/models/qwen4-orin/$M" \
      /tmp/orin-tune.U4DzekYm/ref.bin > "$H/head-$M-scoreref.log" 2>&1 )
  log "phase3-$M-scoreref-done"
done

# ---------------- Phase 4: restore daily server ----------------
log "phase4-restore-server"
( cd "$HOME/orin-qwen4" && MODEL=q4_compact_h4 nohup bash bin/start-server.sh > "$B/daily-server.log" 2>&1 & )
if wait_health http://127.0.0.1:8082/health 240; then
  log "done-server-ok"
else
  log "done-SERVER-RESTORE-FAIL"
fi
log "done"
