#!/usr/bin/env bash
# essay_regen.sh — essay を全エンジン同一条件 (max_tokens 2048, thinking off, temp 0) で生成し直す。
# 進捗: ~/orin-bench/ESSAY_STATUS
set -u
B="$HOME/orin-bench"; S="$B/tiers2"; H="$B/history"
R="$HOME/orin-qwen4"
URL="http://127.0.0.1:8082"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/ESSAY_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
stop_llama() { pkill -f llama-server 2>/dev/null; sleep 3; }

log "start"
stop_orin; stop_llama

for TIER in q4km q4_compact q4_compact_h4; do
  log "$TIER-server-start"
  ( cd "$R" && MODEL=$TIER EFFORT=off PORT=8082 bash bin/start-server.sh \
      > "$S/$TIER-essay-server.log" 2>&1 & )
  if ! wait_health "$URL"; then log "$TIER-HEALTH-FAIL"; stop_orin; continue; fi
  log "$TIER-essay"
  python3 "$R/bench/jetson_sweep/essay_regen.py" --url "$URL" --engine "orin-$TIER" \
      --out "$H/essay16-$TIER.jsonl" > "$S/$TIER-essay.log" 2>&1 || log "$TIER-essay-FAIL"
  stop_orin
  log "$TIER-done"
done

log "llama-server-start"
( cd "$R/bench/niah" && PORT=8081 LOG="$B/llama-server-essay.log" bash start_llama.sh \
    > "$S/llama-essay-server.log" 2>&1 & )
if wait_health http://127.0.0.1:8081; then
  log "llama-essay"
  python3 "$R/bench/jetson_sweep/essay_regen.py" --url http://127.0.0.1:8081 --engine llama \
      --out "$H/essay16-llama.jsonl" > "$S/llama-essay.log" 2>&1 || log "llama-essay-FAIL"
else
  log "llama-HEALTH-FAIL"
fi
stop_llama

log "restore"
( cd "$R" && MODEL=q4_compact_h4 EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "$URL"; then log "done"; else log "RESTORE-FAIL"; fi
