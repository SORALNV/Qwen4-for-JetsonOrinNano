#!/usr/bin/env bash
# spec_ab2.sh — spec prefetch の A/B 再実行 (env オプション解析問題を修正)。
set -u
B="$HOME/orin-bench"; S="$B/opt3"; R="$HOME/orin-qwen4"; Q="$HOME/models/qwen4-orin"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/OPT3_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
PROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"
BASE=(-m "$Q/q4_compact" -p "$PROMPT" -n 192 --ctx 16384 --reserve-mb 850 --temp 0 --profile)

log "spec-ab2-start"
stop_orin

run() { # tag cmd...
  local tag="$1"; shift
  log "ab2-$tag"
  "$@" > "$S/ab2-$tag.log" 2>&1
  grep -h "Generation\|Breakdown\|GPU Cache" "$S/ab2-$tag.log" | sed "s/^/[$tag] /"
}

run pf1   "$R/orin-qwen4" "${BASE[@]}" --prefetch 1
run pf1b  "$R/orin-qwen4" "${BASE[@]}" --prefetch 1
run pf2   "$R/orin-qwen4" "${BASE[@]}" --prefetch 2
run pf2b  "$R/orin-qwen4" "${BASE[@]}" --prefetch 2
run pf2l1 env ORIN_LRU_INSERT=1 "$R/orin-qwen4" "${BASE[@]}" --prefetch 1
run pf2l1b env ORIN_LRU_INSERT=1 "$R/orin-qwen4" "${BASE[@]}" --prefetch 1

log "restore"
( cd "$R" && MODEL=q4_compact EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "http://127.0.0.1:8082"; then log "done"; else log "RESTORE-FAIL"; fi
