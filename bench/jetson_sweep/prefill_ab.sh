#!/usr/bin/env bash
# prefill_ab.sh — occupancy修正のA/B: prefill 15kトークン摂取速度 + decode品質(テキスト一致)。
set -u
B="$HOME/orin-bench"; S="$B/opt3"; R="$HOME/orin-qwen4"; Q="$HOME/models/qwen4-orin"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/OPT3_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }

PROMPT="$(head -c 62000 $HOME/models/wiki.test.raw)"
DPROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"

log "prefill-ab-start"
stop_orin

run() { # tag binary
  local tag="$1"; local bin="$2"
  log "pf-$tag"
  for i in 1 2 3; do
    "$bin" -m "$Q/q4_compact" -p "$PROMPT" -n 16 --ctx 16384 --reserve-mb 850 \
        --temp 0 --profile > "$S/pf-$tag-$i.log" 2>&1
    grep -h "Prompt:" "$S/pf-$tag-$i.log" | sed "s/^/[$tag-$i] /"
  done
  # decode テキスト (bit一致確認用)
  "$bin" -m "$Q/q4_compact" -p "$DPROMPT" -n 96 --ctx 16384 --reserve-mb 850 \
      --temp 0 > "$S/pf-$tag-decode.log" 2>&1
  sed -n '/^===/,$p' "$S/pf-$tag-decode.log" | md5sum | cut -c1-16 | xargs echo "[$tag decode-md5]"
}

run base  "$R/orin-qwen4-base"
run fixed "$R/orin-qwen4"

log "restore"
( cd "$R" && MODEL=q4_compact CTX=32768 EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "http://127.0.0.1:8082"; then log "done"; else log "RESTORE-FAIL"; fi
