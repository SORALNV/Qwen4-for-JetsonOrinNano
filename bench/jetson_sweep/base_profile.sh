#!/usr/bin/env bash
# base_profile.sh — q4_compact 現行HEADのベースライン計測 (最適化前の基準点)。
# 1) CLI --profile ×3 (192tok greedy)  2) score-reference vs ref16k (品質ゲート+ステップ内訳)
# 終了後、日用サーバー (q4_compact, EFFORT=low) を復旧。
set -u
B="$HOME/orin-bench"; S="$B/opt3"; H="$B/history"
R="$HOME/orin-qwen4"
Q="$HOME/models/qwen4-orin"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/OPT3_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
PROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"

log "start"
stop_orin

for i in 1 2 3; do
  log "base-profile-$i"
  "$R/orin-qwen4" -m "$Q/q4_compact" -p "$PROMPT" -n 192 --ctx 16384 --reserve-mb 850 --temp 0 \
      --profile > "$S/base-profile-$i.log" 2>&1 || log "base-profile-$i-FAIL"
done

if [ -f "$S/ref16k.bin" ]; then
  log "base-scoreref"
  ( cd "$R" && ./score-reference "$Q/q4_compact" "$S/ref16k.bin" --slots 2048 \
      > "$H/scoreref16k-q4_compact-base3.log" 2>&1 ) || log "base-scoreref-FAIL"
  log "base-scoreref-done"
fi

log "restore"
( cd "$R" && MODEL=q4_compact EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "http://127.0.0.1:8082"; then log "done"; else log "RESTORE-FAIL"; fi
