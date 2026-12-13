#!/usr/bin/env bash
# age_ab.sh — ORIN_EVICT_AGE aging の A/B + 生成テキスト一致確認 (数値不変の検証)。
set -u
B="$HOME/orin-bench"; S="$B/opt3"; R="$HOME/orin-qwen4"; Q="$HOME/models/qwen4-orin"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/OPT3_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
PROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"

log "age-ab-start"
stop_orin

run() { # tag extra-env...
  local tag="$1"; shift
  log "age-$tag"
  env "$@" "$R/orin-qwen4" -m "$Q/q4_compact" -p "$PROMPT" -n 192 --ctx 16384 \
      --reserve-mb 850 --temp 0 --profile > "$S/age-$tag.log" 2>&1
  grep -h "Generation\|Breakdown\|GPU Cache" "$S/age-$tag.log" | sed "s/^/[$tag] /"
}

run age0a
run age0b
run age24  ORIN_EVICT_AGE=24
run age24b ORIN_EVICT_AGE=24
run age48  ORIN_EVICT_AGE=48
run age48b ORIN_EVICT_AGE=48
run age96  ORIN_EVICT_AGE=96
run age96b ORIN_EVICT_AGE=96

# 生成テキスト一致確認 (キャッシュポリシーは結果に影響しないはず)
log "age-text-diff"
for f in age-age0a age-age24 age-age48 age-age96; do
  sed -n '/^===/,$p' "$S/$f.log" 2>/dev/null | md5sum | cut -c1-12 | xargs echo "$f:"
done

log "restore"
( cd "$R" && MODEL=q4_compact EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "http://127.0.0.1:8082"; then log "done"; else log "RESTORE-FAIL"; fi
