#!/usr/bin/env bash
# nod_ab.sh — O_DIRECT vs buffered (page cache) ミス読みの A/B。
# バッファド版は空きDRAMをページキャッシュとして再読ミスを吸収する。
# 品質はバイト一致(同じ重みバイトが同じスロットに入る)。生成テキストの一致も確認する。
set -u
B="$HOME/orin-bench"; S="$B/opt3"; R="$HOME/orin-qwen4"; Q="$HOME/models/qwen4-orin"
log() { echo "$(date '+%F %T') $*" >> "$B/SWEEP_LOG"; echo "$*" > "$B/OPT3_STATUS"; }
wait_health() { local i; for i in $(seq 1 300); do
  curl -fs "$1/health" >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
stop_orin() { pkill -f 'orin-server -m' 2>/dev/null; sleep 4;
  pkill -9 -f 'orin-server -m' 2>/dev/null; sleep 1; }
PROMPT="日本の技術の将来について、端末上AIの観点から述べてください。"
BASE=(-m "$Q/q4_compact" -p "$PROMPT" -n 192 --ctx 16384 --reserve-mb 850 --temp 0 --profile)

log "nod-ab-start"
stop_orin
sync; echo 3 > /tmp/dropcaches 2>/dev/null || sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true

run() { # tag extra-env...
  local tag="$1"; shift
  log "nod-$tag"
  env "$@" "$R/orin-qwen4" "${BASE[@]}" > "$S/nod-$tag.log" 2>&1
  grep -h "Generation\|Breakdown\|GPU Cache" "$S/nod-$tag.log" | sed "s/^/[$tag] /"
}

run oda    # O_DIRECT (現行) 1
run odb    # O_DIRECT (現行) 2
run nod1   ORIN_NO_ODIRECT=1
run nod1b  ORIN_NO_ODIRECT=1
run nod1c  ORIN_NO_ODIRECT=1
run odc    # O_DIRECT 確認用

# 生成テキスト一致確認
log "nod-text-diff"
for f in nod-oda nod-odb nod-nod1 nod-nod1b nod-nod1c; do
  sed -n '/^===/,$p' "$S/$f.log" 2>/dev/null | md5sum | cut -c1-16 | xargs echo "$f:"
done

log "restore"
( cd "$R" && MODEL=q4_compact EFFORT=low PORT=8082 bash bin/start-server.sh \
    >> "$B/daily-server.log" 2>&1 & )
if wait_health "http://127.0.0.1:8082"; then log "done"; else log "RESTORE-FAIL"; fi
