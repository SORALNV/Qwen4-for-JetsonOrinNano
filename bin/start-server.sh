#!/usr/bin/env bash
# =============================================================================
#  start-server.sh — Start orin-server (Jetson Orin Qwen4-35B-A3B Q4 engine)
#
#  Environment overrides:
#    MODEL=q4_compact   (default; or q4km / expQ3 / expQ2)
#    PORT=8082          (default)
#    HOST=127.0.0.1     (default; use 0.0.0.0 to expose on LAN)
#    CTX=12288          (default; lower = more GPU expert-cache slots = faster decode)
#    EFFORT=low         (default: off | low | high)
#    RESERVE_MB=850     (default OS + Pi Node.js reserve; lower = bigger expert cache but higher OOM risk)
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-q4_compact}"
MODEL_PATH="${MODEL_PATH:-$HOME/models/qwen4-orin/$MODEL}"
PORT="${PORT:-8082}"
HOST="${HOST:-127.0.0.1}"
CTX="${CTX:-12288}"
EFFORT="${EFFORT:-low}"
RESERVE_MB="${RESERVE_MB:-850}"
TEMP="${TEMP:-0.6}"
LOG="$ROOT/server.log"
PIDFILE="$ROOT/orin-server.pid"

if [ "$MODEL" = "q4km" ]; then
  MODEL_ID="${MODEL_ID:-qwen4-35b-q4km}"
else
  MODEL_ID="${MODEL_ID:-qwen4-35b-q4}"
fi

if curl -fs "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[orin-server] Already running on http://127.0.0.1:${PORT}"
  curl -fs "http://127.0.0.1:${PORT}/health"
  echo ""
  exit 0
fi

if [ ! -x "$ROOT/orin-server" ]; then
  echo "Error: $ROOT/orin-server not found. Run 'make orin-server' in $ROOT." >&2
  exit 1
fi

if [ ! -f "${MODEL_PATH}.orin_dense" ]; then
  echo "Error: Model not found at ${MODEL_PATH}.orin_dense" >&2
  exit 1
fi

echo "[orin-server] Starting model=$MODEL ($MODEL_ID) ctx=$CTX effort=$EFFORT port=$PORT..." >&2
nohup "$ROOT/orin-server" \
  -m "$MODEL_PATH" \
  --model-id "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --ctx "$CTX" \
  --reserve-mb "$RESERVE_MB" \
  --effort "$EFFORT" \
  --temp "$TEMP" \
  > "$LOG" 2>&1 < /dev/null &
SRV_PID=$!
echo "$SRV_PID" > "$PIDFILE"

for _ in $(seq 1 60); do
  if curl -fs "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[orin-server] Ready (PID=$SRV_PID): $(curl -fs "http://127.0.0.1:${PORT}/health")" >&2
    exit 0
  fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "[orin-server] Process exited unexpectedly. Tail of $LOG:" >&2
    tail -n 20 "$LOG" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  sleep 0.5
done

echo "[orin-server] Timed out waiting for /health. Check $LOG" >&2
exit 1
