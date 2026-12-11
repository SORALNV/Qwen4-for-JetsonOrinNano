#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="$ROOT/orin-server.pid"

if [ -f "$PIDFILE" ]; then
  PID="$(cat "$PIDFILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    for _ in $(seq 1 20); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.2
    done
    echo "[orin-server] Stopped (PID=$PID)"
  fi
  rm -f "$PIDFILE"
else
  if killall -q orin-server 2>/dev/null; then
    echo "[orin-server] Stopped via killall"
  else
    echo "[orin-server] Not running"
  fi
fi
