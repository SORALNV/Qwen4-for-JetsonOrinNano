#!/usr/bin/env bash
# =============================================================================
#  pi-orin.sh — Launch Pi Coding Agent on Jetson backed by orin-qwen4 (Q4)
#
#  Usage:
#    ~/orin-qwen4/bin/pi-orin.sh                       # Interactive TUI
#    ~/orin-qwen4/bin/pi-orin.sh -p "Create a script"  # Non-interactive run
#    ~/orin-qwen4/bin/pi-orin.sh --thinking off        # Zero-thinking fast mode
#    ~/orin-qwen4/bin/pi-orin.sh --thinking high       # Deep reasoning mode
#    MODEL=q4km ~/orin-qwen4/bin/pi-orin.sh            # Full lossless Q4_K_M
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8082}"

export PATH="$ROOT/pi-tools/node_modules/.bin:$PATH"
export PI_CODING_AGENT_DIR="$ROOT/.pi/agent"
export npm_config_cache="$ROOT/.npm-cache"

if ! command -v pi >/dev/null 2>&1; then
  echo "Error: pi not found in $ROOT/pi-tools/node_modules/.bin" >&2
  exit 1
fi

# Skip the model server for trivial CLI invocations (--version, --help, --list-models)
TRIVIAL=0
for a in "$@"; do
  case "$a" in
    --version|-v|--help|-h|--list-models) TRIVIAL=1; break ;;
  esac
done

# Auto-start orin-server if not running
if [ "$TRIVIAL" = "0" ] && ! curl -fs "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  "$ROOT/bin/start-server.sh"
fi

# Keep the Pi model catalog's contextWindow in sync with the running server
MODEL_CTX="$(curl -fs "http://127.0.0.1:${PORT}/health" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["ctx"])' 2>/dev/null || echo 16384)"
python3 - "$MODEL_CTX" <<PYEOF
import json, re, sys
path = "$ROOT/.pi/agent/models.json"
ctx = int(sys.argv[1])
src = open(path).read()
src = re.sub(r'"contextWindow":\s*\d+', f'"contextWindow": {ctx}', src)
open(path, "w").write(src)
PYEOF

if [ "${MODEL:-q4_compact}" = "q4km" ]; then
  DEFAULT_MODEL="orin/qwen4-35b-q4km"
else
  DEFAULT_MODEL="orin/qwen4-35b-q4"
fi

exec pi --model "$DEFAULT_MODEL" "$@"
