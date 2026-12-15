#!/usr/bin/env bash
# upload.sh — hf-upload/ の内容を Hugging Face Hub にアップロードする。
# 使い方:
#   export HF_TOKEN=hf_xxx          # 書き込み権限つきトークン
#   export HF_REPO=SORALNV/Qwen4-Q4-for-JetsonOrinNano   # Hugging FaceモデルID
#   bash upload.sh
# 必要: huggingface_hub (python3 -m venv ~/.vibe/venvs/hf に導入済み)
set -eu
: "${HF_TOKEN:?HF_TOKEN を設定してください}"
: "${HF_REPO:?HF_REPO を設定してください (例: SORALNV/Qwen4-Q4-for-JetsonOrinNano)}"
PY="${PY:-$HOME/.vibe/venvs/hf/bin/python}"

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
JETSON_DENSE="jetson:models/qwen4-orin"
STAGE="${TMPDIR:-/tmp}/hf-orin-qwen4"
mkdir -p "$STAGE"

echo "[1/4] dense ファイルを jetson から取得 (約 2.9 GB)..."
rsync -a --progress "$JETSON_DENSE/q4_compact.orin_dense" "$STAGE/"
rsync -a --progress "$JETSON_DENSE/q4_compact_h4.orin_dense" "$STAGE/"

echo "[2/4] チェックサム作成..."
( cd "$STAGE" && sha256sum q4_compact.orin_dense q4_compact_h4.orin_dense > SHA256SUMS )

echo "[3/4] モデルカード配置..."
cp "$SRC_DIR/README.md" "$STAGE/README.md"

echo "[4/4] アップロード先: https://huggingface.co/$HF_REPO"
"$PY" - "$HF_REPO" "$STAGE" <<'PY'
import sys
from huggingface_hub import HfApi
repo, stage = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=stage, commit_message="Add q4_compact / q4_compact_h4 dense tiers")
print("done:", f"https://huggingface.co/{repo}")
PY
