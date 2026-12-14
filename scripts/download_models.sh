#!/usr/bin/env bash
# Download model weights into ./models/<name>/ on a machine that can reach Hugging Face (or a mirror), then copy the
# folder to the GPU server if the server itself cannot (rsync -a models/<name> <server>:<repo>/models/).
#
#   bash scripts/download_models.sh                 # default: Qwen3.8-27B (~55 GB)
#   bash scripts/download_models.sh qwen3.5-9b      # smaller, faster (~19 GB)
#   bash scripts/download_models.sh gemma4-31b      # Gemma 4 31B IT (~62 GB, accept the license on its HF page first)
#   bash scripts/download_models.sh Qwen/Qwen3.8-27B-FP8   # any Hugging Face id
#
# Company mirror of Hugging Face:  HF_ENDPOINT=https://<hf-mirror> bash scripts/download_models.sh
# Gated models (Gemma):            HF_TOKEN=hf_xxx bash scripts/download_models.sh gemma4-31b
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-qwen3.8-27b}" in
  qwen3.8-27b) ID=Qwen/Qwen3.8-27B ;;
  qwen3.5-9b)  ID=Qwen/Qwen3.5-9B ;;
  gemma4-31b)  ID=google/gemma-4-31B-it ;;
  */*)         ID="$1" ;;
  *) echo "unknown model '$1' (qwen3.8-27b | qwen3.5-9b | gemma4-31b | <hf id>)"; exit 2 ;;
esac
NAME="${ID##*/}"
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if ! "$PY" -c "import huggingface_hub" 2>/dev/null; then
  echo "huggingface_hub missing: run bash scripts/setup.sh first (or: $PY -m pip install huggingface_hub)"; exit 1
fi
echo "Downloading $ID -> models/$NAME  (resumable: run again if it stops)"
"$PY" - "$ID" "models/$NAME" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py", "*.tiktoken"])
PY
ls -la "models/$NAME" | head
echo "Done. Restart the GUI: the model appears in the model list as '$NAME'."
