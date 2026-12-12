#!/bin/bash
# Download the Qwen model weights; the Qwen jobs then run offline.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
SIF=$BASE_SIF
export HF_HOME="$ROOT/hf" HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p "$HF_HOME"
echo "== $(date) start"
singularity exec $BIND "$SIF" bash -c "
  (command -v hf >/dev/null && hf download Qwen/Qwen3.8-27B) || huggingface-cli download Qwen/Qwen3.8-27B
"
du -shL "$HF_HOME"/hub/models--Qwen--Qwen3.8-27B/snapshots
echo "== $(date) DONE"
