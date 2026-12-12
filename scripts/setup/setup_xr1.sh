#!/bin/bash
# Environment and checkpoint for the Xiaomi-Robotics-1 policy server (RoboCasa365).
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
SIF=$ROOT/plami_gl.sif
mkdir -p "$ROOT"/{hf,tmp}
export TMPDIR="$ROOT/tmp" HF_HOME="$ROOT/hf"
[ -d "$ROOT/venv_policy" ] || singularity exec $BIND "$SIF" bash -c \
  "unset PIP_CONSTRAINT; python -m venv --system-site-packages --without-pip $ROOT/venv_policy && $ROOT/venv_policy/bin/python -m pip install -q --ignore-installed pip"

# The image's own PyTorch stays in use: its site-packages folder is appended to the environment's path.
BASE_SP=$(singularity exec $BIND "$SIF" python -c 'import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)))')
singularity exec $BIND "$SIF" bash -c "
  set -e; unset PYTHONPATH PIP_CONSTRAINT; source $ROOT/venv_policy/bin/activate
  echo $BASE_SP > \$(python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')/container_site.pth
  pip install --no-cache-dir transformers==4.57.1 'huggingface_hub<1.0' accelerate
  python -c \"from huggingface_hub import snapshot_download as d; print(d('XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365', local_dir='$ROOT/hf/xiaomi_rc365'))\"
  python -c 'import torch, transformers; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)'
"
echo "== $(date) SETUP_XR1_DONE"
