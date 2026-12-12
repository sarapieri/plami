#!/bin/bash
# Environment and checkpoint for the RLDX-1 policy server (RoboCasa365).
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
SIF=$ROOT/plami_gl.sif
COMMIT=ef05cd4ae634ff97d672d42275febbc0b92cc192
CKPT_REV=c53d0bc01f723dd536fe505d9a3dac25bacbe78a
mkdir -p "$ROOT"/{src,logs,tmp,hf}
export TMPDIR="$ROOT/tmp"
cd "$ROOT/src"
echo "== $(date) clone"
[ -d rldx1 ] || git clone https://github.com/RLWRLD/RLDX-1.git rldx1
( cd rldx1 && git checkout -q $COMMIT && git log -1 --format='rldx1 %h %ad %s' --date=short )
echo "== $(date) venv_rldx"
[ -d "$ROOT/venv_rldx" ] || singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH PIP_CONSTRAINT; python -m venv --system-site-packages --without-pip $ROOT/venv_rldx && $ROOT/venv_rldx/bin/python -m pip install -q --ignore-installed pip"
BASE_SP=$(singularity exec $BIND "$SIF" python -c 'import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)))')
singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH PIP_CONSTRAINT; source $ROOT/venv_rldx/bin/activate; echo $BASE_SP > \$(python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')/zz_container_packages.pth"
echo "== $(date) pip"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv_rldx/bin/activate
  # the container's torch, torchvision and numpy stay (constraints); the repo's other pins for inference, without its training and logging
  # stack (deepspeed, wandb, datasets, torchcodec) and without flash-attn (the container's ROCm build is used when it loads, else RLDX_ATTN_IMPL=sdpa)
  python -c 'from importlib.metadata import version as v; print(*(f\"{p}=={v(p)}\" for p in (\"torch\", \"torchvision\", \"numpy\")), sep=\"\n\")' > $ROOT/tmp/rldx_constraints.txt
  cat $ROOT/tmp/rldx_constraints.txt
  pip install --no-cache-dir -c $ROOT/tmp/rldx_constraints.txt transformers==4.57.0 diffusers==0.35.1 peft==0.17.1 tyro==0.9.17 dm-tree albumentations==1.4.18 \
      msgpack==1.1.0 msgpack-numpy==0.4.8 omegaconf==2.3.0 termcolor==3.2.0 lmdb av einops pandas scipy 'gymnasium==1.2.2' opencv-contrib-python-headless pyzmq \
      accelerate safetensors huggingface-hub pillow pyyaml
  pip install --no-cache-dir --no-deps --ignore-requires-python -e $ROOT/src/rldx1
  python -c 'import torch, transformers, rldx.policy.rldx_policy; print(\"torch\", torch.__version__, \"cuda_avail\", torch.cuda.is_available(), \"transformers\", transformers.__version__)'
"
echo "== $(date) checkpoint"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv_rldx/bin/activate
  export HF_HOME=$ROOT/hf
  python -c \"from huggingface_hub import snapshot_download as d; print(d('RLWRLD/RLDX-1-FT-RC365', revision='$CKPT_REV', local_dir='$ROOT/hf/rldx1_rc365'))\"
  python -c \"from huggingface_hub import snapshot_download as d; print(d('RLWRLD/RLDX-1-VLM', ignore_patterns=['*.safetensors', '*.bin', '*.pt']))\"
  du -sh $ROOT/hf/rldx1_rc365
"
echo "== $(date) SETUP_RLDX_DONE"
