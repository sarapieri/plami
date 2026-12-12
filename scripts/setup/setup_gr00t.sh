#!/bin/bash
# Environment and checkpoint for the GR00T N1.5 policy server (RoboCasa365).
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
SIF=$ROOT/plami_gl.sif
COMMIT=9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10
mkdir -p "$ROOT"/{src,logs,tmp,hf}
export TMPDIR="$ROOT/tmp" GIT_LFS_SKIP_SMUDGE=1
cd "$ROOT/src"
echo "== $(date) clone"
[ -d gr00t15 ] || git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone \
  https://github.com/robocasa-benchmark/Isaac-GR00T.git gr00t15
( cd gr00t15 && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false checkout -q $COMMIT && git log -1 --format='gr00t15 %h %ad %s' --date=short )
echo "== $(date) venv_gr00t"
[ -d "$ROOT/venv_gr00t" ] || singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH PIP_CONSTRAINT; python -m venv --system-site-packages --without-pip $ROOT/venv_gr00t && $ROOT/venv_gr00t/bin/python -m pip install -q --ignore-installed pip"
BASE_SP=$(singularity exec $BIND "$SIF" python -c 'import os, torch; print(os.path.dirname(os.path.dirname(torch.__file__)))')
singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH PIP_CONSTRAINT; source $ROOT/venv_gr00t/bin/activate; echo $BASE_SP > \$(python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')/zz_container_packages.pth"
echo "== $(date) pip"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv_gr00t/bin/activate
  # the container's torch, torchvision, numpy and flash-attn stay (constraints); the repo's inference pins, without its training,
  # logging and export stack (wandb, tensorflow, onnx, tianshou, pytest) and without pytorch3d (unused: quaternion and 6D rotations are the repo's own)
  python -c 'from importlib.metadata import version as v; print(*(f\"{p}=={v(p)}\" for p in (\"torch\", \"torchvision\", \"numpy\")), sep=\"\n\")' > $ROOT/tmp/gr00t_constraints.txt
  cat $ROOT/tmp/gr00t_constraints.txt
  pip install --no-cache-dir -c $ROOT/tmp/gr00t_constraints.txt transformers==4.51.3 diffusers==0.30.2 peft==0.17.0 timm==1.0.14 albumentations==1.4.18 \
      kornia==0.7.4 dm-tree einops==0.8.1 'gymnasium==1.0.0' h5py hydra-core==1.3.2 omegaconf==2.3.0 numpydantic==1.6.7 'pydantic==2.10.6' \
      opencv-python-headless pandas pyarrow av imageio tyro accelerate pyzmq msgpack blessings typing_extensions huggingface-hub
  pip install --no-cache-dir --no-deps -e $ROOT/src/gr00t15
  python -c 'import sys; sys.modules[\"deepspeed\"] = None; import torch, transformers, flash_attn, gr00t.model.policy; print(\"torch\", torch.__version__, \"cuda_avail\", torch.cuda.is_available(), \"transformers\", transformers.__version__, \"flash_attn\", flash_attn.__version__)'
"
echo "== $(date) checkpoint"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv_gr00t/bin/activate
  export HF_HOME=$ROOT/hf
  python -c \"
from huggingface_hub import snapshot_download as d
p = d('robocasa/robocasa365_checkpoints', allow_patterns=['gr00t_n1-5/multitask_learning/checkpoint-120000/config.json',
      'gr00t_n1-5/multitask_learning/checkpoint-120000/model*', 'gr00t_n1-5/multitask_learning/checkpoint-120000/experiment_cfg/*'],
      local_dir='$ROOT/hf/robocasa365_checkpoints')
print(p)\"
  ln -sfn $ROOT/hf/robocasa365_checkpoints/gr00t_n1-5/multitask_learning/checkpoint-120000 $ROOT/hf/gr00t15_rc365
  ls $ROOT/hf/gr00t15_rc365 $ROOT/hf/gr00t15_rc365/experiment_cfg; du -shL $ROOT/hf/gr00t15_rc365
"
echo "== $(date) SETUP_GR00T_DONE"
