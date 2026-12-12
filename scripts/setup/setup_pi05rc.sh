#!/bin/bash
# Environment and checkpoint for the pi0.5 policy server (RoboCasa365). Requires JAX_SIF.
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
HERE=$(cd "$(dirname "$0")" && pwd)
COMMIT=ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8
CK=pi05_pretrain_human300/multitask_learning/75000
mkdir -p "$ROOT"/{src,logs,tmp,hf}
export TMPDIR="$ROOT/tmp" GIT_LFS_SKIP_SMUDGE=1
: "${JAX_SIF:?set JAX_SIF in env.sh: a container image with JAX for your GPU}"
OPENPI=$ROOT/src/rc_openpi
export UV_CACHE_DIR="$ROOT/tmp/uv_cache_openpi"
cd "$ROOT/src"
echo "== $(date) clone"
[ -d rc_openpi ] || git clone https://github.com/robocasa-benchmark/openpi.git rc_openpi
( cd rc_openpi && git checkout -q $COMMIT && git log -1 --format='rc_openpi %h %ad %s' --date=short )
DEPS=(augmax dm-tree einops equinox flatbuffers "flax==0.10.2" "fsspec[gcs]" "gcsfs==2025.3.0" "imageio[ffmpeg]" "jaxtyping==0.2.36" "accelerate>=1.10.0,<2.0.0" "av>=15.0.0,<16.0.0" "draccus==0.10.0" "ml_collections==1.0.0" numpydantic opencv-python "orbax-checkpoint==0.11.13" "pillow>=11.0.0,<13.0.0" "sentencepiece>=0.2.0" "datasets>=4.8.4,<5.0.0" "diffusers>=0.35.2,<0.36.0" "deepdiff>=8.6.2,<9.0.0" "multiprocess==0.70.19" "dill==0.4.1" tqdm-loggable typing-extensions tyro wandb filelock "beartype==0.19.0" treescope "transformers==4.53.2" rich polars "tensorstore==0.1.74" "chex==0.1.89" pytest pyyaml)
REQ=$ROOT/tmp/openpi_deps.txt
printf '%s\n' "${DEPS[@]}" > "$REQ"
echo "== $(date) venv_openpi (JAX container)"
singularity exec $BIND "$JAX_SIF" bash -c "
  set -e; unset PYTHONPATH PIP_CONSTRAINT
  [ -x $ROOT/venv_openpi/bin/python ] || { python3 -m venv --system-site-packages --without-pip $ROOT/venv_openpi && $ROOT/venv_openpi/bin/python -m pip install -q --ignore-installed pip; }
  source $ROOT/venv_openpi/bin/activate
  python -c 'import jax, jaxlib, numpy, ml_dtypes; print(\"jax\", jax.__version__, \"jaxlib\", jaxlib.__version__, \"numpy\", numpy.__version__, \"ml_dtypes\", ml_dtypes.__version__)' > $ROOT/tmp/openpi_pins.txt
  printf 'jax==%s\njaxlib==%s\nnumpy==%s\nml_dtypes==%s\n' \$(python -c 'from importlib.metadata import version as v; print(*(v(p) for p in (\"jax\", \"jaxlib\", \"numpy\", \"ml_dtypes\")))') > $ROOT/tmp/openpi_constraints.txt
  cat $ROOT/tmp/openpi_constraints.txt
  pip install --no-cache-dir -q -c $ROOT/tmp/openpi_constraints.txt torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
  pip install --no-cache-dir -q -c $ROOT/tmp/openpi_constraints.txt -r $REQ
  pip install --no-cache-dir -q --no-deps -e $OPENPI -e $OPENPI/packages/openpi-client
  pip install --no-cache-dir -q -c $ROOT/tmp/openpi_constraints.txt websockets msgpack jsonlines termcolor && pip install --no-cache-dir -q --no-deps lerobot==0.4.4
  python -c 'import jax, numpy, ml_dtypes, flax, orbax.checkpoint, torch, transformers; print(\"OPENPI_ENV jax\", jax.__version__, \"numpy\", numpy.__version__, \"ml_dtypes\", ml_dtypes.__version__, \"flax\", flax.__version__, \"torch\", torch.__version__, \"transformers\", transformers.__version__)'
"
echo "== $(date) checkpoint"
"$HERE/../slurm/venv.sh" -e pi05rc python -c "
from huggingface_hub import snapshot_download as d
print(d('robocasa/robocasa365_checkpoints', allow_patterns=['$CK/params/*', '$CK/params/**', '$CK/assets/*', '$CK/_CHECKPOINT_METADATA'], local_dir='$ROOT/hf/robocasa365_checkpoints'))
import openpi; print('openpi from', openpi.__file__)" 2>&1 | grep -v "^Fetching" | tail -5 || true
ln -sfn $ROOT/hf/robocasa365_checkpoints/$CK $ROOT/hf/pi05rc_75000
ls $ROOT/hf/pi05rc_75000 $ROOT/hf/pi05rc_75000/assets
du -shL $ROOT/hf/pi05rc_75000
echo "== $(date) SETUP_PI05RC_DONE"
