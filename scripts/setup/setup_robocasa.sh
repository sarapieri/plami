#!/bin/bash
# Simulator environment: robosuite and robocasa at fixed versions, two patches, and the RoboCasa365 assets.
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
SIF=$ROOT/plami_gl.sif
[ -f "$SIF" ] || {
  echo "$SIF not found: build it first (scripts/slurm/sbatch.sh scripts/setup/build_container.sbatch)"
  exit 2
}
mkdir -p "$ROOT"/{src,hf,logs,runs,tmp}
export TMPDIR="$ROOT/tmp" HF_HOME="$ROOT/hf"
cd "$ROOT/src"
echo "== $(date) clone"
# robosuite 1.5.2, robocasa 1.0.1
ROBOSUITE_COMMIT=5ce6643
ROBOCASA_COMMIT=a9e152e
[ -d robosuite ] || {
  git clone https://github.com/ARISE-Initiative/robosuite.git && git -C robosuite checkout -q $ROBOSUITE_COMMIT
}
[ -d robocasa ] || {
  git clone https://github.com/robocasa/robocasa.git && git -C robocasa checkout -q $ROBOCASA_COMMIT
}
( cd robosuite && git log -1 --format='robosuite %h %ad' )
( cd robocasa && git log -1 --format='robocasa %h %ad' )
( cd robocasa && git apply --check $ROOT/plami/scripts/setup/robocasa_tmp_xml.patch 2> /dev/null && git apply $ROOT/plami/scripts/setup/robocasa_tmp_xml.patch && echo 'robocasa: temp-xml patch applied' || echo 'robocasa: temp-xml patch already applied or failed (check git diff in src/robocasa)' )
( cd robocasa && git apply --check $ROOT/plami/scripts/setup/robocasa_region_order.patch 2> /dev/null && git apply $ROOT/plami/scripts/setup/robocasa_region_order.patch && echo 'robocasa: region-order patch applied' || echo 'robocasa: region-order patch already applied or failed (check git diff in src/robocasa)' )
# Install and checks run from ROOT: in src/, the robosuite clone folder would shadow the installed package.
cd "$ROOT"
echo "== $(date) venv"
[ -d "$ROOT/venv" ] || singularity exec $BIND "$SIF" bash -c \
  "unset PIP_CONSTRAINT; python -m venv --system-site-packages --without-pip $ROOT/venv && $ROOT/venv/bin/python -m pip install -q --ignore-installed pip"
echo "== $(date) pip"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv/bin/activate
  pip install --no-cache-dir websockets httpx jsonschema 'mcp<2' openai pillow
  pip install --no-cache-dir -e $ROOT/src/robosuite
  # robocasa goes on the path through a .pth file: its editable install breaks setup_macros and the asset download
  pip uninstall -y -q robocasa 2>/dev/null || true
  echo $ROOT/src/robocasa > $ROOT/venv/lib/python3.12/site-packages/robocasa_repo.pth
  pip install --no-cache-dir numba scipy pygame pyyaml pynput tqdm termcolor imageio h5py lxml hidapi tianshou gymnasium opencv-python-headless
  pip install --no-cache-dir mujoco==3.3.1 numpy==2.2.5
  python -c 'import mujoco, numpy, robosuite, robocasa; print(\"mujoco\", mujoco.__version__, \"numpy\", numpy.__version__, \"robosuite\", robosuite.__file__)'
"
echo "== $(date) macros + assets"
singularity exec $BIND "$SIF" bash -c "
  unset PYTHONPATH PIP_CONSTRAINT
  source $ROOT/venv/bin/activate
  [ -f $ROOT/src/robocasa/robocasa/macros_private.py ] || python -m robocasa.scripts.setup_macros
  yes y | python -m robocasa.scripts.download_kitchen_assets
"
echo "== $(date) DONE"
