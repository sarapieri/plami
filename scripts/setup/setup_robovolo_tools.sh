#!/bin/bash
# Tool-server environment for RoboVoLo, with a check of the Isaac container's Python.
set -euo pipefail
source "$(dirname "$0")/../slurm/env.sh"
SIF=${PLAMI_SIF:-$ROOT/plami_gl.sif}
H=${ISAAC_HOME:-$ROOT/home_isaac60}
UV=${UV:-$ROOT/bin/uv}
mkdir -p "$ROOT"/{runs,logs,tmp,tools}
export TMPDIR=$ROOT/tmp APPTAINER_CACHEDIR=$ROOT/tmp/apptainer_cache APPTAINER_TMPDIR=$ROOT/tmp \
  UV_CACHE_DIR=$ROOT/uv_cache UV_PYTHON_INSTALL_DIR=$ROOT/tools/python
echo "== $(date) box image $SIF"
[ -f "$SIF" ] || apptainer pull "$SIF" docker://python:3.12-bookworm
echo "== $(date) tool venv $ROOT/venv on uv's standalone python 3.12 ($UV_PYTHON_INSTALL_DIR)"
[ -x "$UV" ] || {
  echo "uv not found at $UV (put it there or set UV)"
  exit 2
}
if [ -x $ROOT/venv/bin/python ] && ! $ROOT/venv/bin/python -c "import sys" 2> /dev/null; then
  echo "$ROOT/venv exists but its python does not run on the host (a RoboCasa365 environment?): use a separate ROOT for RoboVoLo"
  exit 2
fi
[ -x $ROOT/venv/bin/python ] || {
  $UV python install 3.12 && $UV venv --python 3.12 --python-preference only-managed $ROOT/venv
}
readlink -f $ROOT/venv/bin/python | grep -q "^$ROOT/tools/python/" || {
  echo "the venv's python is $(readlink -f $ROOT/venv/bin/python), not uv's managed one under $ROOT/tools/python: rm -rf $ROOT/venv and rerun"
  exit 2
}
$UV pip install --python $ROOT/venv/bin/python -q "mcp==1.30.0" httpx jsonschema websockets numpy scipy pillow \
  opencv-python-headless imageio
$ROOT/venv/bin/python -c \
  'import mcp, httpx, jsonschema, websockets, numpy, scipy, PIL, cv2, imageio, sys; print("tool venv ok on the host:", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "cv2", cv2.__version__)'
( cd $ROOT/plami && $ROOT/venv/bin/python -c 'from plami.tools import toolsets; from plami.sim import benchmarks; print("plami imports ok")' )
apptainer exec --contain -B $ROOT "$SIF" $ROOT/venv/bin/python -c \
  'import mcp, cv2; print("tool venv ok inside the box image")'
echo "== $(date) mujoco for the Isaac python"
apptainer exec --home $H -B $ROOT "$ISAAC_SIF" bash -c "
  unset PYTHONPATH CONDA_PREFIX; export HOME=$H
  /workspace/isaaclab/_isaac_sim/python.sh -m pip install --user -q mujoco
  PYTHONPATH=$H/.local/lib/python3.12/site-packages /workspace/isaaclab/_isaac_sim/python.sh -c 'import mujoco; print(\"mujoco\", mujoco.__version__, \"in the Isaac python\")'
" 2>&1 | grep -v "^\[" | grep -v "conda env"
echo "== $(date) claude: $("$CLAUDE_BIN" --version 2>/dev/null || echo 'NOT INSTALLED')"
echo "== $(date) SETUP_DONE"
