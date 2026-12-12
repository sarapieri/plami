#!/bin/bash
# Isaac Sim requires an NVIDIA GPU.
# Run the Isaac container's Python: sim_isaac.sh <python arguments...>
source "$(dirname "$0")/env.sh"
: "${ISAAC_SIF:?scripts/slurm/env.sh: ISAAC_SIF = the Isaac Lab container image}"
ROBOLAB_DIR=${ROBOLAB_DIR:-$ROOT/RoboLab}

# Per-job cache, data and log folders for Isaac Sim.
H=${ISAAC_HOME:-$ROOT/home_isaac60}
mkdir -p $H/kitcache $H/job
J=$(mktemp -d -p $H/job ${SLURM_JOB_ID:-x}.XXX)
mkdir -p $J/kitdata $J/kitlogs $J/tmp

# Make the host's NGX library available in the container.
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
D=$ROOT/nvextra_$V
[ -n "$V" ] && [ ! -f $D/libnvidia-ngx.so.1 ] && [ -f /usr/lib64/libnvidia-ngx.so.$V ] && {
  mkdir -p $D
  cp -n /usr/lib64/libnvidia-ngx.so.$V $D/ && ln -sfn libnvidia-ngx.so.$V $D/libnvidia-ngx.so.1
}
BINDS="$ROBOLAB_DIR:/workspace/robolab,$H/kitcache:/isaac-sim/kit/cache,$J/kitdata:/isaac-sim/kit/data,$J/kitlogs:/isaac-sim/kit/logs,$ROOT"
exec apptainer exec --nv --home $H --bind "$BINDS" "$ISAAC_SIF" bash -c '
  unset CONDA_PREFIX DISPLAY
  export HOME='"$H"' TMPDIR='"$J"'/tmp OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y HEADLESS=1
  export MUJOCO_GL=disable
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GIT_PYTHON_REFRESH=quiet PYTHONUNBUFFERED=1
  NGXDIR='"$D"'; [ -f $NGXDIR/libnvidia-ngx.so.1 ] && export LD_LIBRARY_PATH=$NGXDIR:$LD_LIBRARY_PATH
  export PYTHONPATH='"$H"'/.local/lib/python3.12/site-packages:'"$ROOT"'/plami:/workspace/robolab${PYTHONPATH:+:$PYTHONPATH}
  cd '"$ROOT"'/plami && exec /workspace/isaaclab/_isaac_sim/python.sh "$@"' bash "$@" < /dev/null
