#!/bin/bash
# Settings common to every job script. Sourced after env.sh.
: "${ROOT:?source the site file first (the job scripts get it through PLAMI_ENV)}"

# Container image and RoboCasa assets (a squashfs image when one was built).
SIF=${PLAMI_SIF:-$ROOT/plami_gl.sif}
ASSETS=$ROOT/src/robocasa/robocasa/models/assets
[ -f $ROOT/assets_robocasa.sqsh.ok ] && BIND="$BIND -B $ROOT/assets_robocasa.sqsh:$ASSETS:image-src=/" \
  && echo "assets: squashfs image" || echo "assets: extracted folder"

# Whether the toolset uses the policy.
POLICY_ON=0
[ -n "${TOOLSET:-}" ] && {
  POLICY_ON=$(python3 -c "import sys; sys.path.insert(0, '$ROOT/plami'); from plami.tools import toolsets; print(1 if toolsets.flags('$TOOLSET')['policy'] else 0)") || \
    exit 2
}

# Benchmark settings, read from plami/sim/benchmarks.py.
BENCH=${BENCH:-robocasa}
export BENCH

bench() { PYTHONPATH=$ROOT/plami python3 -m plami.sim.benchmarks $BENCH $1; }
BENCH_SIM=$(bench sim) && BENCH_ROBOT=$(bench robot) && BENCH_POLICY=$(bench policy) \
  && BENCH_TASKS=$(bench tasks) && BENCH_SPLITS=$(bench splits) \
  && BENCH_VIEWS=$(bench views) && BENCH_POSES=$(bench poses) \
  && BENCH_JOINTS=$(bench joints) && BENCH_STROKE=$(bench stroke) \
  && BENCH_IMAGE_SIZE=$(bench image_size) && BENCH_BOX_TIMEOUT=$(bench box_timeout) \
  && BENCH_VENV=$(bench venv) && BENCH_LAUNCH=$(bench sim_launch) \
  || exit 2
if [ -n "$BENCH_LAUNCH" ]; then
  export PLAMI_SIM_PYTHON=$ROOT/plami/$BENCH_LAUNCH
else
  export PLAMI_SIM_PYTHON=$ROOT/$BENCH_VENV/bin/python
fi
POLICY_NAME=${POLICY_NAME:-$BENCH_POLICY}
export BENCH_SIM BENCH_ROBOT BENCH_POLICY BENCH_TASKS BENCH_SPLITS BENCH_VIEWS BENCH_POSES BENCH_JOINTS BENCH_STROKE \
  BENCH_IMAGE_SIZE BENCH_BOX_TIMEOUT BENCH_VENV BENCH_LAUNCH POLICY_NAME
POLICY_ARGS=""
[ "$POLICY_ON" = 1 ] && POLICY_ARGS="--policy $POLICY_NAME"

# Software rendering by default; egl renders on the GPU.
export TMPDIR=$ROOT/tmp MUJOCO_GL=${MUJOCO_GL:-osmesa}
export PYTHONHASHSEED=0
export GPU_VISIBLE_VAR=${GPU_VISIBLE_VAR:-CUDA_VISIBLE_DEVICES}

# Ports derived from the job id, so that jobs on one node do not collide.
BASE_PORT=$((12000 + (SLURM_JOB_ID % 20) * 1000))
VLLM_PORT=$((8000 + SLURM_JOB_ID % 50))
export POLICY_PORT=$((10086 + SLURM_JOB_ID % 500))
