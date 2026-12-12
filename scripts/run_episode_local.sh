#!/bin/bash
# One RoboCasa365 episode on a single machine, without Slurm or containers.
# The agent runs WITHOUT the sandbox used by scripts/slurm: it could read this repository and the
# episode folder. Use the Slurm launchers for reported numbers.
#
# Needs: a Python environment with requirements.txt, robosuite and robocasa (see docs/setup.md),
#        the Claude Code CLI logged in, and a running policy server.
# usage: POLICY=host:port scripts/run_episode_local.sh <Task> <seed> <output folder>
#        The episode is written to <output folder>/<Task>_s<seed>/.
set -uo pipefail
TASK=${1:?task name, e.g. OpenDrawer}
SEED=${2:?seed}
OUT=${3:?output folder}
: "${POLICY:?POLICY=host:port of a running policy server (e.g. python -m plami.policy.xr1_server --model <checkpoint>)}"

# Settings (environment variables, with defaults).
export REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHON=${PYTHON:-python} PYTHONPATH=$REPO PYTHONHASHSEED=0 MUJOCO_GL=${MUJOCO_GL:-osmesa}
export BENCH=robocasa TOOLSET=plami MODEL=${MODEL:-claude-opus-5-5} MAXMIN=${MAXMIN:-120}
export POLICY POLICY_NAME=${POLICY_NAME:-xr1}

# Benchmark settings, read from plami/sim/benchmarks.py.
bench() { $PYTHON -m plami.sim.benchmarks $BENCH $1; }
export BENCH_SIM=$(bench sim) ROBOT=$(bench robot) BENCH_VIEWS=$(bench views) BENCH_POSES=$(bench poses)
export BENCH_JOINTS=$(bench joints) BENCH_STROKE=$(bench stroke)
SPLIT=$(bench splits)
export SPLIT=${SPLIT%% *}

# The policy server's description, passed to the tool server.
POLICY_ENV=$($PYTHON -c "import json; from plami.policy.backends import spec; print(json.dumps({**spec('$POLICY_NAME'), 'host': '${POLICY%%:*}', 'port': ${POLICY##*:}}))") || exit 2
export POLICY_ENV

mkdir -p "$OUT"
export OUT=$(cd "$OUT" && pwd) TOOL_PYTHON=$(command -v $PYTHON)
$PYTHON -m plami.agent.claude.run $TASK $SEED ${PORT:-12000} --local
