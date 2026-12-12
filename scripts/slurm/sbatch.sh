#!/bin/bash
# Submit a job script with the site settings: sbatch.sh [sbatch options] <script>.sbatch
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=$HERE/env.sh
[ -f "$ENV" ] || {
  echo "missing $ENV: copy scripts/slurm/env.example.sh to env.sh and fill in the site values"
  exit 2
}
source "$ENV"
[ $# -ge 1 ] && [ -f "${@: -1}" ] || {
  echo "usage: scripts/slurm/sbatch.sh [sbatch options] scripts/slurm/<folder>/<script>.sbatch (the script last)"
  exit 2
}

# Default log file and partition, unless given on the command line.
SCRIPT=${@: -1}
NAME=$(basename "$SCRIPT" .sbatch)
DIR=$(basename "$(dirname "$SCRIPT")")
[ "$DIR" = slurm ] || NAME=${DIR}_$NAME
OUT=()
case " $* " in
  *" --output"* | *" -o "*) ;;
  *)
    OUT=(--output="$ROOT/logs/${NAME}_%j.log")
    ;;
esac
mkdir -p "$ROOT/logs"
PART=()
case " $* " in
  *" --partition"* | *" -p "*) ;;
  *)
    [ -n "${PARTITION:-}" ] && PART=(--partition="$PARTITION")
    ;;
esac

# Before submitting, check that the benchmark's simulator environment can be imported.
BENCH=${BENCH:-robocasa}
if [ "$DIR" != setup ]; then
  BVENV=$(PYTHONPATH=$ROOT/plami python3 -m plami.sim.benchmarks "$BENCH" venv) && \
    BPKG=$(PYTHONPATH=$ROOT/plami python3 -m plami.sim.benchmarks "$BENCH" package) && \
    BLAUNCH=$(PYTHONPATH=$ROOT/plami python3 -m plami.sim.benchmarks "$BENCH" sim_launch) || exit 2
  if [ -n "$BLAUNCH" ]; then
    [ -x "$ROOT/plami/$BLAUNCH" ] || {
      echo "benchmark $BENCH: launcher $ROOT/plami/$BLAUNCH is missing or not executable; nothing submitted"
      exit 2
    }
    "$ROOT/plami/$BLAUNCH" -c "import $BPKG" > /dev/null 2>&1 || {
      echo "benchmark $BENCH: $BLAUNCH cannot import $BPKG (the row's simulator package); nothing submitted"
      exit 2
    }
  else
    GSIF=${PLAMI_SIF:-$BASE_SIF}
    [ -z "${PLAMI_SIF:-}" ] && [ -f "$ROOT/plami_gl.sif.ok" ] && GSIF=$ROOT/plami_gl.sif
    [ -f "$ROOT/$BVENV/bin/activate" ] || {
      echo "benchmark $BENCH: simulator venv $ROOT/$BVENV is missing; nothing submitted"
      exit 2
    }
    singularity exec $BIND "$GSIF" bash -c \
      "unset PYTHONPATH; source $ROOT/$BVENV/bin/activate && python -c 'import $BPKG'" > /dev/null 2>&1 || {
      echo "benchmark $BENCH: $ROOT/$BVENV cannot import $BPKG (the row's simulator package); nothing submitted"
      exit 2
    }
  fi
fi
exec sbatch --account="$ACCOUNT" --export=ALL,PLAMI_ENV="$ENV" "${PART[@]}" "${OUT[@]}" "$@"
