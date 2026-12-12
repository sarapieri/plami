#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=60G
#SBATCH --time=04:30:00
#SBATCH --job-name=plami_claude
# One Claude Code episode.
# TOOLSET=<toolset> CFG=<label> [TASK=OpenDrawer] [SEED=0] [MODEL=<id>] [BENCH=robovolo] scripts/slurm/sbatch.sh scripts/slurm/claude/episode.sbatch
set -uo pipefail
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
source $ROOT/plami/scripts/slurm/job_common.sh

# Settings: environment variables, with defaults.
TASK=${TASK:-OpenDrawer}
SEED=${SEED:-0}
MODEL=${MODEL:-claude-opus-5-5}
SPLIT=${SPLIT:-${BENCH_SPLITS%% *}}
ROBOT=${ROBOT:-$BENCH_ROBOT}
MAXMIN=${MAXMIN:-120}
export MAXMIN
[ -n "${TOOLSET:-}" ] || {
  echo "TOOLSET is required"
  exit 2
}
CFG=${CFG:-}
MODEL_TAG=${MODEL_TAG:-claude}
SET=${SET:-$(echo $TASK | tr A-Z a-z)}
PORT=$BASE_PORT
cd $ROOT/plami
source scripts/slurm/claude/boxed_episode.sh

# Register the run, then run the episode.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset $TOOLSET --cfg "$CFG" --set $SET ${DATE:+--date $DATE} $POLICY_ARGS ${SPLIT:+--split $SPLIT} --bench $BENCH \
      --model-id $MODEL --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION --wall-cap-min $MAXMIN --loop "{\"agent\":\"claude-code\",\"auto_compact_window\":278000,\"max_turns\":500,\"tool_search\":false}") || exit 2
EP=$OUT/${TASK}_s$SEED
if [ -s $EP/verdict.json ]; then
  echo "episode $EP already exists: pick another CFG or DATE, or delete it"
  exit 3
fi
echo "node $(hostname)  $(date)  task=$TASK seed=$SEED model=$MODEL split=$SPLIT run=$OUT"
hash_tree > $OUT/integrity_before_$SLURM_JOB_ID.txt
K=1
claude_setup || exit 2
export ROOT SIF BIND OUT MODEL TOOLSET SPLIT ROBOT POLICY POLICY_ENV AUTH
claude_episode $TASK $SEED $PORT
[ -n "$POLICY_PID" ] && kill $POLICY_PID 2> /dev/null
singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.stats.results --root $ROOT/runs --run $(basename $OUT)"
integrity_after
cat $EP/verdict.json 2> /dev/null
echo "== done $(date)"
