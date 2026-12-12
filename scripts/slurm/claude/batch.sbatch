#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G
#SBATCH --time=08:00:00
#SBATCH --job-name=plami_claude_batch
# Claude Code on a task list, K episodes at a time.
# LIST=<task list> TOOLSET=<toolset> CFG=<label> [K=4] [MODEL=<id>] [BENCH=robovolo] scripts/slurm/sbatch.sh scripts/slurm/claude/batch.sbatch
set -uo pipefail
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
source $ROOT/plami/scripts/slurm/job_common.sh

# Settings: environment variables, with defaults.
LIST=${LIST:?LIST is required: a task list, e.g. $BENCH_TASKS/target50.txt}
K=${K:-4}
MODEL=${MODEL:-claude-opus-5-5}
SPLIT=${SPLIT:-${BENCH_SPLITS%% *}}
ROBOT=${ROBOT:-$BENCH_ROBOT}
SHARD=${SHARD:-1/1}
MAXMIN=${MAXMIN:-120}
export MAXMIN
[ -n "${TOOLSET:-}" ] || {
  echo "TOOLSET is required"
  exit 2
}
CFG=${CFG:-}
MODEL_TAG=${MODEL_TAG:-claude}
SET=${SET:-$(basename $LIST .txt)}
cd $ROOT/plami
source scripts/slurm/claude/boxed_episode.sh

# Register the run, then run the list.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset $TOOLSET --cfg "$CFG" --set $SET ${DATE:+--date $DATE} $POLICY_ARGS ${SPLIT:+--split $SPLIT} --bench $BENCH \
      --model-id $MODEL --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION --wall-cap-min $MAXMIN --loop "{\"agent\":\"claude-code\",\"auto_compact_window\":278000,\"max_turns\":500,\"tool_search\":false,\"concurrency\":$K}") || exit 2
cp $LIST $OUT/tasks.txt
echo "node $(hostname)  $(date)  list=$LIST shard=$SHARD run=$OUT K=$K model=$MODEL split=$SPLIT cores=${SLURM_CPUS_PER_TASK:-?} gpus=${SLURM_GPUS_ON_NODE:-0}"
hash_tree > $OUT/integrity_before_$SLURM_JOB_ID.txt
claude_setup || exit 2
export ROOT SIF BIND OUT MODEL TOOLSET SPLIT ROBOT POLICY POLICY_ENV AUTH
run_list claude_episode 3 "model access or auth down?" || exit 3
