#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G
#SBATCH --time=08:00:00
#SBATCH --job-name=plami_codex_batch
# Codex on a task list, K episodes at a time.
# LIST=<task list> TOOLSET=<toolset> CFG=<label> [K=3] [MODEL=<id>] [BENCH=robovolo] scripts/slurm/sbatch.sh scripts/slurm/codex/batch.sbatch
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
set -uo pipefail
source $ROOT/plami/scripts/slurm/job_common.sh

# Settings: environment variables, with defaults.
LIST=${LIST:?LIST is required: a task list, e.g. $BENCH_TASKS/abl15.txt}
K=${K:-3}
MODEL=${MODEL:-gpt-6.2-astra}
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
MODEL_TAG=${MODEL_TAG:-gpt}
SET=${SET:-$(basename $LIST .txt)}
cd $ROOT/plami
source scripts/slurm/codex/boxed_episode.sh

# Register the run, then run the list.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset $TOOLSET --cfg "$CFG" --set $SET ${DATE:+--date $DATE} $POLICY_ARGS ${SPLIT:+--split $SPLIT} --bench $BENCH \
      --model-id $MODEL --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION --wall-cap-min $MAXMIN \
      --loop "{\"agent\":\"codex-cli\",\"codex_version\":\"0.171.0\",\"reasoning_effort\":\"${CODEX_EFFORT:-model default (low)}\",\"tool_timeout_s\":$CODEX_TOOL_TIMEOUT_S,\"concurrency\":$K}") \
        || exit 2
cp $LIST $OUT/tasks.txt
echo "node $(hostname)  $(date)  list=$LIST shard=$SHARD run=$OUT K=$K model=$MODEL split=$SPLIT cores=${SLURM_CPUS_PER_TASK:-?} gpus=${SLURM_GPUS_ON_NODE:-0}"
hash_tree > $OUT/integrity_before_$SLURM_JOB_ID.txt
codex_setup || exit 2
export ROOT SIF BIND OUT MODEL TOOLSET SPLIT ROBOT POLICY POLICY_ENV
run_list codex_episode 2 "usage limit or login?" || exit 3
