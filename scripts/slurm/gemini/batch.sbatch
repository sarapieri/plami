#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G
#SBATCH --time=08:00:00
#SBATCH --job-name=plami_gemini_batch
# Gemini (Antigravity CLI) on a task list, K episodes at a time. RoboCasa365 only.
# LIST=<task list> TOOLSET=<toolset> CFG=<label> MODEL=<id> MODEL_TAG=<name> scripts/slurm/sbatch.sh scripts/slurm/gemini/batch.sbatch
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
set -uo pipefail
source $ROOT/plami/scripts/slurm/job_common.sh

# Settings: environment variables, with defaults.
LIST=${LIST:?LIST is required: a task list, e.g. $BENCH_TASKS/abl15.txt}
K=${K:-3}
SPLIT=${SPLIT:-${BENCH_SPLITS%% *}}
ROBOT=${ROBOT:-$BENCH_ROBOT}
[ -n "${MODEL:-}" ] && [ -n "${MODEL_TAG:-}" ] || {
  echo "MODEL (the Gemini model id) and MODEL_TAG (the run's model label) are required"
  exit 2
}
SHARD=${SHARD:-1/1}
MAXMIN=${MAXMIN:-120}
export MAXMIN
[ -n "${TOOLSET:-}" ] || {
  echo "TOOLSET is required"
  exit 2
}
CFG=${CFG:-}
SET=${SET:-$(basename $LIST .txt)}
cd $ROOT/plami
source scripts/slurm/gemini/boxed_episode.sh
agy_setup || exit 2

# Register the run, then run the list.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset $TOOLSET --cfg "$CFG" --set $SET ${DATE:+--date $DATE} $POLICY_ARGS ${SPLIT:+--split $SPLIT} --bench $BENCH \
      --model-id $MODEL --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION --wall-cap-min $MAXMIN \
      --loop "{\"agent\":\"antigravity-cli\",\"agy_version\":\"${AGY_VERSION:-unknown}\",\"auth\":\"$AGY_AUTH\",\"rgb_png\":\"$AGY_RGB_PNG\",\"agent_tools\":\"$AGY_AGENT_TOOLS\",\"compaction\":\"native\",\"tool_timeout_ms\":$AGY_MCP_TIMEOUT_MS,\"concurrency\":$K}") \
        || exit 2
cp $LIST $OUT/tasks.txt
echo "node $(hostname)  $(date)  list=$LIST shard=$SHARD run=$OUT K=$K model=$MODEL split=$SPLIT cores=${SLURM_CPUS_PER_TASK:-?} gpus=${SLURM_GPUS_ON_NODE:-0}"
hash_tree > $OUT/integrity_before_$SLURM_JOB_ID.txt
export ROOT SIF BIND OUT MODEL TOOLSET SPLIT ROBOT POLICY POLICY_ENV
run_list agy_episode 2 "key or quota?" || exit 3
