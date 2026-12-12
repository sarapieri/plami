#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=7 --gpus-per-node=1 --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=plami_policy_only
# The policy alone, without an agent, on a task list.
# LIST=<task list> [POLICY_NAME=<policy>] [K=4] [BENCH=robovolo] scripts/slurm/sbatch.sh scripts/slurm/policy_only/batch.sbatch
set -uo pipefail
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
source $ROOT/plami/scripts/slurm/job_common.sh

# Settings: environment variables, with defaults.
LIST=${LIST:?LIST is required: a task list, e.g. $BENCH_TASKS/target50.txt}
K=${K:-4}
SPLIT=${SPLIT:-${BENCH_SPLITS%% *}}
SHARD=${SHARD:-1/1}
CFG=${CFG:-horizon}
SET=${SET:-$(basename $LIST .txt)}
cd $ROOT/plami
MODEL_ID=$(scripts/slurm/venv.sh python -c "from plami.policy.backends import spec; print(spec('$POLICY_NAME')['model'])") || \
  exit 2
MODEL_TAG=${POLICY_NAME//_/}

# Register the run and start the policy server.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset policyonly --cfg "$CFG" --set $SET ${DATE:+--date $DATE} \
      --policy $POLICY_NAME ${SPLIT:+--split $SPLIT} --bench $BENCH --model-id "$MODEL_ID" --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION \
      --loop "{\"protocol\":\"policy until success or task horizon\",\"concurrency\":$K}") || exit 2
cp $LIST $OUT/tasks.txt
echo "node $(hostname)  $(date)  list=$LIST shard=$SHARD run=$OUT K=$K split=$SPLIT"
source scripts/slurm/policy_server.sh 0 $ROOT/logs/policy_$SLURM_JOB_ID.log
[ -n "$POLICY" ] || exit 2
declare -A SLOT_OF
FREE=($(seq 0 $((K - 1))))

reap() {
  local p
  for p in "${!SLOT_OF[@]}"; do
    kill -0 $p 2> /dev/null || {
      wait $p
      FREE+=(${SLOT_OF[$p]})
      unset "SLOT_OF[$p]"
    }
  done
}

# Run the list, K episodes at a time.
while read -r T S; do
  [ -z "$T" ] && continue
  if [ -s $OUT/${T}_s$S/verdict.json ]; then
    echo "[$T s$S] already has a verdict, skipping"
    continue
  fi
  [ -d $OUT/${T}_s$S ] && mv $OUT/${T}_s$S $OUT/${T}_s$S.failed_$(date +%Y%m%d%H%M%S)
  while reap; [ ${#FREE[@]} -eq 0 ]; do
    sleep 10
  done
  SLOT=${FREE[0]}
  FREE=("${FREE[@]:1}")
  PORT=$((BASE_PORT + 10 * SLOT))
  scripts/slurm/venv.sh python -u -m plami.agent.policy_only --task $T --seed $S --out $OUT --base-port $PORT \
    --policy $POLICY --policy-name $POLICY_NAME ${SPLIT:+--split $SPLIT} < /dev/null > $OUT/${T}_s${S}.runner.log 2>&1 &
  SLOT_OF[$!]=$SLOT
  echo "[$(date +%H:%M:%S)] started $T s$S (port $PORT, slot $SLOT)"
  sleep 20
done < <(sed 's/#.*//' $LIST | awk 'NF==2' | awk -v i=${SHARD%/*} -v n=${SHARD#*/} 'NR % n == i % n')
for p in "${!SLOT_OF[@]}"; do
  wait $p
done
for f in $OUT/*.runner.log; do
  echo "--- $(basename $f .runner.log): $(grep -E "policy run:|success first|FAIL first|no verdict" $f | tr '\n' ' ' | cut -c1-220)"
done
kill $POLICY_PID 2> /dev/null
scripts/slurm/venv.sh python -m plami.stats.results --root $ROOT/runs --run $(basename $OUT) \
  || echo "results table: not available for this benchmark yet (stats group by RoboCasa's registry)"
scripts/slurm/venv.sh python -m plami.stats.run_stats $OUT | head -12 || true
echo "== done $(date)"
