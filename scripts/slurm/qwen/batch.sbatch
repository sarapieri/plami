#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --gpus-per-node=3 --mem=240G
#SBATCH --time=14:00:00
#SBATCH --job-name=plami_qwen_batch
# A local Qwen model served with vLLM, on a task list, K episodes at a time. RoboCasa365 only.
# LIST=<task list> TOOLSET=<toolset> CFG=<label> [K=4] scripts/slurm/sbatch.sh scripts/slurm/qwen/batch.sbatch
set -uo pipefail
source "${PLAMI_ENV:?submit with scripts/slurm/sbatch.sh, which sets this to the site file}"
source $ROOT/plami/scripts/slurm/job_common.sh
[ "$BENCH" = robocasa ] || {
  echo "the Qwen runner supports RoboCasa365 only"
  exit 2
}

# Settings: environment variables, with defaults.
LIST=${LIST:?LIST is required: a task list, e.g. plami/sim/robocasa/tasks/target50.txt}
K=${K:-4}
TP=${TP:-2}
MAXMIN=${MAXMIN:-120}
THINKING=${THINKING:-1}
[ -n "${TOOLSET:-}" ] || {
  echo "TOOLSET is required"
  exit 2
}
CFG=${CFG:-}
MODEL_TAG=${MODEL_TAG:-qwen}
SET=${SET:-$(basename $LIST .txt)}
SHARD=${SHARD:-1/1}
QWEN_MODEL=${QWEN_MODEL:-Qwen/Qwen3.8-27B}
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 PLAMI_SIM_PYTHON=$ROOT/venv/bin/python
cd $ROOT/plami

# Register the run.
OUT=$(scripts/slurm/venv.sh python -m plami.stats.registry init --root $ROOT/runs --model $MODEL_TAG --toolset $TOOLSET --cfg "$CFG" --set $SET ${DATE:+--date $DATE} $POLICY_ARGS --split ${SPLIT:-target} \
      --model-id $QWEN_MODEL --job $SLURM_JOB_ID --partition $SLURM_JOB_PARTITION --wall-cap-min $MAXMIN \
      --loop "{\"backend\":\"server\",\"concurrency\":$K,\"tp\":$TP,\"max_turns\":500,\"max_minutes\":$MAXMIN,\"thinking\":$([ "$THINKING" = 1 ] && echo true || echo false)}") || exit 2
cp $LIST $OUT/tasks.txt
echo "node $(hostname)  $(date)  list=$LIST shard=$SHARD run=$OUT K=$K TP=$TP"
POLICY=""
POLICY_PID=""

# Serve the model with vLLM and wait for it.
env "$GPU_VISIBLE_VAR=$(seq -s, 0 $((TP - 1)))" singularity exec $BIND "$SIF" vllm serve $QWEN_MODEL --port $VLLM_PORT \
  --tensor-parallel-size $TP --max-model-len 131072 --enable-auto-tool-choice --tool-call-parser hermes \
  --limit-mm-per-prompt '{"image":32}' --gpu-memory-utilization 0.92 \
  --enable-prefix-caching > $ROOT/logs/vllm_$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  kill -0 $SERVER 2> /dev/null || break
  curl -s localhost:$VLLM_PORT/health > /dev/null && break
  sleep 10
done
kill -0 $SERVER 2> /dev/null && curl -s localhost:$VLLM_PORT/health > /dev/null \
  && echo "vllm server up after $((i*10)) s" || {
  echo "vllm server did not start (or port $VLLM_PORT is served by another job)"
  tail -30 $ROOT/logs/vllm_$SLURM_JOB_ID.log
  kill $SERVER 2> /dev/null
  exit 2
}
grep -m1 "Maximum concurrency" $ROOT/logs/vllm_$SLURM_JOB_ID.log

# Policy server on the next GPU.
if [ "$POLICY_ON" = 1 ]; then
  [ "${SLURM_GPUS_ON_NODE:-2}" -ge $((TP + 1)) ] || {
    echo "the policy server needs TP+1 GPUs"
    exit 2
  }
  source scripts/slurm/policy_server.sh $TP $ROOT/logs/policy_$SLURM_JOB_ID.log
  [ -n "$POLICY" ] || exit 2
fi

# Run the list.
singularity exec $BIND "$SIF" bash -c "cd $ROOT/plami && python -m plami.agent.qwen.batch --list $LIST --shard $SHARD --out $OUT --concurrency $K --base-port $BASE_PORT --api-base http://localhost:$VLLM_PORT/v1 --max-minutes $MAXMIN --toolset $TOOLSET --robot ${ROBOT:-pandaomron} --split ${SPLIT:-target} ${POLICY:+--policy $POLICY --policy-name $POLICY_NAME} --model $QWEN_MODEL $([ "$THINKING" = 1 ] || echo --no-thinking)"
kill $SERVER 2> /dev/null
wait $SERVER 2> /dev/null
[ -n "$POLICY_PID" ] && kill $POLICY_PID 2> /dev/null
for f in $OUT/*.runner.log; do
  echo "--- $(basename $f .runner.log)"
  grep -E "^\[.*\] (success|FAIL|no verdict|INTERRUPTED|agent exited|env server|port |stats)" $f | tail -3
done
singularity exec $BIND "$SIF" bash -c \
  "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.stats.results --root $ROOT/runs --run $(basename $OUT); python -m plami.stats.run_stats $OUT" | \
  head -40
echo "== done $(date)"
