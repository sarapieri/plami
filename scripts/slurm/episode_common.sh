#!/bin/bash
# Functions shared by the Claude, Codex and Gemini launchers.
: "${ROOT:?source scripts/slurm/env.sh first (the job scripts get it through PLAMI_ENV)}"

# Stop the simulator server of an episode ($1: its pid, $2: the episode folder).
server_down() {
  kill $1 2> /dev/null
  local i
  for i in $(seq 1 $(( ${SERVER_GRACE:-30} / 2 ))); do
    pgrep -u $USER -f -- "--out $2 --base-port" > /dev/null || break
    sleep 2
  done
  pkill -KILL -u $USER -f -- "--out $2 --base-port" 2> /dev/null \
    && echo "[$(basename $2)] env server processes still running: killed"
  wait $1 2> /dev/null
  return 0
}

# Start the simulator server, wait for it and compose the episode texts.
# Sets SERVER, LANG_TASK, IFACE, GUIDE and PROMPT.
start_episode_server() {
  local TASK=$1 SEED=$2 PORT=$3 EP=$4 SOS=${5:-}
  if [ -n "${BENCH_LAUNCH:-}" ]; then
    $PLAMI_SIM_PYTHON -m $BENCH_SIM --task $TASK --seed $SEED --out $EP \
      --base-port $PORT ${SPLIT:+--split $SPLIT} ${POLICY:+--policy $POLICY --policy-name $POLICY_NAME} > \
      $EP/server.log 2>&1 &
  else
    singularity exec $BIND "$SIF" bash -c "unset PYTHONPATH; source $ROOT/${BENCH_VENV:-venv}/bin/activate; cd $ROOT/plami; \
      python -m $BENCH_SIM --task $TASK --seed $SEED --out $EP --base-port $PORT ${SPLIT:+--split $SPLIT} ${POLICY:+--policy $POLICY --policy-name $POLICY_NAME} $SOS" > $EP/server.log 2>&1 &
  fi

  # Wait until the server answers, and check that it is this episode's server.
  SERVER=$!
  local i
  for i in $(seq 1 ${SERVER_WAIT:-300}); do
    kill -0 $SERVER 2> /dev/null || break
    curl -s -m 2 http://localhost:$((PORT+1))/env.json > $EP/env_info.json 2> /dev/null \
      && [ -s $EP/env_info.json ] && break
    sleep 2
  done
  if ! [ -s $EP/env_info.json ]; then
    echo "[$TASK s$SEED] env server did not come up"
    tail -5 $EP/server.log
    server_down $SERVER $EP
    return 2
  fi
  if ! kill -0 $SERVER 2> /dev/null || ! python3 -c \
    "import json,sys; d=json.load(open('$EP/env_info.json')); import os; sys.exit(0 if d.get('task')=='$TASK' and os.path.realpath(d.get('demo_folder',''))==os.path.realpath('$EP') else 1)"; then
    echo "[$TASK s$SEED] not ours: port $PORT is served by another episode (or our server died)"
    tail -3 $EP/server.log
    server_down $SERVER $EP
    return 2
  fi
  LANG_TASK=$(python3 -c "import json;print(json.load(open('$EP/env_info.json'))['language'])")
  echo "[$TASK s$SEED] env server up: $LANG_TASK"

  # Compose the guide, the compaction prompt and the first message.
  IFACE=$(LANG_TASK="$LANG_TASK" EP=$EP singularity exec $BIND "$SIF" bash -c "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; BENCH=${BENCH:-robocasa} PLAMI_POLICY='$POLICY_ENV' PLAMI_TOOLSET=$TOOLSET PLAMI_ROBOT=$([ "$ROBOT" = none ] || echo $ROBOT) python -c \"
import os
from plami.agent.prompts import guide, compaction_prompt, build_prompt
from plami.tools import toolsets
ep = os.environ['EP']
open(ep + '/guide.md', 'w').write(guide())
open(ep + '/compaction_prompt.txt', 'w').write(compaction_prompt('$TOOLSET'))
open(ep + '/prompt.txt', 'w').write(build_prompt(os.environ['LANG_TASK']) + chr(10))
print(toolsets.interface_dir('$TOOLSET'))\"") || {
    echo "[$TASK s$SEED] could not compose the episode texts"
    server_down $SERVER $EP
    return 3
  }
  GUIDE=$EP/guide.md
  PROMPT=$(cat $EP/prompt.txt)
  [ -s $GUIDE ] && [ -s $EP/compaction_prompt.txt ] && [ -n "$PROMPT" ] && [ -d "$IFACE" ] || {
    echo "[$TASK s$SEED] episode texts missing"
    server_down $SERVER $EP
    return 3
  }
}

# Start the policy server when the toolset uses the policy. Sets POLICY, POLICY_PID and POLICY_ENV.
policy_setup() {
  POLICY=""
  POLICY_PID=""
  POLICY_ENV=""
  if [ "$POLICY_ON" = 1 ]; then
    [ "${SLURM_GPUS_ON_NODE:-0}" -ge 1 ] || {
      echo "the policy server needs a GPU in this job: submit with --gpus-per-node=1"
      return 2
    }
    source $ROOT/plami/scripts/slurm/policy_server.sh 0 $ROOT/logs/policy_$SLURM_JOB_ID.log
    [ -n "$POLICY" ] || return 2
    POLICY_ENV=$(singularity exec $BIND "$SIF" bash -c "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -c \"import json; from plami.policy.backends import spec; print(json.dumps({**spec('$POLICY_NAME'), 'host': 'localhost', 'port': ${POLICY##*:}}))\"")
    echo "policy spec: $POLICY_ENV"
  fi
  return 0
}

# Run FN on every 'Task seed' line of LIST, K at a time; stop after MAXFAILS interrupted episodes in a row.
run_list() {
  local FN=$1 MAXFAILS=$2 HINT=$3 T S SLOT PORT p f
  declare -A SLOT_OF
  local FREE=($(seq 0 $((K - 1)))) FAILS=0 STOP=""
  reap() {
    local p rc
    for p in "${!SLOT_OF[@]}"; do
      kill -0 $p 2> /dev/null || {
        wait $p
        rc=$?
        [ $rc = 4 ] && FAILS=$((FAILS + 1)) || FAILS=0
        FREE+=(${SLOT_OF[$p]})
        unset "SLOT_OF[$p]"
      }
    done
  }
  while read -r T S; do
    [ -z "$T" ] && continue
    [ -s $OUT/${T}_s${S}/verdict.json ] && {
      echo "[$T s$S] already has a verdict, skipping"
      continue
    }
    while reap; [ ${#FREE[@]} -eq 0 ]; do
      sleep 15
    done
    if [ $FAILS -ge $MAXFAILS ]; then
      echo "$MAXFAILS episodes INTERRUPTED in a row: not starting more ($HINT)"
      STOP=1
      break
    fi
    SLOT=${FREE[0]}
    FREE=("${FREE[@]:1}")
    PORT=$((BASE_PORT + 10 * SLOT))
    $FN $T $S $PORT < /dev/null > $OUT/${T}_s${S}.runner.log 2>&1 &
    SLOT_OF[$!]=$SLOT
    echo "[$(date +%H:%M:%S)] started $T s$S (port $PORT, slot $SLOT, pid $!)"
    sleep 5
  done < <(sed 's/#.*//' $LIST | awk 'NF==2' | awk -v i=${SHARD%/*} -v n=${SHARD#*/} 'NR % n == i % n')
  for p in "${!SLOT_OF[@]}"; do
    wait $p
  done
  for f in $OUT/*.runner.log; do
    echo "--- $(basename $f .runner.log)"
    grep -E \
      "^\[.*\] (success|FAIL|no verdict|INTERRUPTED|[a-z]+ exited|ISOLATION|env server did not|not ours|the auth token|TOOL SERVER|TOOL LIST|already has)" $f \
      | tail -3
  done
  [ -n "$POLICY_PID" ] && kill $POLICY_PID 2> /dev/null
  singularity exec $BIND "$SIF" bash -c \
    "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.stats.results --root $ROOT/runs --run $(basename $OUT)"
  singularity exec $BIND "$SIF" bash -c \
    "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.stats.run_stats $OUT" | head \
    -20
  integrity_after
  echo "== done $(date)"
  [ -z "$STOP" ]
}

# Checksums of the code, the agent texts and the benchmark's task files.
hash_tree() {
  ( cd $ROOT/plami && find plami -name "*.py" -o -name "*.md" -o -name "*.txt" -o -name "*.json" | grep -v __pycache__ | sort | xargs sha256sum
  [ -d $ROOT/src/robocasa ] \
    && sha256sum $ROOT/src/robocasa/robocasa/environments/kitchen/atomic/*.py $ROOT/src/robocasa/robocasa/environments/kitchen/kitchen.py \
    $ROOT/src/robocasa/robocasa/utils/dataset_registry.py
  [ -d ${ROBOLAB_DIR:-$ROOT/RoboLab}/robolab/tasks/robovolo ] \
    && sha256sum ${ROBOLAB_DIR:-$ROOT/RoboLab}/robolab/tasks/robovolo/*.py \
    ${ROBOLAB_DIR:-$ROOT/RoboLab}/robolab/core/task/conditionals.py ${ROBOLAB_DIR:-$ROOT/RoboLab}/robolab/core/task/predicate_logic.py
  true )
}

# Report whether any of those files changed during the job.
integrity_after() {
  hash_tree > $OUT/integrity_after_$SLURM_JOB_ID.txt
  if cmp -s $OUT/integrity_before_$SLURM_JOB_ID.txt $OUT/integrity_after_$SLURM_JOB_ID.txt; then
    echo "integrity: intact"
  else
    echo "integrity: CHANGED"
    diff $OUT/integrity_before_$SLURM_JOB_ID.txt $OUT/integrity_after_$SLURM_JOB_ID.txt | head
  fi
}
