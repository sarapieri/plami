#!/bin/bash
# Codex episodes with the agent in a sandbox. Sourced by codex/batch.sbatch.
: "${ROOT:?source scripts/slurm/env.sh first (the job scripts get it through PLAMI_ENV)}"
source $ROOT/plami/scripts/slurm/episode_common.sh
CODEX_PKG=${CODEX_PKG:-$ROOT/tools/codex/0.171.0/package}
CODEX_EXE=$CODEX_PKG/vendor/x86_64-unknown-linux-musl/bin/codex
CODEX_AUTH_DIR=${CODEX_AUTH_DIR:-$HOME/.codex}
CODEX_TOOL_TIMEOUT_S=${CODEX_TOOL_TIMEOUT_S:-600}
CODEX_EFFORT=${CODEX_EFFORT:-}

# Save a login refreshed inside the sandbox back to the home folder.
codex_auth_back() {
  local b=$1/.codex/auth.json h=$CODEX_AUTH_DIR/auth.json
  if [ -s $b ] && [ $b -nt $1/.codex/auth.copied ] && [ $b -nt $h ]; then
    cp $b $h && chmod 600 $h && echo "[$2] codex login: refreshed copy saved to home"
  fi
  rm -f $b
}

# One Codex episode: simulator server, sandboxed agent, verdict.
codex_episode() {
  local TASK=$1 SEED=$2 PORT=$3
  local EP=$OUT/${TASK}_s$SEED
  if [ -s $EP/verdict.json ]; then
    echo "[$TASK s$SEED] already has a verdict, skipping"
    return 0
  fi
  [ -d $EP ] && mv $EP $EP.failed_$(date +%Y%m%d%H%M%S)
  local SHOTS=$EP/screenshots BOX=$EP/box_home
  mkdir -p $SHOTS $BOX/.codex
  echo "[$TASK s$SEED] start $(date +%H:%M:%S) port $PORT split ${SPLIT:-target}"
  local SERVER LANG_TASK IFACE GUIDE PROMPT
  start_episode_server $TASK $SEED $PORT $EP || return $?

  # Model catalog and Codex configuration (tool server, limits).
  local VENV_PY=$ROOT/venv/bin/python
  python3 $ROOT/plami/scripts/slurm/codex/catalog.py "$CODEX_EXE" "$MODEL" > $BOX/.codex/catalog.json || {
    echo "[$TASK s$SEED] no catalog entry for $MODEL"
    server_down $SERVER $EP
    return 3
  }
  python3 - "$EP" "$BOX/.codex/config.toml" <<EOF ||
import json, sys
ep, out = sys.argv[1], sys.argv[2]; q = json.dumps
env = {"PLAMI_BASE_PORT": "$PORT", "PLAMI_INTERFACE": "$IFACE", "PLAMI_SHOTS_DIR": "$SHOTS", "PYTHONPATH": "", "PLAMI_TOOLSET": "$TOOLSET", "PLAMI_VIEWS": "$BENCH_VIEWS",
       "PLAMI_POSES": "$BENCH_POSES", "PLAMI_JOINTS": "$BENCH_JOINTS", "PLAMI_STROKE_M": "$BENCH_STROKE"}
if """$POLICY_ENV""": env["PLAMI_POLICY"] = """$POLICY_ENV"""
if "${BENCH_IMAGE_SIZE:-}": env["PLAMI_IMAGE_SIZE"] = "${BENCH_IMAGE_SIZE:-}"
if "${BENCH_BOX_TIMEOUT:-}": env["PLAMI_BOX_TIMEOUT_S"] = "${BENCH_BOX_TIMEOUT:-}"
L = [f"model = {q('$MODEL')}", 'model_catalog_json = "/box/.codex/catalog.json"', 'approval_policy = "never"', 'sandbox_mode = "read-only"', 'web_search = "disabled"',
     *([f"model_reasoning_effort = {q('$CODEX_EFFORT')}"] if "$CODEX_EFFORT" else []),
     f"developer_instructions = {q(open(ep + '/guide.md').read())}", f"experimental_compact_prompt_file = {q(ep + '/compaction_prompt.txt')}",
     "", "[features]", "shell_tool = false", "unified_exec = false", "view_image = false", "sleep_tool = false", "image_generation = false",
     "plugins = false", "remote_plugin = false", "apps = false", "browser_use = false", "browser_use_external = false", "computer_use = false", "in_app_browser = false",
     "", "[agents]", "enabled = false",
     "", "[mcp_servers.robot]", f"command = {q('$VENV_PY')}", f"args = [{q('$ROOT/plami/plami/mcp_server/mcp_server.py')}, \"--interface\", {q('$IFACE')}]",
     "env = { " + ", ".join(f"{k} = {q(v)}" for k, v in env.items()) + " }",
     "startup_timeout_sec = 120", "tool_timeout_sec = $CODEX_TOOL_TIMEOUT_S", "required = true", 'default_tools_approval_mode = "approve"']
open(out, "w").write("\n".join(L) + "\n")
EOF
 {
    echo "[$TASK s$SEED] could not write the Codex config"
    server_down $SERVER $EP
    return 3
  }

  # The sandbox: the agent sees only the tool server, its guide and its screenshot folder.
  local BOXARGS="--contain --cleanenv --home $BOX:/box --pwd /box -B $CODEX_PKG:$CODEX_PKG:ro -B $ROOT/plami/plami/tools:$ROOT/plami/plami/tools:ro -B $ROOT/plami/plami/mcp_server:$ROOT/plami/plami/mcp_server:ro \
    -B $ROOT/venv:$ROOT/venv:ro -B $EP/compaction_prompt.txt:$EP/compaction_prompt.txt:ro -B $SHOTS:$SHOTS:rw ${BOX_EXTRA_BIND:-} \
    --env CODEX_HOME=/box/.codex,PATH=$(dirname $CODEX_EXE):/usr/bin:/bin,TERM=dumb"

  # Check the isolation and the tool server from inside the sandbox before starting the agent.
  singularity exec $BOXARGS "$SIF" bash -c "echo HOME=\$HOME; [ \"\$HOME\" = /box ] && [ \"\$(pwd)\" = /box ] || echo VISIBLE home or working directory \$HOME \$(pwd); echo '--- workdir:'; ls $ROOT 2>&1; echo '--- repo:'; ls $ROOT/plami 2>&1; \
    echo '--- episode folder:'; ls $EP 2>&1; echo '--- real home:'; ls $HOME 2>&1; \
    echo '--- forbidden paths that EXIST in the box:'; for p in $ROOT/plami/plami/sim $ROOT/plami/plami/agent $ROOT/plami/plami/stats $EP/states.npz $EP/scene.mjb $EP/verdict.json $EP/server.log $HOME/.bashrc $HOME/.codex $HOME/.claude $ROOT/hf $ROOT/src; do [ -e \$p ] && echo VISIBLE \$p; done; echo '(end)'" > $EP/box_probe.txt 2>&1
  if grep -q "^VISIBLE" $EP/box_probe.txt; then
    echo "[$TASK s$SEED] ISOLATION PROBE FAILED, not starting the agent"
    cat $EP/box_probe.txt
    server_down $SERVER $EP
    return 3
  fi
  singularity exec $BOXARGS "$SIF" bash -c \
    "cd /tmp; PLAMI_BASE_PORT=$PORT PLAMI_INTERFACE=$IFACE PLAMI_SHOTS_DIR=$SHOTS PYTHONPATH= PLAMI_TOOLSET=$TOOLSET PLAMI_POLICY='$POLICY_ENV' $VENV_PY $ROOT/plami/plami/mcp_server/mcp_server.py --interface $IFACE --check" >> \
    $EP/box_probe.txt 2>&1
  if ! grep -q "^tool server check OK" $EP/box_probe.txt; then
    echo "[$TASK s$SEED] TOOL SERVER CHECK FAILED in the box, not starting the agent:"
    tail -12 $EP/box_probe.txt
    server_down $SERVER $EP
    return 3
  fi

  # Copy the login into the sandbox.
  cp $CODEX_AUTH_DIR/auth.json $BOX/.codex/auth.json && chmod 600 $BOX/.codex/auth.json \
    && touch -d "-1 second" $BOX/.codex/auth.copied || {
    echo "[$TASK s$SEED] no Codex login at $CODEX_AUTH_DIR"
    server_down $SERVER $EP
    return 3
  }

  # Run the agent, capped at 500 turns.
  local T0=$(date +%s)
  python3 $ROOT/plami/scripts/slurm/run_capped.py codex 500 $EP/turn_cap.txt $EP/agent.log $EP/agent.err \
    $BOX/.codex/sessions -- timeout -k 60 "${MAXMIN:-120}m" singularity exec $BOXARGS "$SIF" "$CODEX_EXE" exec --json \
    --skip-git-repo-check -C /box "$PROMPT"

  # How the episode ended.
  local RC=$?
  local T1=$(date +%s)
  local BY=runner_$RC
  [ $RC = 0 ] && BY=agent_stop
  { [ $RC = 124 ] || { [ $RC = 137 ] && [ $((T1 - T0)) -ge $((${MAXMIN:-120} * 60)) ]; }; } && BY=wall_cap
  [ -s $EP/turn_cap.txt ] && BY=turn_cap
  echo "[$TASK s$SEED] codex exited with $RC ($BY) after $(( T1 - T0 )) s"
  if [ $RC != 0 ] && [ $BY != wall_cap ] && [ $BY != turn_cap ] && [ ! -f $EP/verdict.json ]; then
    echo "[$TASK s$SEED] INTERRUPTED (exit $RC): moving the folder aside for a rerun"
    grep -ohE '"(message|error)":"[^"]{0,160}' $EP/agent.log $EP/agent.err | sort | uniq -c | head -3
    server_down $SERVER $EP
    codex_auth_back $BOX "$TASK s$SEED"
    mv $EP $EP.failed_$(date +%Y%m%d%H%M%S)
    return 4
  fi

  # Close the episode, then write the transcript and the statistics.
  singularity exec $BIND "$SIF" bash -c \
    "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.agent.episode close --port $PORT --by $BY"
  local w
  for w in $(seq 1 60); do
    kill -0 $SERVER 2> /dev/null || break
    sleep 2
  done
  kill -0 $SERVER 2> /dev/null && echo "[$TASK s$SEED] env server did not close; killing it"
  server_down $SERVER $EP
  codex_auth_back $BOX "$TASK s$SEED"
  singularity exec $BIND "$SIF" bash -c \
    "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.agent.codex.transcript $EP/agent.log $SHOTS/tools.jsonl $EP/agent.jsonl $BOX/.codex/sessions > /dev/null 2>&1; python -m plami.agent.episode finish --folder $EP --t0 $T0 --t1 $T1" 2>&1 \
    | grep -v Warning
}

# Codex binary, login and the policy server.
codex_setup() {
  [ -x "$CODEX_EXE" ] || {
    echo "codex binary not found at $CODEX_EXE"
    return 2
  }
  [ -s $CODEX_AUTH_DIR/auth.json ] || {
    echo "no Codex login: $CODEX_AUTH_DIR/auth.json is missing (codex login --device-auth)"
    return 2
  }
  CODEX_HOME=$CODEX_AUTH_DIR "$CODEX_EXE" login status 2>&1 | grep -q "^Logged in" || {
    echo "Codex login not valid ($CODEX_AUTH_DIR)"
    return 2
  }
  echo "codex: $("$CODEX_EXE" --version), login ok, model $MODEL"
  policy_setup || return 2
  return 0
}
