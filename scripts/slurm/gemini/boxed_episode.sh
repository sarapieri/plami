#!/bin/bash
# Gemini episodes (Antigravity CLI) with the agent in a sandbox. Sourced by gemini/batch.sbatch.
: "${ROOT:?source scripts/slurm/env.sh first (the job scripts get it through PLAMI_ENV)}"
source $ROOT/plami/scripts/slurm/episode_common.sh
AGY_BIN=${AGY_BIN:-$ROOT/tools/agy/1.5.18/bin/agy}
AGY_AUTH=${AGY_AUTH:-login}
AGY_LOGIN_DIR=${AGY_LOGIN_DIR:-$HOME/agy_login}
# Sign-in file of the Antigravity CLI (renamed in later versions).
AGY_TOKEN_NAME=antigravity-oauth-token
[ -s $AGY_LOGIN_DIR/.gemini/antigravity-cli/antigravity-oauth-token-unified ] && AGY_TOKEN_NAME=antigravity-oauth-token-unified
AGY_TOKEN=$AGY_LOGIN_DIR/.gemini/antigravity-cli/$AGY_TOKEN_NAME
GEMINI_KEY=${GEMINI_KEY:-$HOME/.gemini/plami_key}
AGY_MCP_TIMEOUT_MS=${AGY_MCP_TIMEOUT_MS:-600000}
AGY_AGENT_TOOLS=${AGY_AGENT_TOOLS-}
AGY_RGB_PNG=${AGY_RGB_PNG:-1}
AGY_LOCAL_STATE=${AGY_LOCAL_STATE:-}
AGY_PREAMBLE=${AGY_PREAMBLE:-}

# Save a token refreshed inside the sandbox back to the login folder.
agy_token_back() {
  local b=$1/$AGY_TOKEN_NAME
  [ "$AGY_AUTH" = login ] || return 0
  if [ -s $b ] && [ $b -nt $1/token.copied ] && [ $b -nt $AGY_TOKEN ]; then
    cp $b $AGY_TOKEN && chmod 600 $AGY_TOKEN && echo "[$2] agy sign-in: refreshed copy saved to home"
  fi
  rm -f $b $b-session $1/token.copied
}

# Print the account's remaining usage.
agy_quota() {
  [ "$AGY_AUTH" = login ] || return 0
  ( cd $AGY_LOGIN_DIR && HOME=$AGY_LOGIN_DIR AGY_CLI_DISABLE_AUTO_UPDATE=true timeout 60 "$AGY_BIN" -p "/usage" < /dev/null 2> /dev/null | sed "s/^/$1\t$(date -u +%Y-%m-%dT%H:%M:%SZ)\t/" >> $2 ) || \
    true
}

# Move the agent's state folder ($1) into the episode folder ($2).
agy_state_back() {
  [ "$1" = "$2" ] && return 0
  cp -a $1/. $2/ 2> /dev/null
  rm -rf $1
}

# One Gemini episode through the Antigravity CLI: simulator server, sandboxed agent, verdict.
agy_episode() {
  local TASK=$1 SEED=$2 PORT=$3
  local EP=$OUT/${TASK}_s$SEED
  if [ -s $EP/verdict.json ]; then
    echo "[$TASK s$SEED] already has a verdict, skipping"
    return 0
  fi
  [ -d $EP ] && mv $EP $EP.failed_$(date +%Y%m%d%H%M%S)
  local SHOTS=$EP/screenshots BOX=$EP/box_home CONF=$EP/agy
  mkdir -p $SHOTS $BOX/.gemini/antigravity-cli $BOX/.gemini/config/agents $BOX/workspace $CONF
  echo "[$TASK s$SEED] start $(date +%H:%M:%S) port $PORT split ${SPLIT:-target}"
  [ "${BENCH:-robocasa}" = robocasa ] || {
    echo "[$TASK s$SEED] the Gemini runner supports RoboCasa365 only"
    return 3
  }
  local SERVER LANG_TASK IFACE GUIDE PROMPT
  start_episode_server $TASK $SEED $PORT $EP || return $?

  # Antigravity configuration: settings, tool server and agent instructions.
  local VENV_PY=$ROOT/venv/bin/python TOOLCODE=$ROOT/plami/plami
  AGY_PREAMBLE="$AGY_PREAMBLE" python3 - "$EP" "$CONF" <<EOF ||
import json, os, sys
ep, conf = sys.argv[1], sys.argv[2]
state = "/box/.gemini/antigravity-cli"
settings = {"trustedWorkspaces": ["/box/workspace"],
            **({"modelProvider": "gemini", "customModelsConfig": {"customModels": {"$MODEL": {"modelName": "$MODEL", "modelFeatures": {"supportsImages": True}}}}} if "$AGY_AUTH" == "key" else {}),
            "permissions": {"allow": ["mcp(robot/*)", f"read_file({state}/brain)", f"read_file({state}/mcp/robot)"], "ask": [],
                            "deny": [f"{a}(*)" for a in ("write_file", "command", "read_url", "execute_url")]
                                    + [f"read_file({p})" for p in ("$TOOLCODE", "$ROOT/venv", "$SHOTS", "/proc", "/sys", "/dev")]}}
json.dump(settings, open(conf + "/settings.json", "w"), indent=1)
env = {"PLAMI_BASE_PORT": "$PORT", "PLAMI_INTERFACE": "$IFACE", "PLAMI_SHOTS_DIR": "$SHOTS", "PYTHONPATH": "", "PLAMI_TOOLSET": "$TOOLSET", "PLAMI_VIEWS": "$BENCH_VIEWS",
       "PLAMI_POSES": "$BENCH_POSES", "PLAMI_JOINTS": "$BENCH_JOINTS", "PLAMI_STROKE_M": "$BENCH_STROKE"}
if """$POLICY_ENV""": env["PLAMI_POLICY"] = """$POLICY_ENV"""
if "$AGY_RGB_PNG" == "1": env["PLAMI_IMAGE_FORMAT"] = "png"
json.dump({"mcpServers": {"robot": {"command": "$VENV_PY", "args": ["$TOOLCODE/mcp_server/mcp_server.py", "--interface", "$IFACE"], "env": env,
                                     "timeoutSeconds": $AGY_MCP_TIMEOUT_MS // 1000}}},
          open(conf + "/mcp_config.json", "w"), indent=1)
open(conf + "/robot.md", "w").write(
    "---\nname: robot\ndescription: Control the robot using its MCP interface.\nmainAgent: true\nsubagent: false\ntools: [$AGY_AGENT_TOOLS]\n"
    "excludeDefaultComponents: true\ninheritMcp: true\ninheritCustomizations: false\n---\n" + (os.environ["AGY_PREAMBLE"] + "\n\n" if os.environ["AGY_PREAMBLE"] else "") + open(ep + "/guide.md").read() + "\n")
EOF
 {
    echo "[$TASK s$SEED] could not write the agy config"
    server_down $SERVER $EP
    return 3
  }
  local STATE=$BOX/.gemini/antigravity-cli LIVE=$BOX/.gemini/antigravity-cli
  [ -n "$AGY_LOCAL_STATE" ] && {
    LIVE=$AGY_LOCAL_STATE/${SLURM_JOB_ID:-nojob}/${TASK}_s$SEED
    mkdir -p $LIVE || {
      echo "[$TASK s$SEED] cannot make $LIVE"
      server_down $SERVER $EP
      return 3
    }
  }
  cp $CONF/settings.json $LIVE/settings.json
  touch $BOX/.gemini/config/mcp_config.json $BOX/.gemini/config/agents/robot.md
  local AGY_EXE
  AGY_EXE=$(readlink -f "$AGY_BIN")

  # The sandbox: the agent sees only the tool server, its guide and its screenshot folder.
  local BOXARGS="--contain --cleanenv --home $BOX:/box --pwd /box/workspace -B $AGY_EXE:$AGY_EXE:ro -B $TOOLCODE/tools:$TOOLCODE/tools:ro -B $TOOLCODE/mcp_server:$TOOLCODE/mcp_server:ro \
    -B $ROOT/venv:$ROOT/venv:ro -B $SHOTS:$SHOTS:rw ${BOX_EXTRA_BIND:-} $([ "$LIVE" = "$STATE" ] || echo "-B $LIVE:/box/.gemini/antigravity-cli:rw") \
    -B $CONF/mcp_config.json:/box/.gemini/config/mcp_config.json:ro -B $CONF/robot.md:/box/.gemini/config/agents/robot.md:ro \
    --env PATH=$(dirname $AGY_EXE):/usr/bin:/bin,TERM=dumb,MCP_TIMEOUT=$AGY_MCP_TIMEOUT_MS,AGY_CLI_DISABLE_AUTO_UPDATE=true"

  # Check the isolation and the tool server from inside the sandbox before starting the agent.
  singularity exec $BOXARGS "$SIF" bash -c "echo HOME=\$HOME; [ \"\$HOME\" = /box ] && [ \"\$(pwd)\" = /box/workspace ] || echo VISIBLE home or working directory \$HOME \$(pwd); echo key_in_box=\$([ -n \"\$GEMINI_API_KEY\" ] && echo yes || echo NO); echo token_in_box=\$([ -e /box/.gemini/antigravity-cli/$AGY_TOKEN_NAME ] && echo YES || echo no); echo '--- workdir:'; ls $ROOT 2>&1; echo '--- repo:'; ls $ROOT/plami 2>&1; \
    echo '--- episode folder:'; ls $EP 2>&1; echo '--- real home:'; ls $HOME 2>&1; \
    echo '--- forbidden paths that EXIST in the box:'; for p in $ROOT/plami/plami/sim $ROOT/plami/plami/agent $ROOT/plami/plami/stats $EP/states.npz $EP/scene.mjb $EP/verdict.json $EP/server.log $EP/guide.md $EP/agy $HOME/.bashrc $HOME/.gemini $AGY_LOGIN_DIR $HOME/.codex $HOME/.claude $ROOT/hf $ROOT/src; do [ -e \$p ] && echo VISIBLE \$p; done; echo '(end)'" > $EP/box_probe.txt 2>&1
  if grep -q "^VISIBLE" $EP/box_probe.txt; then
    echo "[$TASK s$SEED] ISOLATION PROBE FAILED, not starting the agent"
    cat $EP/box_probe.txt
    server_down $SERVER $EP
    agy_state_back $LIVE $STATE
    return 3
  fi
  if [ "$AGY_AUTH" = key ] && ! grep -q "key_in_box=yes" $EP/box_probe.txt; then
    echo "[$TASK s$SEED] the Gemini key did not reach the box; not starting the agent"
    server_down $SERVER $EP
    agy_state_back $LIVE $STATE
    return 3
  fi
  singularity exec $BOXARGS "$SIF" bash -c \
    "cd /tmp; PLAMI_BASE_PORT=$PORT PLAMI_INTERFACE=$IFACE PLAMI_SHOTS_DIR=$SHOTS PYTHONPATH= PLAMI_TOOLSET=$TOOLSET PLAMI_POLICY='$POLICY_ENV' $VENV_PY $TOOLCODE/mcp_server/mcp_server.py --interface $IFACE --check" >> \
    $EP/box_probe.txt 2>&1
  if ! grep -q "^tool server check OK" $EP/box_probe.txt; then
    echo "[$TASK s$SEED] TOOL SERVER CHECK FAILED in the box, not starting the agent:"
    tail -12 $EP/box_probe.txt
    server_down $SERVER $EP
    agy_state_back $LIVE $STATE
    return 3
  fi

  # Mark every tool as eagerly loaded in the configuration.
  python3 - $EP/box_probe.txt $CONF/mcp_config.json <<PYEOF ||
import ast, json, re, sys
names = ast.literal_eval(re.search(r"^tool server check OK: (\\[.*\\])", open(sys.argv[1]).read(), re.M).group(1))
d = json.load(open(sys.argv[2])); d["mcpServers"]["robot"]["tools"] = {n: {"eager": True} for n in names}
json.dump(d, open(sys.argv[2], "w"), indent=1)
PYEOF
 {
    echo "[$TASK s$SEED] could not mark the tools in the agy config"
    server_down $SERVER $EP
    agy_state_back $LIVE $STATE
    return 3
  }

  # Copy the sign-in token into the sandbox.
  if [ "$AGY_AUTH" = login ]; then
    # Later CLI versions also need the empty session file next to the sign-in.
    [ -e $AGY_TOKEN-session ] && cp $AGY_TOKEN-session $LIVE/
    cp $AGY_TOKEN $LIVE/$AGY_TOKEN_NAME && chmod 600 $LIVE/$AGY_TOKEN_NAME \
      && touch -d "-1 second" $LIVE/token.copied || {
      echo "[$TASK s$SEED] no agy sign-in at $AGY_LOGIN_DIR"
      server_down $SERVER $EP
      agy_state_back $LIVE $STATE
      return 3
    }
  fi
  agy_quota before $EP/agy_quota.tsv

  # Run the agent, capped at 500 turns.
  local T0=$(date +%s)
  python3 $ROOT/plami/scripts/slurm/run_capped.py agy 500 $EP/turn_cap.txt $EP/agent.log $EP/agent.err - \
    -- timeout -k 60 "${MAXMIN:-120}m" singularity exec $BOXARGS "$SIF" "$AGY_EXE" --agent robot --model "$MODEL" \
    --output-format stream-json --disable-slash-commands --project /box/workspace -p "$PROMPT"

  # How the episode ended.
  local RC=$?
  local T1=$(date +%s)
  local BY=runner_$RC
  [ $RC = 0 ] && BY=agent_stop
  { [ $RC = 124 ] || { [ $RC = 137 ] && [ $((T1 - T0)) -ge $((${MAXMIN:-120} * 60)) ]; }; } && BY=wall_cap
  local RES
  RES=$(python3 -c "
import json,sys
r=None
for l in open(sys.argv[1], errors='replace'):
    try: e=json.loads(l)
    except ValueError: continue
    if isinstance(e, dict) and e.get('event')=='result': r=e.get('result') or {}
print('none' if r is None else 'ok' if r.get('status')=='SUCCESS' else 'error: '+str(r.get('error') or r.get('status'))[:160])" $EP/agent.log 2>/dev/null)
  [ -s $EP/turn_cap.txt ] && BY=turn_cap
  echo "[$TASK s$SEED] agy exited with $RC ($BY) after $(( T1 - T0 )) s, result $RES"
  agy_token_back $LIVE "$TASK s$SEED"
  agy_state_back $LIVE $STATE
  agy_quota after $EP/agy_quota.tsv
  if [ $BY != wall_cap ] && [ $BY != turn_cap ] && [ "$RES" != ok ] && [ ! -f $EP/verdict.json ]; then
    echo "[$TASK s$SEED] INTERRUPTED (exit $RC, $RES): moving the folder aside for a rerun"
    tail -c 400 $EP/agent.err
    server_down $SERVER $EP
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
  singularity exec $BIND "$SIF" bash -c \
    "unset PYTHONPATH; source $ROOT/venv/bin/activate; cd $ROOT/plami; python -m plami.agent.gemini.transcript $EP/agent.log $SHOTS/tools.jsonl $EP/agent.jsonl $STATE $EP/box_probe.txt 2>&1 | tail -3; python -m plami.agent.episode finish --folder $EP --t0 $T0 --t1 $T1" 2>&1 \
    | grep -v Warning
}

# Antigravity binary, credentials and the policy server.
agy_setup() {
  [ -x "$(readlink -f "$AGY_BIN")" ] || {
    echo "agy binary not found at $AGY_BIN (site file AGY_BIN)"
    return 2
  }
  if [ "$AGY_AUTH" = key ]; then
    [ -s "$GEMINI_KEY" ] || {
      echo "no Gemini API key: $GEMINI_KEY is missing (site file GEMINI_KEY)"
      return 2
    }
    export SINGULARITYENV_GEMINI_API_KEY=$(tr -d "[:space:]" < "$GEMINI_KEY")
  else
    [ -s "$AGY_TOKEN" ] || {
      echo "no agy sign-in: $AGY_TOKEN is missing (run agy once with HOME=$AGY_LOGIN_DIR and sign in)"
      return 2
    }
    HOME=$AGY_LOGIN_DIR AGY_CLI_DISABLE_AUTO_UPDATE=true "$AGY_BIN" models < /dev/null 2> /dev/null | cut -f1 \
      | grep -qx "$MODEL" || {
      echo "model $MODEL is not offered to this sign-in (agy models), or the sign-in is no longer valid"
      return 2
    }
  fi
  AGY_VERSION=$("$AGY_BIN" --version 2>/dev/null | head -1)
  echo "agy: ${AGY_VERSION:-version unknown}, auth $AGY_AUTH, model $MODEL"
  policy_setup || return 2
  return 0
}
