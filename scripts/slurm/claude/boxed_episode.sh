#!/bin/bash
# Claude Code episodes with the agent in a sandbox. Sourced by claude/episode.sbatch and claude/batch.sbatch.
: "${ROOT:?source scripts/slurm/env.sh first (the job scripts get it through PLAMI_ENV)}"
source $ROOT/plami/scripts/slurm/episode_common.sh

# One Claude Code episode: simulator server, sandboxed agent, verdict (plami/agent/claude/run.py).
claude_episode() {
  ( cd $ROOT/plami && CLAUDE_BIN=$CLAUDE_BIN CLAUDE_CREDENTIALS=$CLAUDE_CREDENTIALS BOX_EXTRA_BIND=${BOX_EXTRA_BIND:-} \
    python3 -m plami.agent.claude.run "$@" )
}

# Credentials (a token file, else a login) and the policy server.
claude_setup() {
  local TOKEN_FILE=$CLAUDE_TOKEN
  AUTH=""
  if [ -s $TOKEN_FILE ]; then
    export SINGULARITYENV_CLAUDE_CODE_OAUTH_TOKEN=$(tr -d "[:space:]" < $TOKEN_FILE)
    AUTH=token
  elif python3 -c \
    "import json,sys,time; o=json.load(open('$CLAUDE_CREDENTIALS')).get('claudeAiOauth',{}); sys.exit(0 if o.get('accessToken') and o.get('refreshTokenExpiresAt',0)/1000 > time.time() else 1)" 2> \
    /dev/null; then
    AUTH=credentials
  else
    echo "no usable auth: neither $TOKEN_FILE nor a valid $CLAUDE_CREDENTIALS (log in with $CLAUDE_BIN then /login)"
    return 2
  fi
  echo "auth: $AUTH"
  if [ "$AUTH" = credentials ] && [ "${K:-1}" -gt 1 ]; then
    echo "credentials mode with K=$K concurrent episodes is unsafe: make the token file $TOKEN_FILE (claude setup-token) or run K=1"
    return 2
  fi
  policy_setup || return 2
  return 0
}
