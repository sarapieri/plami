"""One Claude Code episode: simulator server, agent (in a sandbox on a cluster), verdict.

Run on the host by the launchers: python3 -m plami.agent.claude.run <Task> <seed> <port> [--local]
Exit status: 0 done or skipped, 2 the simulator did not start, 3 a check failed, 4 the agent was interrupted.
"""

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from plami.agent import launch
from plami.tools import toolsets

MAX_TURNS = 500
AUTO_COMPACT_WINDOW = 278000
# Built-in tools of Claude Code that the agent may not use: it acts through the robot tools only.
DISALLOWED_TOOLS = [
    "Bash",
    "BashOutput",
    "KillShell",
    "KillBash",
    "Read",
    "Edit",
    "Write",
    "NotebookEdit",
    "Glob",
    "Grep",
    "Task",
    "WebFetch",
    "WebSearch",
    "CronCreate",
    "CronDelete",
    "CronList",
    "DesignSync",
    "EnterWorktree",
    "ExitWorktree",
    "ListAgents",
    "Monitor",
    "PushNotification",
    "ReportFindings",
    "ScheduleWakeup",
    "SendMessage",
    "Skill",
    "Workflow",
    "RemoteTrigger",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
]


def tool_config(site, port, iface, shots):
    """The tool server entry of the agent's MCP configuration."""
    server = {
        "command": site.tool_python,
        "args": [site.tool_server, "--interface", iface],
        "env": launch.tool_server_env(port, iface, shots),
    }
    return {"mcpServers": {"robot": server}}


def settings(ep):
    """Claude Code settings: when the context is compacted, the summary follows our compaction prompt."""
    hook = {"type": "command", "command": f"cat {ep}/compaction_prompt.txt"}
    return {"autoCompactWindow": AUTO_COMPACT_WINDOW, "hooks": {"PreCompact": [{"matcher": "", "hooks": [hook]}]}}


def sandbox_command(site, ep, claude_dir):
    """The container call that isolates the agent: it sees the tool server, its guide and its screenshot folder."""
    box, shots, tools = ep + "/box_home", ep + "/screenshots", site.repo + "/plami"
    read_only = [
        claude_dir,
        tools + "/tools",
        tools + "/mcp_server",
        site.root + "/venv",
        ep + "/compaction_prompt.txt",
        ep + "/mcp.json",
    ]
    binds = [f"{p}:{p}:ro" for p in read_only] + [f"{shots}:{shots}:rw", f"{ep}/guide.md:{ep}/guide.md:ro"]
    env = f"CLAUDE_CONFIG_DIR=/box/.claude,PATH={claude_dir}:/usr/bin:/bin,TERM=dumb,ENABLE_TOOL_SEARCH=false"
    args = ["--contain", "--cleanenv", "--home", f"{box}:/box", "--pwd", "/box"]
    for b in binds:
        args += ["-B", b]
    return ["singularity", "exec"] + args + os.environ.get("BOX_EXTRA_BIND", "").split() + ["--env", env, site.sif]


def agent_command(claude, ep, prompt, model):
    return [
        claude, "-p", prompt, "--output-format", "stream-json", "--verbose",
        "--mcp-config", ep + "/mcp.json", "--strict-mcp-config",
        "--model", model, "--setting-sources", "", "--settings", json.dumps(settings(ep)),
        "--append-system-prompt-file", ep + "/guide.md",
        "--max-turns", str(MAX_TURNS), "--disallowedTools", *DISALLOWED_TOOLS, "--allowedTools", "mcp__robot",
    ]  # fmt: skip


def credentials_back(box, label):
    """Keep a login that was refreshed inside the sandbox, and remove its copy from the episode folder."""
    copy, home = box + "/.claude/.credentials.json", os.environ.get("CLAUDE_CREDENTIALS", "")
    expires = lambda p: (json.load(open(p)).get("claudeAiOauth") or {}).get("expiresAt", 0)
    try:
        if os.environ.get("AUTH") == "credentials" and os.path.getsize(copy) > 0 and expires(copy) > expires(home):
            shutil.copy(copy, home)
            os.chmod(home, 0o600)
            launch.say(label, "credentials: refreshed copy saved to home")
    except (OSError, ValueError):
        pass
    if os.path.exists(copy):
        os.remove(copy)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("port", type=int)
    p.add_argument("--local", action="store_true", help="run on this machine, without containers or sandbox")
    a = p.parse_args()
    e = os.environ
    site = launch.Site(local=a.local)
    label = f"{a.task} s{a.seed}"
    ep = os.path.join(e["OUT"], f"{a.task}_s{a.seed}")
    minutes = int(e.get("MAXMIN") or 120)
    stamp = lambda: time.strftime("%Y%m%d%H%M%S")

    # Episode folder.
    if os.path.exists(ep + "/verdict.json") and os.path.getsize(ep + "/verdict.json") > 0:
        launch.say(label, "already has a verdict, skipping")
        return 0
    if os.path.isdir(ep):
        os.rename(ep, f"{ep}.failed_{stamp()}")
    shots, box = ep + "/screenshots", ep + "/box_home"
    os.makedirs(shots)
    if not a.local:
        os.makedirs(box + "/.claude")
    launch.say(label, f"start {time.strftime('%H:%M:%S')} port {a.port} split {e.get('SPLIT') or 'target'}")

    # Simulator server. With the privileged toolset it also stops the episode at the first success.
    try:
        privileged = toolsets.flags(e["TOOLSET"]).get("privileged")
    except Exception:
        launch.say(label, f"cannot read the toolset flags of {e['TOOLSET']}")
        return 3
    if privileged and e.get("BENCH", "robocasa") != "robocasa":
        launch.say(label, f"{e['TOOLSET']} (stop at the first success) runs on RoboCasa only")
        return 3
    server, info = launch.start_server(
        site, label, a.task, a.seed, a.port, ep, extra=["--stop-on-success"] if privileged else []
    )
    if server is None:
        return info

    # Texts and tool configuration for the agent.
    texts = launch.compose_texts(site, label, ep, info["language"])
    if texts is None:
        launch.server_down(server, ep)
        return 3
    iface, prompt = texts
    json.dump(tool_config(site, a.port, iface, shots), open(ep + "/mcp.json", "w"))

    # The agent's command line; on a cluster it runs in a sandbox, which is checked first.
    if a.local:
        claude, sandbox = e.get("CLAUDE_BIN") or "claude", []
        cwd, env = tempfile.mkdtemp(), {**e, "ENABLE_TOOL_SEARCH": "false"}
    else:
        claude, cwd, env = os.path.realpath(e["CLAUDE_BIN"]), None, None
        if not os.access(claude, os.X_OK):
            launch.say(label, f"claude binary not found at {e['CLAUDE_BIN']} (scripts/slurm/env.sh CLAUDE_BIN)")
            launch.server_down(server, ep)
            return 3
        sandbox = sandbox_command(site, ep, os.path.dirname(claude))
        probe = launch.probe_script(site, ep, "token", "CLAUDE_CODE_OAUTH_TOKEN")
        tool_check = launch.tool_check_script(site, a.port, iface, shots)
        secret = "token" if e.get("AUTH") == "token" else None
        if not launch.check_sandbox(site, label, sandbox, ep, probe, tool_check, secret):
            launch.server_down(server, ep)
            return 3
        if e.get("AUTH") == "credentials":
            shutil.copy(e["CLAUDE_CREDENTIALS"], box + "/.claude/.credentials.json")
            os.chmod(box + "/.claude/.credentials.json", 0o600)

    # Run the agent.
    rc, t0, t1 = launch.run_capped(
        sandbox + agent_command(claude, ep, prompt, e["MODEL"]), minutes, ep + "/agent.log", cwd=cwd, env=env
    )
    by = launch.ended_by(rc, t0, t1, minutes)
    log = open(ep + "/agent.log", errors="replace").read()
    if '"subtype":"error_max_turns"' in log:
        by = "turn_cap"
    launch.say(label, f"claude exited with {rc} ({by}) after {t1 - t0} s")

    # An agent that stopped on an error, with no verdict: keep the folder aside so that the episode is rerun.
    if rc != 0 and by not in ("wall_cap", "turn_cap") and not os.path.exists(ep + "/verdict.json"):
        launch.say(label, f"INTERRUPTED (exit {rc}): moving the folder aside for a rerun")
        errors = collections.Counter(re.findall(r'"error":"[a-z_]*"', log))
        for name in sorted(errors)[:3]:
            print(f"{errors[name]:7d} {name}", flush=True)
        launch.server_down(server, ep)
        credentials_back(box, label)
        os.rename(ep, f"{ep}.failed_{stamp()}")
        return 4

    # Verdict, transcript and statistics.
    launch.close_episode(site, label, server, ep, a.port, by)
    credentials_back(box, label)
    launch.finish_episode(site, ep, t0, t1, "plami.agent.claude.transcript")
    return 0


if __name__ == "__main__":
    sys.exit(main())
