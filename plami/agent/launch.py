"""Episode steps run on the host by the agent launchers: simulator server, episode texts, sandbox check, verdict.

Standard library only: this module runs with the host's Python, outside the container images.
"""

import json
import os
import shlex
import subprocess
import time
import urllib.request


def say(label, text):
    print(f"[{label}] {text}", flush=True)


def tail(path, n):
    try:
        print("".join(open(path, errors="replace").readlines()[-n:]), end="", flush=True)
    except OSError:
        pass


class Site:
    """Where commands run: in the container image of a cluster (default), or directly on this machine (local)."""

    def __init__(self, local=False):
        e = os.environ
        self.local = local
        if local:
            self.repo = e["REPO"]
            self.python = e.get("PYTHON", "python")
            self.tool_python = e["TOOL_PYTHON"]
        else:
            self.root = e["ROOT"]
            self.repo = self.root + "/plami"
            self.sif = e["SIF"]
            self.bind = e.get("BIND", "").split()
            self.tool_python = self.root + "/venv/bin/python"
        self.tool_server = self.repo + "/plami/mcp_server/mcp_server.py"

    def in_env(self, cmd, env=None, venv="venv"):
        """The command line that runs a Python command of this repository (cmd starts with "python")."""
        if self.local:
            return ["env"] + [f"{k}={v}" for k, v in (env or {}).items()] + [self.python] + cmd[1:]
        assigns = "".join(f"{k}={shlex.quote(v)} " for k, v in (env or {}).items())
        script = f"unset PYTHONPATH; source {self.root}/{venv}/bin/activate; cd {self.repo}; {assigns}{' '.join(shlex.quote(c) for c in cmd)}"
        return ["singularity", "exec", *self.bind, self.sif, "bash", "-c", script]


def server_command(site, task, seed, port, ep, extra=()):
    """The simulator server of one episode."""
    e = os.environ
    args = ["-m", e["BENCH_SIM"], "--task", task, "--seed", str(seed), "--out", ep, "--base-port", str(port)]
    if e.get("SPLIT"):
        args += ["--split", e["SPLIT"]]
    if e.get("POLICY"):
        args += ["--policy", e["POLICY"], "--policy-name", e["POLICY_NAME"]]
    if e.get("BENCH_LAUNCH") and not site.local:
        return [e["PLAMI_SIM_PYTHON"]] + args
    return site.in_env(["python"] + args + list(extra), venv=e.get("BENCH_VENV") or "venv")


def start_server(site, label, task, seed, port, ep, extra=()):
    """Start the simulator server and wait until it answers. Returns (process, its env.json) or (None, exit code)."""
    log = open(ep + "/server.log", "w")
    server = subprocess.Popen(
        server_command(site, task, seed, port, ep, extra),
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        cwd=site.repo,
    )
    body = b""
    for _ in range(int(os.environ.get("SERVER_WAIT", 300))):
        if server.poll() is not None:
            break
        try:
            body = urllib.request.urlopen(f"http://localhost:{port + 1}/env.json", timeout=2).read()
        except Exception:
            body = b""
        if body:
            break
        time.sleep(2)
    open(ep + "/env_info.json", "wb").write(body)
    if not body:
        say(label, "env server did not come up")
        tail(ep + "/server.log", 5)
        server_down(server, ep)
        return None, 2
    try:
        info = json.loads(body)
        ours = info.get("task") == task and os.path.realpath(info.get("demo_folder", "")) == os.path.realpath(ep)
    except ValueError:
        info, ours = {}, False
    if server.poll() is not None or not ours:
        say(label, f"not ours: port {port} is served by another episode (or our server died)")
        tail(ep + "/server.log", 3)
        server_down(server, ep)
        return None, 2
    say(label, f"env server up: {info['language']}")
    return server, info


def server_down(server, ep):
    """Stop the simulator server and anything it left running."""
    if server.poll() is None:
        server.terminate()
    pattern = f"--out {ep} --base-port"
    user = os.environ.get("USER", "")
    for _ in range(int(os.environ.get("SERVER_GRACE", 30)) // 2):
        if subprocess.run(["pgrep", "-u", user, "-f", "--", pattern], stdout=subprocess.DEVNULL).returncode != 0:
            break
        time.sleep(2)
    if subprocess.run(["pkill", "-KILL", "-u", user, "-f", "--", pattern], stderr=subprocess.DEVNULL).returncode == 0:
        say(os.path.basename(ep), "env server processes still running: killed")
    server.wait()


def compose_texts(site, label, ep, task_text):
    """Write the guide, the compaction prompt and the first message. Returns (tools folder, first message) or None."""
    e = os.environ
    robot = e.get("ROBOT", "")
    env = {
        "BENCH": e.get("BENCH", "robocasa"),
        "PLAMI_POLICY": e.get("POLICY_ENV", ""),
        "PLAMI_TOOLSET": e["TOOLSET"],
        "PLAMI_ROBOT": "" if robot == "none" else robot,
    }
    cmd = [
        "python",
        "-m",
        "plami.agent.episode",
        "compose",
        "--folder",
        ep,
        "--toolset",
        e["TOOLSET"],
        "--task-text",
        task_text,
    ]
    r = subprocess.run(site.in_env(cmd, env), stdout=subprocess.PIPE, universal_newlines=True, cwd=site.repo)
    if r.returncode != 0:
        say(label, "could not compose the episode texts")
        return None
    iface = r.stdout.rstrip("\n")
    try:
        prompt = open(ep + "/prompt.txt").read().rstrip("\n")
        complete = os.path.getsize(ep + "/guide.md") > 0 and os.path.getsize(ep + "/compaction_prompt.txt") > 0
    except OSError:
        prompt, complete = "", False
    if not (complete and prompt and os.path.isdir(iface)):
        say(label, "episode texts missing")
        return None
    return iface, prompt


def tool_server_env(port, iface, shots):
    """The settings the tool server reads from its environment."""
    e = os.environ
    env = {
        "PLAMI_BASE_PORT": str(port),
        "PLAMI_INTERFACE": iface,
        "PLAMI_SHOTS_DIR": shots,
        "PYTHONPATH": "",
        "PLAMI_TOOLSET": e["TOOLSET"],
        "PLAMI_VIEWS": e["BENCH_VIEWS"],
        "PLAMI_POSES": e["BENCH_POSES"],
        "PLAMI_JOINTS": e["BENCH_JOINTS"],
        "PLAMI_STROKE_M": e["BENCH_STROKE"],
    }
    if e.get("POLICY_ENV"):
        env["PLAMI_POLICY"] = e["POLICY_ENV"]
    if e.get("BENCH_IMAGE_SIZE"):
        env["PLAMI_IMAGE_SIZE"] = e["BENCH_IMAGE_SIZE"]
    if e.get("BENCH_BOX_TIMEOUT"):
        env["PLAMI_BOX_TIMEOUT_S"] = e["BENCH_BOX_TIMEOUT"]
    return env


PROBE = """\
echo HOME=$HOME
[ "$HOME" = /box ] && [ "$(pwd)" = {workdir} ] || echo VISIBLE home or working directory $HOME $(pwd)
echo {secret_name}_in_box=$([ -n "${secret_var}" ] && echo yes || echo NO)
echo '--- workdir:'; ls {root} 2>&1
echo '--- repo:'; ls {repo} 2>&1
echo '--- episode folder:'; ls {ep} 2>&1
echo '--- real home:'; ls {home} 2>&1
echo '--- forbidden paths that EXIST in the box:'
for p in {forbidden}; do [ -e $p ] && echo VISIBLE $p; done
echo '(end)'"""


def probe_script(site, ep, secret_name, secret_var, workdir="/box", also_forbidden=()):
    """A shell script that lists what the agent can see; every line starting with VISIBLE is a leak."""
    home = os.environ["HOME"]
    forbidden = [site.repo + "/plami/sim", site.repo + "/plami/agent", site.repo + "/plami/stats"]
    forbidden += [ep + "/states.npz", ep + "/scene.mjb", ep + "/verdict.json", ep + "/server.log", home + "/.bashrc"]
    forbidden += list(also_forbidden) + [site.root + "/hf", site.root + "/src"]
    return PROBE.format(
        workdir=workdir,
        secret_name=secret_name,
        secret_var=secret_var,
        root=site.root,
        repo=site.repo,
        ep=ep,
        home=home,
        forbidden=" ".join(forbidden),
    )


def tool_check_script(site, port, iface, shots):
    """Start the tool server once, as the agent would, to check that it loads."""
    e = os.environ
    return (
        f"cd /tmp; PLAMI_BASE_PORT={port} PLAMI_INTERFACE={iface} PLAMI_SHOTS_DIR={shots} PYTHONPATH= "
        f"PLAMI_TOOLSET={e['TOOLSET']} PLAMI_POLICY='{e.get('POLICY_ENV', '')}' "
        f"{site.tool_python} {site.tool_server} --interface {iface} --check"
    )


def check_sandbox(site, label, sandbox, ep, probe, tool_check, secret_name=None):
    """Run the two checks inside the sandbox. True when the agent may start."""
    report = ep + "/box_probe.txt"
    with open(report, "w") as f:
        subprocess.run(sandbox + ["bash", "-c", probe], stdout=f, stderr=f)
    text = open(report, errors="replace").read()
    if any(line.startswith("VISIBLE") for line in text.splitlines()):
        say(label, "ISOLATION PROBE FAILED, not starting the agent")
        print(text, end="", flush=True)
        return False
    if secret_name and f"{secret_name}_in_box=yes" not in text:
        say(label, f"the auth {secret_name} did not reach the box; not starting the agent")
        return False
    with open(report, "a") as f:
        subprocess.run(sandbox + ["bash", "-c", tool_check], stdout=f, stderr=f)
    if not any(line.startswith("tool server check OK") for line in open(report, errors="replace")):
        say(label, "TOOL SERVER CHECK FAILED in the box, not starting the agent:")
        tail(report, 12)
        return False
    return True


def run_capped(cmd, minutes, log, cwd=None, env=None):
    """Run the agent under a wall-clock cap. Returns (exit status, start time, end time)."""
    t0 = int(time.time())
    with open(log, "w") as f:
        rc = subprocess.run(
            ["timeout", "-k", "60", f"{minutes}m"] + cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=f, cwd=cwd, env=env
        ).returncode
    return (128 - rc if rc < 0 else rc), t0, int(time.time())


def ended_by(rc, t0, t1, minutes):
    """The launcher's label for how the agent stopped."""
    if rc == 0:
        return "agent_stop"
    if rc == 124 or (rc == 137 and t1 - t0 >= minutes * 60):
        return "wall_cap"
    return f"runner_{rc}"


def close_episode(site, label, server, ep, port, by):
    """Close the episode if the agent did not, and stop the simulator server."""
    subprocess.run(
        site.in_env(["python", "-m", "plami.agent.episode", "close", "--port", str(port), "--by", by]), cwd=site.repo
    )
    try:
        server.wait(timeout=120)
    except subprocess.TimeoutExpired:
        say(label, "env server did not close; killing it")
    server_down(server, ep)


def finish_episode(site, ep, t0, t1, transcript_module):
    """Convert the agent's log, then stamp the verdict and write the statistics."""
    shots = ep + "/screenshots"
    convert = ["python", "-m", transcript_module, ep + "/agent.log", shots + "/tools.jsonl", ep + "/agent.jsonl"]
    subprocess.run(site.in_env(convert), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=site.repo)
    finish = ["python", "-m", "plami.agent.episode", "finish", "--folder", ep, "--t0", str(t0), "--t1", str(t1)]
    r = subprocess.run(
        site.in_env(finish), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, cwd=site.repo
    )
    print("".join(l for l in r.stdout.splitlines(True) if "Warning" not in l), end="", flush=True)
