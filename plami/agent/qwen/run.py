"""One Qwen episode: simulator server, agent loop, verdict, statistics."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from plami.agent import episode
from plami.sim import benchmarks
from plami.tools import toolsets

EXIT_LABEL = {0: "agent", 3: "turn_cap", 4: "wall_cap"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-port", type=int, default=12000)
    p.add_argument("--model", default=None)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--max-minutes", type=float, default=120)
    p.add_argument("--step-budget", type=int, default=None)
    p.add_argument(
        "--backend",
        choices=["offline", "server"],
        default="offline",
        help="model in-process (default) or a vLLM server",
    )
    p.add_argument("--policy", default=None, help="host:port of a policy server: adds the run_policy tool")
    p.add_argument(
        "--policy-name",
        default=None,
        help="policy spec name in plami/policy/backends.py; default: the benchmark row's (BENCH, plami/sim/benchmarks.py)",
    )
    p.add_argument(
        "--toolset",
        choices=toolsets.NAMES,
        default=toolsets.DEFAULT,
        help="toolset name: family, run_policy and stow_arm follow from it",
    )
    p.add_argument(
        "--robot",
        default="pandaomron",
        help="embodiment spec for the guide's robot paragraph (plami/sim/robots.py); 'none' = no paragraph",
    )
    p.add_argument(
        "--split",
        default=None,
        help="the env server's split (RoboCasa: target / pretrain kitchens); default: the benchmark row's first, none when it has none",
    )
    p.add_argument("--tp", type=int, default=2, help="offline backend: tensor-parallel GPUs")
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--gpu-mem", type=float, default=0.92)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Qwen3 thinking mode, passed to qwen/loop.py",
    )
    a = p.parse_args()
    row = benchmarks.spec(os.environ.get("BENCH", benchmarks.DEFAULT))
    a.policy_name = a.policy_name or row["policy"]
    a.split = a.split or (row["splits"][0] if row["splits"] else None)
    toolsets.check_policy(a.toolset, a.policy, p.error)
    out = os.path.join(a.out, f"{a.task}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    label = f"[{a.task} s{a.seed}]"
    shots = os.path.join(out, "screenshots")
    os.makedirs(shots, exist_ok=True)
    env = {
        **os.environ,
        "PLAMI_BASE_PORT": str(a.base_port),
        "PLAMI_INTERFACE": toolsets.interface_dir(a.toolset),
        "PLAMI_SHOTS_DIR": shots,
        "PYTHONPATH": os.getcwd(),
    }
    env.pop("PLAMI_POLICY", None)
    env["PLAMI_TOOLSET"] = a.toolset
    env["PLAMI_VIEWS"] = " ".join(row["views"])
    env["PLAMI_ROBOT"] = "" if a.robot == "none" else a.robot
    if a.policy:
        from plami.policy.backends import spec

        host, port = a.policy.rsplit(":", 1)
        env["PLAMI_POLICY"] = json.dumps({**spec(a.policy_name), "host": host, "port": int(port)})
    sim_python = os.environ.get("PLAMI_SIM_PYTHON", sys.executable)
    server_cmd = [
        sim_python,
        "-m",
        row["sim"],
        "--task",
        a.task,
        "--seed",
        str(a.seed),
        "--out",
        out,
        "--base-port",
        str(a.base_port),
    ]
    if a.step_budget:
        server_cmd += ["--step-budget", str(a.step_budget)]
    if a.policy:
        server_cmd += ["--policy", a.policy, "--policy-name", a.policy_name]
    if a.split:
        server_cmd += ["--split", a.split]
    server = subprocess.Popen(
        server_cmd, env=env, stdout=open(os.path.join(out, "server.log"), "w"), stderr=subprocess.STDOUT
    )
    try:
        try:
            info = episode.wait_server(a.base_port, a.task, out, alive=lambda: server.poll() is None)
        except RuntimeError as e:
            print(f"{label} {e}", flush=True)
            sys.exit(2)
        language = info["language"]
        json.dump(info, open(os.path.join(out, "env_info.json"), "w"), indent=1)
        cmd = [
            sys.executable,
            "-m",
            "plami.agent.qwen.loop",
            "--language",
            language,
            "--out",
            out,
            "--base-port",
            str(a.base_port),
            "--max-turns",
            str(a.max_turns),
            "--max-minutes",
            str(a.max_minutes),
            "--backend",
            a.backend,
            "--tools-python",
            sim_python,
        ]
        if a.model:
            cmd += ["--model", a.model]
        cmd += ["--tp", str(a.tp), "--max-model-len", str(a.max_model_len), "--gpu-mem", str(a.gpu_mem)] + (
            ["--enforce-eager"] if a.enforce_eager else []
        )
        if not a.thinking:
            cmd += ["--no-thinking"]
        t0 = int(time.time())
        with open(os.path.join(out, "agent.log"), "w") as log:
            try:
                rc = subprocess.call(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=a.max_minutes * 60,
                )
            except subprocess.TimeoutExpired:
                rc = "timeout"
        t1 = int(time.time())
        ended_by = "wall_cap" if rc == "timeout" else EXIT_LABEL.get(rc, f"runner_{rc}")
        print(f"{label} agent exited with {rc} ({ended_by}) after {t1 - t0} s", flush=True)
        if ended_by.startswith("runner_"):
            lines = [
                l
                for l in open(os.path.join(out, "agent.log"), errors="replace").read().splitlines()
                if not any(
                    k in l for k in ("resource_tracker", "warnings.warn", "Prefetching", "Loading safetensors", "AITER")
                )
            ]
            print("\n".join(lines[-40:]), flush=True)
            if not os.path.exists(os.path.join(out, "verdict.json")):
                print(f"{label} INTERRUPTED (exit {rc}): moving the folder aside for a rerun", flush=True)
                server.terminate()
                server.wait()
                os.rename(out, out + ".failed_" + time.strftime("%Y%m%d%H%M%S"))
                sys.exit(4)
        episode.close(a.base_port, ended_by)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            print(f"{label} env server did not close; killing it", flush=True)
            server.terminate()
            server.wait()
    finally:
        if server.poll() is None:
            server.terminate()
    v = episode.finish(out, t0, t1, extra={"agent": "qwen", "agent_rc": rc})
    if v is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
