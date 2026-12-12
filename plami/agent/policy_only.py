"""Policy-only baseline episode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

import httpx

from plami.sim import benchmarks

from plami.agent import episode


def run_policy(base_port, language, alive):
    """Send the policy command and wait until the simulator has run it."""
    import websockets

    prev = httpx.get(f"http://localhost:{base_port + 1}/robot.json", timeout=10).json().get("update_seq", -1)

    async def send():
        async with websockets.connect(f"ws://localhost:{base_port + 2}") as ws:
            await ws.send(json.dumps([{"policy": {"instruction": language, "protocol": True}}]))

    asyncio.run(send())
    while True:
        time.sleep(5)
        if not alive():
            raise RuntimeError("environment server exited during the policy run (server.log)")
        try:
            if (
                httpx.get(f"http://localhost:{base_port + 1}/robot.json", timeout=10).json().get("update_seq", -1)
                > prev
            ):
                break
        except Exception:
            pass
    return httpx.get(f"http://localhost:{base_port + 1}/env.json", timeout=10).json().get("last_policy") or {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-port", type=int, default=12000)
    p.add_argument("--policy", required=True, help="host:port of the policy server")
    p.add_argument("--policy-name", default=None)
    p.add_argument("--split", default=None)
    a = p.parse_args()
    row = benchmarks.spec(os.environ.get("BENCH", benchmarks.DEFAULT))
    a.policy_name = a.policy_name or row["policy"]
    a.split = a.split or (row["splits"][0] if row["splits"] else None)
    out = os.path.join(a.out, f"{a.task}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    label = f"[{a.task} s{a.seed}]"
    sim_python = os.environ.get("PLAMI_SIM_PYTHON", sys.executable)
    server = subprocess.Popen(
        [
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
            "--policy",
            a.policy,
            "--policy-name",
            a.policy_name,
            *(["--split", a.split] if a.split else []),
        ],
        env={**os.environ, "PYTHONPATH": os.getcwd()},
        stdout=open(os.path.join(out, "server.log"), "w"),
        stderr=subprocess.STDOUT,
    )
    alive = lambda: server.poll() is None
    try:
        try:
            info = episode.wait_server(a.base_port, a.task, out, alive=alive)
        except RuntimeError as e:
            print(f"{label} {e}", flush=True)
            sys.exit(2)
        json.dump(info, open(os.path.join(out, "env_info.json"), "w"), indent=1)
        t0 = int(time.time())
        lp = run_policy(a.base_port, info["language"], alive)
        t1 = int(time.time())
        by = {"success": "success", "horizon": "horizon"}.get(lp.get("stop"), f"policy_{lp.get('stop')}")
        print(
            f"{label} policy run: {lp.get('steps_run')} steps, stop {lp.get('stop')}, {lp.get('queries')} queries, {lp.get('wall_s')} s",
            flush=True,
        )
        episode.close(a.base_port, by)
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            print(f"{label} env server did not close; killing it", flush=True)
            server.terminate()
            server.wait()
    finally:
        if server.poll() is None:
            server.terminate()
    v = episode.finish(out, t0, t1, extra={"agent": "policy_only", "protocol": "policy (success or task horizon)"})
    sys.exit(0 if v is not None else 1)


if __name__ == "__main__":
    main()
