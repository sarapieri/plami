"""Many Qwen episodes on one node against one shared vLLM server, K at a time, resumable."""

import argparse, json, os, subprocess, sys, time
from plami.tools import toolsets


def read_list(path, shard):
    jobs = []
    for line in open(path):
        parts = line.split("#")[0].split()
        if len(parts) == 2:
            jobs.append((parts[0], int(parts[1])))
    i, n = (int(x) for x in shard.split("/"))
    return [j for k, j in enumerate(jobs, 1) if k % n == i % n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--api-base", default=os.environ.get("VLLM_API_BASE", "http://localhost:8000/v1"))
    p.add_argument(
        "--base-port",
        type=int,
        default=12000,
        help="first port; a running episode holds slot j in 0..K-1 and uses base_port + 10*j",
    )
    p.add_argument("--max-minutes", type=float, default=120)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--policy", default=None, help="host:port of a policy server, passed to every episode")
    p.add_argument("--policy-name", default=None)
    p.add_argument("--toolset", choices=toolsets.NAMES, default=toolsets.DEFAULT, help="toolset name")
    p.add_argument("--robot", default="pandaomron")
    p.add_argument("--split", default="target", choices=["target", "pretrain"])
    p.add_argument("--model", default=None, help="model name served by vLLM, passed to every episode")
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Qwen3 thinking mode, passed to every episode",
    )
    a = p.parse_args()
    jobs = read_list(a.list, a.shard)
    os.makedirs(a.out, exist_ok=True)
    env = {**os.environ, "VLLM_API_BASE": a.api_base}
    running, done, t_start = {}, [], time.time()
    slots = list(range(a.concurrency))
    has_verdict = lambda t, s: (
        os.path.getsize(os.path.join(a.out, f"{t}_s{s}", "verdict.json")) > 0
        if os.path.exists(os.path.join(a.out, f"{t}_s{s}", "verdict.json"))
        else False
    )
    pending = [(t, s) for t, s in jobs if not has_verdict(t, s)]
    stop = ""
    print(
        f"{len(jobs)} episodes in list (shard {a.shard}), {len(jobs) - len(pending)} already done, running {len(pending)} with concurrency {a.concurrency}",
        flush=True,
    )
    while running or (pending and not stop):
        while pending and len(running) < a.concurrency and not stop:
            if not backend_up(a.api_base):
                stop = "model server not answering /health"
            elif len(done) >= 3 and all(v.get("ended_by") == "INTERRUPTED" for v in done[-3:]):
                stop = "three episodes INTERRUPTED in a row"
            if stop:
                print(f"== {stop}: not starting the {len(pending)} remaining episodes", flush=True)
                break
            t, s = pending.pop(0)
            slot = slots.pop(0)
            port = a.base_port + 10 * slot
            ep = os.path.join(a.out, f"{t}_s{s}")
            if os.path.isdir(ep):
                os.rename(ep, ep + ".failed_" + time.strftime("%Y%m%d%H%M%S"))
                print(f"moved incomplete {ep} aside", flush=True)
            cmd = [
                sys.executable,
                "-m",
                "plami.agent.qwen.run",
                "--task",
                t,
                "--seed",
                str(s),
                "--out",
                a.out,
                "--base-port",
                str(port),
                "--backend",
                "server",
                "--max-minutes",
                str(a.max_minutes),
                "--max-turns",
                str(a.max_turns),
            ]
            if a.policy:
                cmd += ["--policy", a.policy] + (["--policy-name", a.policy_name] if a.policy_name else [])
            cmd += ["--toolset", a.toolset, "--robot", a.robot, "--split", a.split]
            if not a.thinking:
                cmd += ["--no-thinking"]
            if a.model:
                cmd += ["--model", a.model]
            log = open(os.path.join(a.out, f"{t}_s{s}.runner.log"), "w")
            running[(t, s)] = (
                subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT),
                time.time(),
                log,
                slot,
            )
            print(f"[{time.strftime('%H:%M:%S')}] start {t} s{s} on port {port}", flush=True)
            if pending:
                time.sleep(20)
        for key, (proc, t0, log, slot) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[key]
            slots.append(slot)
            ep = os.path.join(a.out, f"{key[0]}_s{key[1]}")
            try:
                v = json.load(open(os.path.join(ep, "verdict.json")))
            except Exception:
                v = {
                    "task": key[0],
                    "seed": key[1],
                    "success": None,
                    "ended_by": "INTERRUPTED" if proc.returncode == 4 else f"runner_{proc.returncode}",
                }
            turns = (
                sum(1 for _ in open(os.path.join(ep, "agent.jsonl")))
                if os.path.exists(os.path.join(ep, "agent.jsonl"))
                else 0
            )
            v.update(turns=turns, wall_min=round((time.time() - t0) / 60, 1))
            done.append(v)
            print(
                f"[{time.strftime('%H:%M:%S')}] done  {key[0]} s{key[1]}: success={v.get('success')} steps={v.get('steps_used')} turns={turns} "
                f"ended_by={v.get('ended_by')} {v['wall_min']} min",
                flush=True,
            )
        time.sleep(5)
    n_ok = sum(1 for v in done if v["success"])
    print(f"== {n_ok}/{len(done)} success in this job; {(time.time() - t_start) / 60:.0f} min", flush=True)
    if stop:
        sys.exit(3)


def backend_up(api_base, tries=3):
    """The vLLM server answers /health (three tries 30 s apart)."""
    import urllib.request

    for i in range(tries):
        try:
            urllib.request.urlopen(api_base.rsplit("/v1", 1)[0] + "/health", timeout=10)
            return True
        except Exception:
            time.sleep(30 if i < tries - 1 else 0)
    return False


if __name__ == "__main__":
    main()
