"""Episode steps run inside the simulator environment: compose the agent's texts, close the episode, finish it (verdict, statistics)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def _label(folder):
    task, _, seed = os.path.basename(folder.rstrip("/")).rpartition("_s")
    return f"[{task} s{seed}]"


def wait_server(base_port, task, folder, alive, timeout=900):
    """The env.json of the server on base_port + 1 once it answers."""
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout:
        if not alive():
            raise RuntimeError("environment server exited (server.log)")
        try:
            r = httpx.get(f"http://localhost:{base_port + 1}/env.json", timeout=2)
            r.raise_for_status()
            info = r.json()
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("environment server did not come up")
    if info.get("task") != task or os.path.realpath(info.get("demo_folder", "")) != os.path.realpath(folder):
        raise RuntimeError(f"port {base_port} is served by another episode: not ours")
    return info


def compose(folder, toolset, task_text):
    """Write the agent's guide, compaction prompt and first message; print the folder of the toolset's tools."""
    from plami.agent.prompts import build_prompt, compaction_prompt, guide
    from plami.tools import toolsets

    open(folder + "/guide.md", "w").write(guide())
    open(folder + "/compaction_prompt.txt", "w").write(compaction_prompt(toolset))
    open(folder + "/prompt.txt", "w").write(build_prompt(task_text) + chr(10))
    print(toolsets.interface_dir(toolset))


def close(base_port, by):
    """Close the episode if the agent did not (done_by = the launcher's label)."""
    import httpx, websockets

    async def done():
        async with websockets.connect(f"ws://localhost:{base_port + 2}") as ws:
            await ws.send(json.dumps([{"done": True, "done_by": by}]))

    import asyncio

    last, stalled = -1, 0
    for attempt in range(120):
        try:
            info = httpx.get(f"http://localhost:{base_port + 1}/env.json", timeout=10).json()
        except httpx.ConnectError:
            print("close: the server has already exited", flush=True)
            return
        except Exception as e:
            print(f"close attempt {attempt}: {e}", flush=True)
            time.sleep(10)
            continue
        if info.get("episode_over"):
            return
        used = info.get("sim_steps_used", -1)
        stalled = stalled + 1 if used == last else 0
        last = used
        if stalled >= 6:
            print("close: the simulator has not stepped for a minute; giving up", flush=True)
            return
        try:
            asyncio.run(done())
        except Exception as e:
            print(f"close attempt {attempt}: {e}", flush=True)
        time.sleep(10)
    print("close: giving up after 20 min", flush=True)


def finish(folder, t0, t1, extra=None):
    """Stamp the verdict, write the episode statistics and print one summary line."""
    label = _label(folder)
    vp = os.path.join(folder, "verdict.json")
    if not os.path.exists(vp):
        print(f"{label} no verdict", flush=True)
        return None
    v = json.load(open(vp))
    v.update(
        agent_started_at=t0,
        agent_ended_at=t1,
        wall_s=t1 - t0,
        first_success_s=round(v["first_success_at"] - t0, 1) if v.get("first_success_at") else None,
        **(extra or {}),
    )
    with open(vp + ".tmp", "w") as f:
        json.dump(v, f, indent=1)
    os.replace(vp + ".tmp", vp)
    print(
        f"{label} {'success' if v['success'] else 'FAIL'} first {v.get('first_success_step')} at {v.get('first_success_s')} s steps {v['steps_used']} wall {v['wall_s']} s ended_by {v.get('ended_by')}",
        flush=True,
    )
    from plami.stats import episode_stats

    try:
        print(episode_stats.summary_line(episode_stats.write(folder)), flush=True)
    except Exception as e:
        print(f"{label} stats failed: {e}", flush=True)
    return v


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("close")
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--by", required=True)
    f = sub.add_parser("finish")
    f.add_argument("--folder", required=True)
    f.add_argument("--t0", type=int, required=True)
    f.add_argument("--t1", type=int, required=True)
    m = sub.add_parser("compose")
    m.add_argument("--folder", required=True)
    m.add_argument("--toolset", required=True)
    m.add_argument("--task-text", required=True)
    a = p.parse_args()
    if a.cmd == "compose":
        compose(a.folder, a.toolset, a.task_text)
    elif a.cmd == "close":
        close(a.port, a.by)
    else:
        sys.exit(0 if finish(a.folder, a.t0, a.t1) is not None else 1)


if __name__ == "__main__":
    main()
