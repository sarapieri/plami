"""Run a Codex or agy episode and stop it at the turn cap (those CLIs have no turn limit of their own).

usage: python3 run_capped.py agy|codex <cap> <flag file> <agent.log> <agent.err> <codex sessions folder | -> -- <command ...>
"""

import glob, json, os, subprocess, sys, time

kind, cap, flag, log, err, src = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
cmd = sys.argv[sys.argv.index("--") + 1 :]
n, seen = 0, set()


def is_turn(line):
    if ("token_count" if kind == "codex" else "agent_response") not in line:
        return False
    try:
        e = json.loads(line)
    except ValueError:
        return False
    if kind == "codex":
        p = e.get("payload") or {}
        return (
            e.get("type") == "event_msg"
            and p.get("type") == "token_count"
            and bool((p.get("info") or {}).get("last_token_usage"))
        )
    s = e.get("step_update") or {}
    key = (s.get("conversation_id"), s.get("step_index"))
    if s.get("step_type") != "agent_response" or s.get("state") != "DONE" or (key[1] is not None and key in seen):
        return False
    seen.add(key)
    return True


def stop(proc):
    open(flag, "w").write("%d\n" % n)
    proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()


with open(err, "wb") as ferr:
    if kind == "agy":
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=ferr)
        with open(log, "wb") as flog:
            for raw in proc.stdout:
                flog.write(raw)
                flog.flush()
                n += is_turn(raw.decode("utf-8", "replace"))
                if n >= cap:
                    stop(proc)
                    break
            for raw in proc.stdout:
                flog.write(raw)
    else:
        with open(log, "wb") as flog:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=flog, stderr=ferr)
            pos, tail = {}, {}
            while True:
                done = proc.poll() is not None
                for f in glob.glob(os.path.join(src, "**", "rollout-*.jsonl"), recursive=True):
                    with open(f, "rb") as fh:
                        fh.seek(pos.get(f, 0))
                        data = tail.get(f, b"") + fh.read()
                        pos[f] = fh.tell()
                    lines = data.split(b"\n")
                    tail[f] = lines.pop()
                    n += sum(is_turn(l.decode("utf-8", "replace")) for l in lines)
                if done:
                    break
                if n >= cap:
                    stop(proc)
                    break
                time.sleep(0.5)
sys.exit(proc.wait())
