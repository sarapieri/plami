"""Antigravity CLI (agy) episode -> agent.jsonl and agy_usage.json.

usage: python -m plami.agent.gemini.transcript <agent.log> <screenshots/tools.jsonl> <out agent.jsonl> <agy state folder> [box_probe.txt]
"""

import ast, glob, json, os, re, sys
from datetime import datetime

VIEWERS = ("read_file", "view_file")
ROBOT = "mcp_robot_"


def load_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def ts(ev):
    """Record time in seconds, if agy wrote one."""
    for k in ("timestamp", "ts", "time", "created_at", "completed_at_ms"):
        v = ev.get(k)
        if isinstance(v, (int, float)):
            return float(v) / (1000 if v > 1e11 else 1)
        if isinstance(v, str):
            try:
                return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
    return None


def tools_offered(state_dir):
    """The tools the model was offered, read from agy's conversation database."""
    best = None
    for db in glob.glob(os.path.join(state_dir, "conversations", "*.db")):
        strs = re.findall(rb"[\x09\x20-\x7e]{4,}", open(db, "rb").read())
        for i in [j for j, x in enumerate(strs) if x.strip() == b"Chat Messages"]:
            names = []
            while i > 0 and re.fullmatch(rb"[^A-Za-z]?[a-z][a-z0-9_]{2,}", strs[i - 1].strip()):
                i -= 1
                names.append(re.sub(rb"^[^a-z]", b"", strs[i].strip()).decode())
            if names and (best is None or len(names) > len(best)):
                best = names[::-1]
    return best


def text_of(info):
    r = info.get("result") if isinstance(info.get("result"), (str, dict, list)) else info.get("output")
    return (r if isinstance(r, str) else json.dumps(r) if r is not None else "")[:4000]


def main(log_path, tools_path, out_path, state_dir, probe_path=None):
    events = load_jsonl(log_path)
    tool_rows = load_jsonl(tools_path)
    k = 0
    turns, cur, text, compactions, results, names = [], None, "", 0, [], {}
    seen = set()
    files = sorted(
        glob.glob(os.path.join(state_dir, "brain", "*", ".system_generated", "logs", "transcript_full.jsonl"))
    )
    rows = [r for f in files for r in load_jsonl(f) if r.get("type") in ("PLANNER_RESPONSE", "CHECKPOINT")]
    calls_rows = [r for r in rows if r.get("type") == "PLANNER_RESPONSE"]
    num = lambda r, key: int(r.get(key) or 0)
    use = lambda r: {
        "prompt_tokens": num(r, "input_tokens") + num(r, "cache_read_tokens"),
        "completion_tokens": num(r, "output_tokens"),
        "cache_read_input_tokens": num(r, "cache_read_tokens"),
    }
    by_step = {str(r.get("step_index")): r for r in calls_rows}

    def open_turn(step):
        """One model call."""
        row = by_step.get(str(step.get("step_index"))) or {}
        t = ts(row)
        d = step.get("duration_seconds")
        d = float(d) if d not in (None, "") else None
        u = step.get("usage") or {}
        usage = (
            {
                "prompt_tokens": int(u.get("input_tokens") or 0) + int(u.get("cache_read_tokens") or 0),
                "completion_tokens": int(u.get("output_tokens") or 0),
                "thinking_tokens": int(u.get("thinking_tokens") or 0),
                "cache_read_input_tokens": int(u.get("cache_read_tokens") or 0),
            }
            if u
            else use(row) if row else {}
        )
        return {
            "turn": len(turns) + 1,
            "t_epoch": round(t + (d or 0.0), 1) if t else None,
            "model_s": round(d, 2) if d is not None else None,
            "text": "",
            "usage": usage,
            "calls": [],
            "viewer_calls": 0,
            "viewer_s": 0.0,
        }

    for e in events:
        step = e.get("step_update") or {}
        if e.get("event") == "compaction":
            compactions += 1
        if e.get("event") == "result":
            results.append(e.get("result") or {})
        if step.get("text_delta"):
            text += step["text_delta"]
        key = (step.get("conversation_id"), step.get("step_index"), step.get("step_type"))
        if step.get("state") not in ("DONE", "ERROR") or (key[1] is not None and key in seen):
            continue
        seen.add(key)
        if step.get("step_type") == "agent_response":
            if cur is not None:
                turns.append(cur)
            cur = open_turn(step)
            cur["text"] = text.strip()[:4000]
            text = ""
        elif step.get("step_type") == "tool":
            if cur is None:
                cur = open_turn({})
            if text.strip():
                cur["text"] = (cur["text"] + " " + text.strip()).strip()[:4000]
                text = ""
            info = step.get("tool_info") or {}
            name = info.get("name") or step.get("tool_name") or "tool"
            args = info.get("parameters") or {}
            if name == "call_mcp_tool":
                name, args = args.get("ToolName", name), args.get("Arguments") or {}
            elif name.startswith(ROBOT):
                name = name[len(ROBOT) :]
            elif name in VIEWERS:
                cur["viewer_calls"] += 1
                cur["viewer_s"] = round(cur["viewer_s"] + float(step.get("duration_seconds") or 0), 2)
                names[name] = names.get(name, 0) + 1
                continue
            names[name] = names.get(name, 0) + 1
            row = {"tool": name, "args": args, "tool_s": None, "images": None, "result": text_of(info)}
            if info.get("error"):
                row["error"] = str(info["error"])[:1000]
            elif k < len(tool_rows) and tool_rows[k].get("tool") == name:
                tr = tool_rows[k]
                row.update(tool_s=tr.get("wall_s"), images=tr.get("images"))
                k += 1
            cur["calls"].append(row)
    if cur is not None:
        turns.append(cur)
    total = {
        kk: sum(tn["usage"].get(kk, 0) for tn in turns)
        for kk in ("prompt_tokens", "completion_tokens", "thinking_tokens", "cache_read_input_tokens")
    }
    total_rows = {
        kk: sum(use(r)[kk] for r in rows) for kk in ("prompt_tokens", "completion_tokens", "cache_read_input_tokens")
    }
    t0 = next((tn["t_epoch"] for tn in turns if tn["t_epoch"] is not None), None)
    for tn in turns:
        tn["t"] = round(tn["t_epoch"] - t0, 1) if (tn["t_epoch"] is not None and t0 is not None) else None
    with open(out_path, "w") as f:
        for tn in turns:
            f.write(json.dumps(tn) + "\n")
    cached = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(state_dir, "mcp", "robot", "*.json")))
    served = []
    if probe_path and os.path.exists(probe_path):
        m = re.search(r"^tool server check OK: (\[.*\])", open(probe_path, errors="replace").read(), re.M)
        if m:
            served = sorted(ast.literal_eval(m.group(1)))
    other = sorted(n for n in names if n not in VIEWERS and n not in served and n not in cached)
    offered = tools_offered(state_dir)
    offered_robot = sorted(n[len(ROBOT) :] for n in offered if n.startswith(ROBOT)) if offered else None
    offered_other = sorted(n for n in offered if not n.startswith(ROBOT)) if offered else None
    json.dump(
        {
            "model_calls": len(turns),
            "transcript_rows": len(rows),
            "transcript_model_calls": len(calls_rows),
            "total_usage": total,
            "total_usage_transcript": total_rows,
            "usage_sources_agree": all(total[kk] == total_rows[kk] for kk in total_rows),
            "stream_results": [{kk: r.get(kk) for kk in ("status", "error", "usage", "num_turns")} for r in results],
            "compactions": compactions,
            "checkpoints": len(rows) - len(calls_rows),
            "robot_calls": sum(len(tn["calls"]) for tn in turns),
            "matched_with_tools_jsonl": k,
            "tools_jsonl_rows": len(tool_rows),
            "tools_called": names,
            "tools_server": served,
            "tools_schema_cached": cached,
            "tools_offered_robot": offered_robot,
            "tools_offered_other": offered_other,
            "tools_missing_for_agent": sorted(set(served) - set(offered_robot)) if offered_robot is not None else None,
            "tools_outside_the_list": other,
        },
        open(os.path.join(os.path.dirname(out_path), "agy_usage.json"), "w"),
        indent=1,
    )
    if offered is None:
        print("TOOL LIST: the offered tools were not found in agy's conversation database")
    elif set(offered_robot) != set(served):
        print(f"TOOL LIST: robot tools offered {offered_robot} differ from the tool server's {served}")
    else:
        print(f"tools offered: the {len(offered_robot)} robot tools and {offered_other}")
    if other:
        print(f"TOOL LIST: the model called tools outside the robot tools and the file viewer: {other}")
    print(
        f"{len(turns)} model calls, {sum(len(tn['calls']) for tn in turns)} robot calls ({k} of {len(tool_rows)} matched with tools.jsonl), "
        f"{sum(names.get(v, 0) for v in VIEWERS)} file-viewer calls -> {out_path}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:6])
