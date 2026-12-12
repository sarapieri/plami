"""Codex CLI session -> agent.jsonl and codex_usage.json."""

import glob, json, os, sys
from datetime import datetime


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


def epoch(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() if iso else None


def text_of(result):
    """The text blocks of an MCP tool result."""
    return "\n".join(c.get("text", "") for c in (result or {}).get("content") or [] if c.get("type") == "text")


def main(log_path, tools_path, out_path, sessions_dir):
    files = sorted(glob.glob(os.path.join(sessions_dir, "**", "rollout-*.jsonl"), recursive=True))
    if len(files) != 1:
        sys.exit(f"expected one Codex session file under {sessions_dir}, found {len(files)}")
    events = load_jsonl(files[0])
    tool_rows = load_jsonl(tools_path)
    k = 0
    pending = []
    turns, cur, last_end, compactions = (
        [],
        {"text": [], "code": [], "calls": [], "t_first": None, "compaction": None},
        None,
        0,
    )
    usage_total, limits = None, None
    for e in events:
        t = epoch(e.get("timestamp"))
        p = e.get("payload") or {}
        et, pt = e.get("type"), p.get("type")
        if et == "session_meta" and last_end is None:
            last_end = t
        item = p.get("item") or {}
        if et == "event_msg" and pt == "item_completed" and item.get("type") == "AgentMessage":
            cur["text"].append(" ".join(c.get("text", "") for c in item.get("content") or []))
            cur["t_first"] = cur["t_first"] or (item.get("completed_at_ms") or 0) / 1000 or t
        elif et == "response_item" and pt == "custom_tool_call":
            cur["code"].append(p.get("input") or "")
            cur["t_first"] = cur["t_first"] or t
        elif (
            et == "event_msg"
            and pt == "item_completed"
            and item.get("type") == "McpToolCall"
            and item.get("server") == "robot"
        ):
            row = {
                "tool": item.get("tool"),
                "args": item.get("arguments") or {},
                "tool_s": None,
                "images": None,
                "result": text_of(item.get("result"))[:4000],
            }
            if k < len(tool_rows) and tool_rows[k].get("tool") == row["tool"]:
                tr = tool_rows[k]
                row.update(tool_s=tr.get("wall_s"), images=tr.get("images"))
                k += 1
            row["t0"] = tool_rows[k - 1].get("t0") if row["tool_s"] is not None else None
            pending.append(row)
        elif "compact" in str(et).lower() or "compact" in str(pt).lower():
            cur["compaction"] = {"record": et if "compact" in str(et).lower() else pt, "t": t}
            compactions += 1
        elif et == "event_msg" and pt == "token_count" and (p.get("info") or {}).get("last_token_usage"):
            info = p["info"]
            u = info["last_token_usage"]
            usage_total = info.get("total_token_usage")
            rl = p.get("rate_limits") or {}
            limits = {
                "plan": rl.get("plan_type"),
                "five_hour_used_percent": (rl.get("primary") or {}).get("used_percent"),
                "weekly_used_percent": (rl.get("secondary") or {}).get("used_percent"),
                "limit_reached": rl.get("rate_limit_reached_type"),
            }
            t_out = cur["t_first"] or t
            model_s = max(t_out - last_end, 0.0) if (t_out and last_end) else None
            turns.append(
                {
                    "turn": len(turns) + 1,
                    "t_epoch": round(t_out, 1) if t_out else None,
                    "model_s": round(model_s, 2) if model_s is not None else None,
                    "text": " ".join(cur["text"]).strip()[:4000],
                    "code": [c[:4000] for c in cur["code"]],
                    "usage": {
                        "prompt_tokens": u.get("input_tokens", 0),
                        "completion_tokens": u.get("output_tokens", 0),
                        "thinking_tokens": u.get("reasoning_output_tokens", 0),
                        "cache_read_input_tokens": u.get("cached_input_tokens", 0),
                        **{kk: v for kk, v in limits.items() if v is not None},
                    },
                    "calls": cur["calls"],
                    **({"compaction": cur["compaction"]} if cur["compaction"] else {}),
                }
            )
            last_end = t
            cur = {"text": [], "code": [], "calls": [], "t_first": None, "compaction": None}
    for row in pending:
        t_call = row.pop("t0")
        owner = next(
            (
                r
                for r in reversed(turns)
                if t_call is not None and r["t_epoch"] is not None and r["t_epoch"] <= t_call + 0.5
            ),
            turns[-1] if turns else None,
        )
        if owner is not None:
            owner["calls"].append(row)
    t0 = turns[0]["t_epoch"] if turns else None
    for r in turns:
        r["t"] = round(r["t_epoch"] - t0, 1) if (r["t_epoch"] is not None and t0 is not None) else None
    with open(out_path, "w") as f:
        for row in turns:
            f.write(json.dumps(row) + "\n")
    finished = next((e.get("usage") for e in load_jsonl(log_path) if e.get("type") == "turn.completed"), None)
    json.dump(
        {
            "session_file": os.path.relpath(files[0], os.path.dirname(out_path)),
            "model_calls": len(turns),
            "total_token_usage": usage_total,
            "exec_turn_completed_usage": finished,
            "plan_limits_after": limits,
            "compactions": compactions,
            "robot_calls": sum(len(r["calls"]) for r in turns),
            "matched_with_tools_jsonl": k,
            "tools_jsonl_rows": len(tool_rows),
        },
        open(os.path.join(os.path.dirname(out_path), "codex_usage.json"), "w"),
        indent=1,
    )
    print(
        f"{len(turns)} model calls, {sum(len(r['calls']) for r in turns)} robot calls ({k} of {len(tool_rows)} matched with tools.jsonl) -> {out_path}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])
