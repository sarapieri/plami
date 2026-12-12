"""Claude Code stream-json transcript -> agent.jsonl."""

import json, re, sys
from datetime import datetime, timezone

MCP_PREFIX = re.compile(r"^mcp__[a-z0-9]+__")


def load_jsonl(path):
    rows = []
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
    """Event timestamp in seconds, if the CLI wrote one."""
    for k in ("timestamp", "ts", "time"):
        v = ev.get(k)
        if isinstance(v, (int, float)):
            return float(v) / (1000 if v > 1e11 else 1)
        if isinstance(v, str):
            try:
                return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
    return None


def main(stream_path, tools_path, out_path):
    events = load_jsonl(stream_path)
    tool_rows = load_jsonl(tools_path) if tools_path else []
    tool_ts = []
    for r in tool_rows:
        try:
            tool_ts.append(datetime.strptime(r["t"], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        except Exception:
            tool_ts.append(None)
    merged = []
    for ev in events:
        if ev.get("type") != "assistant":
            continue
        msg = ev.get("message") or {}
        if merged and merged[-1]["message"].get("id") == msg.get("id") and msg.get("id"):
            merged[-1]["message"]["content"] = list(merged[-1]["message"].get("content") or []) + list(
                msg.get("content") or []
            )
            if msg.get("usage"):
                merged[-1]["message"]["usage"] = msg["usage"]
        else:
            merged.append({**ev, "message": {**msg, "content": list(msg.get("content") or [])}})
    results = {}
    for ev in events:
        if ev.get("type") != "user":
            continue
        for c in (ev.get("message") or {}).get("content") or []:
            if isinstance(c, dict) and c.get("type") == "tool_result":
                cc = c.get("content")
                txt = (
                    "\n".join(x.get("text", "") for x in cc if isinstance(x, dict) and x.get("type") == "text")
                    if isinstance(cc, list)
                    else str(cc or "")
                )
                results[c.get("tool_use_id")] = "\n".join(
                    ln for ln in txt.split("\n") if not ln.startswith("[Image: source: ")
                )
    turns, k, t0, last_t, last_tool_s = [], 0, None, None, 0.0
    for ev in merged:
        msg = ev.get("message") or {}
        content = msg.get("content") or []
        text = " ".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
        calls = []
        for c in content:
            if c.get("type") != "tool_use":
                continue
            name = MCP_PREFIX.sub("", c.get("name") or "")
            row = {
                "tool": name,
                "args": c.get("input") or {},
                "tool_s": None,
                "images": None,
                "result": results.get(c.get("id"), ""),
            }
            if k < len(tool_rows) and tool_rows[k].get("tool") == name:
                tr = tool_rows[k]
                row.update(
                    tool_s=tr.get("wall_s"), images=tr.get("images"), result=row["result"] or tr.get("result", "")
                )
                k += 1
            calls.append(row)
        if not text and not calls:
            continue
        t = ts(ev)
        if t is None and calls and k - len(calls) < len(tool_ts):
            t = tool_ts[k - len(calls)]
        if t0 is None:
            t0 = t
        model_s = max(t - last_t - last_tool_s, 0.0) if (t is not None and last_t is not None) else None
        last_t = t
        last_tool_s = sum(c.get("tool_s") or 0 for c in calls)
        usage = msg.get("usage")
        turns.append(
            {
                "turn": len(turns) + 1,
                "t": round(t - t0, 1) if (t is not None and t0 is not None) else None,
                "t_epoch": round(t, 1) if t is not None else None,
                "model_s": round(model_s, 2) if model_s is not None else None,
                "text": text[:4000],
                "usage": (
                    {
                        kk: usage[kk]
                        for kk in ("input_tokens", "output_tokens", "cache_read_input_tokens")
                        if usage and kk in usage
                    }
                    if usage
                    else None
                ),
                "calls": calls,
            }
        )
    with open(out_path, "w") as f:
        for row in turns:
            f.write(json.dumps(row) + "\n")
    print(
        f"{len(turns)} turns, {sum(len(r['calls']) for r in turns)} tool calls ({k} matched with tools.jsonl) -> {out_path}"
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else "agent.jsonl")
