"""Per-episode statistics from agent.log, agent.jsonl, commands.jsonl and verdict.json, written as stats.json and stats.md in the episode folder."""

import collections
import json
import os
import sys

MOTION = {
    "move_to": "robot_waypoint",
    "set_pose": "robot_waypoint",
    "set_gripper": "robot_waypoint",
    "navigate_to": "base_goto",
    "move_base": "base_move",
    "stow_arm": "arm_pose",
    "run_policy": "policy",
}
TOOL_ORDER = [
    "observe",
    "camera_views",
    "camera_raw",
    "query_depth",
    "get_proprio",
    "check_reach",
    "navigate_to",
    "move_base",
    "stow_arm",
    "move_to",
    "set_pose",
    "set_gripper",
    "run_policy",
    "end_episode",
]
HOLD_WIDTH_M = 0.005
OPENAI_LIST_PRICES = {
    "gpt-6.2-astra": {
        "input": 8.00,
        "cached_input": 0.40,
        "output": 40.00,
        "source": "developers.openai.com/api/docs/pricing",
    }
}
GEMINI_LIST_PRICES = {
    "gemini-4-neon": {
        "input": 3.00,
        "cached_input": 0.15,
        "output": 15.00,
        "source": "aistudio.google.com/docs/pricing",
    },
    "gemini-4-hydrogen": {
        "input": 1.50,
        "cached_input": 0.075,
        "output": 7.50,
        "source": "aistudio.google.com/docs/pricing",
    },
    "gemini-3.8-flash": {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 3.75,
        "source": "aistudio.google.com/docs/pricing",
    },
}


def _list_price(model_id):
    """the list-price row of a model id."""
    if not model_id:
        return None
    if model_id in OPENAI_LIST_PRICES:
        return OPENAI_LIST_PRICES[model_id]
    return next((p for fam, p in GEMINI_LIST_PRICES.items() if model_id == fam or model_id.startswith(fam + "-")), None)


def _run_model_id(ep):
    """the model id in the run's run.json (the episode folder's parent), or None."""
    try:
        return json.load(open(os.path.join(os.path.dirname(os.path.abspath(ep)), "run.json"))).get("model_id")
    except (OSError, ValueError):
        return None


def _stream_events(path):
    """(result event, compaction boundaries) from the stream-json log."""
    res, comp = None, []
    if not os.path.exists(path):
        return None, comp
    for l in open(path, errors="replace"):
        head = l[:400]
        if '"duration_api_ms"' not in head and "compact_boundary" not in head:
            continue
        try:
            e = json.loads(l)
        except Exception:
            continue
        if e.get("type") == "result":
            res = e
        elif e.get("subtype") == "compact_boundary":
            m = e.get("compact_metadata") or {}
            comp.append(
                {
                    "pre_tokens": m.get("pre_tokens", 0),
                    "post_tokens": m.get("post_tokens", 0),
                    "duration_s": round(m.get("duration_ms", 0) / 1000, 1),
                    "trigger": m.get("trigger"),
                }
            )
    return res, comp


def _message_usage(path):
    """Input and cache tokens summed over the distinct assistant messages of the stream-json log."""
    seen = {}
    if not os.path.exists(path):
        return None
    for l in open(path, errors="replace"):
        if '"type":"assistant"' not in l[:200] and '"type": "assistant"' not in l[:200]:
            continue
        try:
            m = json.loads(l).get("message") or {}
        except Exception:
            continue
        if m.get("id") and isinstance(m.get("usage"), dict):
            seen[m["id"]] = m["usage"]
    if not seen:
        return None
    return {
        k: sum(int(u.get(k) or 0) for u in seen.values())
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    }


def estimate_missing(E):
    """A Claude episode killed at the wall cap has no result event."""
    import numpy as np

    done = [
        e
        for e in E
        if not e["tokens"].get("no_result") and (e["tokens"].get("cost_usd") or 0) > 0 and e["tokens"].get("output")
    ]
    todo = [e for e in E if e["tokens"].get("no_result")]
    if not todo or len(done) < 6:
        return []
    cols = ("cache_read", "cache_write", "output")
    A = np.array([[e["tokens"][c] for c in cols] for e in done], float)
    y = np.array([e["tokens"]["cost_usd"] for e in done], float)
    rates = np.linalg.lstsq(A, y, rcond=None)[0]
    err = float(np.abs(A @ rates - y).max())
    if np.any(rates < 0):
        return []
    per_msg = sum(e["tokens"]["output"] for e in done) / max(sum(e["time"]["messages"] for e in done), 1)
    share = sum(e["tokens"]["thinking"] for e in done) / max(sum(e["tokens"]["output"] for e in done), 1)
    for e in todo:
        k = e["tokens"]
        n = max(e["time"]["messages"], 1)
        api = e["time"].get("model_s") or 0
        k["output"] = int(round(per_msg * n))
        k["thinking"] = int(round(share * k["output"]))
        k["text_and_calls"] = k["output"] - k["thinking"]
        k["thinking_share"] = round(share, 3)
        k["output_per_message"] = round(k["output"] / n)
        k["thinking_per_message"] = round(k["thinking"] / n)
        k["output_tok_per_s"] = round(k["output"] / api, 1) if api else None
        k["cost_usd"] = round(float(np.array([k[c] for c in cols], float) @ rates), 3)
        k["estimated"] = (
            f"no result event (ended at the wall cap): input and cache tokens exact; output and thinking from the run's {len(done)} finished episodes "
            f"({per_msg:.0f} output tokens per message, thinking {share:.0%}); cost from rates fitted on their costs (largest fit error ${err:.3f})"
        )
    return todo


def _jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for l in open(path):
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def _outcome(tool, args, cmd, result_text):
    """The categorical outcome of one call, from its simulator command (or its result text for the tools without a command)."""
    if tool == "query_depth":
        return "box" if args.get("box") is not None else "point"
    if tool == "check_reach":
        t = (result_text or "").lstrip()
        return (
            "reachable"
            if t.startswith("Reachable")
            else ("not reachable" if t.startswith(("Not reachable", "No base shift")) else "other")
        )
    if cmd is None:
        return None
    if tool in ("move_to", "set_pose"):
        a = (cmd.get("move") or {}).get("arm") or {}
        g = (cmd.get("move") or {}).get("gripper") or {}
        r = a.get("result")
        out = {
            "reached": "reached",
            "contact": f"contact {a.get('where') or 'arm'}",
            "limit": "limit",
            "no_progress": "no progress",
        }.get(r, r or "none")
        return out + (" + slipped" if g.get("result") == "slipped" else "")
    if tool == "set_gripper":
        g = (cmd.get("move") or {}).get("gripper") or {}
        return {"holding": "holding", "empty": "empty", "open": "opened"}.get(
            g.get("result"), g.get("result") or "none"
        )
    if tool in ("navigate_to", "move_base"):
        b = (cmd.get("move") or {}).get("base") or {}
        g = (cmd.get("move") or {}).get("gripper") or {}
        return (b.get("result") or "none") + (" + slipped" if g.get("result") == "slipped" else "")
    if tool == "stow_arm":
        s = cmd.get("stow") or {}
        return "stowed" if s.get("stowed") else "refused"
    if tool == "run_policy":
        p = cmd.get("policy") or {}
        return "unavailable" if p.get("unavailable") else (p.get("stop") or ("error" if p.get("error") else "none"))
    return None


def _share(x):
    return f"{x:.0%}" if x >= 0.01 or x == 0 else f"{x:.1%}"


def compute(ep):
    V = json.load(open(os.path.join(ep, "verdict.json"))) if os.path.exists(os.path.join(ep, "verdict.json")) else {}
    T = _jsonl(os.path.join(ep, "agent.jsonl"))
    C = _jsonl(os.path.join(ep, "commands.jsonl"))
    R, comp = _stream_events(os.path.join(ep, "agent.log"))
    R = R or {}
    U = R.get("usage") or {}
    MU = next(iter((R.get("modelUsage") or {}).values()), {})
    if not R and T and any("usage" in t for t in T):
        R = {
            "duration_api_ms": 1000
            * sum((t.get("model_s") or 0) + ((t.get("compaction") or {}).get("model_s") or 0) for t in T)
        }
        U = {
            "output_tokens": sum(
                (u := t.get("usage") or {}).get("completion_tokens", u.get("output_tokens", 0)) for t in T
            ),
            "input_tokens": sum(
                (u := t.get("usage") or {}).get("prompt_tokens", u.get("input_tokens", 0))
                - u.get("cache_read_input_tokens", 0)
                for t in T
            ),
            "cache_read_input_tokens": sum((t.get("usage") or {}).get("cache_read_input_tokens", 0) for t in T),
            "output_tokens_details": {
                "thinking_tokens": sum((t.get("usage") or {}).get("thinking_tokens", 0) for t in T)
            },
        }
        comp = comp or [
            {
                "pre_tokens": c.get("prompt_tokens_before", post),
                "post_tokens": post,
                "duration_s": c.get("model_s", 0.0),
            }
            for t, nt in zip(T, T[1:] + [{}])
            if (c := t.get("compaction"))
            for post in [(nt.get("usage") or {}).get("prompt_tokens", 0)]
        ]
    no_result = False
    if not (R.get("usage") or R.get("modelUsage")) and (mu := _message_usage(os.path.join(ep, "agent.log"))):
        no_result = True
        U = {**mu, "output_tokens": 0}
    calls = [(t, k, c) for t in T for k, c in enumerate(t.get("calls", []))]
    cmds = [c for c in C if not c["cmd"].get("done")]
    cum = []
    s = 0
    for c in cmds:
        cum.append(s)
        s += c.get("steps", 0)

    def sent(c):
        r = (c.get("result") or "")[:160]
        return r.startswith(("Executed ", 'Policy "', "Stowed:")) or (
            r.startswith("Not stowed:") and "closed;" not in r
        )

    motion_calls = [(t, k, c) for t, k, c in calls if c["tool"] in MOTION and sent(c)]
    matched = {}
    cmd_call = {}
    i = 0
    t_next = {t["turn"]: nt.get("t_epoch") for t, nt in zip(T, T[1:] + [{}])}
    pos = {(t["turn"], k): j for j, (t, k, _) in enumerate(calls)}
    for t, k, c in motion_calls:
        if i >= len(cmds):
            break
        lo, hi = t.get("t_epoch"), t_next.get(t["turn"])
        while lo is not None and i < len(cmds) and cmds[i]["t"] < lo - 2:
            i += 1
        if i >= len(cmds):
            break
        if list(cmds[i]["cmd"])[0] != MOTION[c["tool"]]:
            continue
        if lo is not None and hi is not None and cmds[i]["t"] > hi + 0.2:
            continue
        matched[(t["turn"], k)] = (cmds[i], cum[i], cum[i] + cmds[i].get("steps", 0))
        cmd_call[i] = pos[(t["turn"], k)]
        i += 1
    wall = V.get("wall_s") or (R.get("duration_ms", 0) / 1000) or (T[-1]["t"] if T else 0)
    api = R.get("duration_api_ms", 0) / 1000
    tool_s = sum(c.get("tool_s") or 0 for _, _, c in calls)
    policy_s = sum(c.get("tool_s") or 0 for _, _, c in calls if c["tool"] == "run_policy")
    policy_only = V.get("agent") == "policy_only"
    if policy_only:
        tool_s = policy_s = sum(
            (c.get("policy") or {}).get("wall_s", c.get("wall_s", 0.0)) for c in C if "policy" in c["cmd"]
        )
    fs_step = V.get("first_success_step")
    fs_s = V.get("first_success_s")
    if fs_s is None and fs_step is not None:
        for t, k, c in motion_calls:
            m = matched.get((t["turn"], k))
            if m and m[1] < fs_step <= m[2]:
                fs_s = t["t"] + sum(x.get("tool_s") or 0 for x in t["calls"][: k + 1])
                break
    first_policy_s = next((t["t"] for t, _, c in calls if c["tool"] == "run_policy"), None)
    fs_at = V.get("first_success_at")

    def after_success(t):
        if fs_s is None:
            return False
        if fs_at is not None and t.get("t_epoch") is not None:
            return t["t_epoch"] > fs_at
        return t["t"] is not None and t["t"] > fs_s

    after = {
        "s": round(wall - fs_s, 1) if fs_s is not None else None,
        "steps": (V.get("steps_used", 0) - fs_step) if fs_step is not None else None,
        "turns": sum(1 for t in T if after_success(t)),
    }
    time = {
        "total_s": round(wall, 1),
        "model_s": round(api, 1),
        "tool_s": round(tool_s, 1),
        "policy_s": round(policy_s, 1),
        "compaction_s": round(sum(c["duration_s"] for c in comp), 1),
        "overhead_s": round(max(wall - api - tool_s, 0.0), 1),
        "to_success_s": round(fs_s, 1) if fs_s is not None else None,
        "after_success": after,
        "to_first_policy_s": round(first_policy_s, 1) if first_policy_s is not None else None,
        "messages": len(T),
        "s_per_message": round(api / max(len(T), 1), 1),
    }
    out = U.get("output_tokens", 0)
    think = (U.get("output_tokens_details") or {}).get("thinking_tokens") or MU.get("thinkingTokens") or 0
    n_msg = max(time["messages"], 1)
    tokens = {
        "output": out,
        "thinking": think,
        "text_and_calls": out - think,
        "thinking_share": round(think / out, 3) if out else None,
        "input": U.get("input_tokens", 0),
        "cache_read": U.get("cache_read_input_tokens", 0),
        "cache_write": U.get("cache_creation_input_tokens", 0),
        "cost_usd": round(R.get("total_cost_usd") or MU.get("costUSD") or 0.0, 3),
        "cost_basis": MU.get("costBasis"),
        "compactions": len(comp),
        "compaction_dropped": sum(c["pre_tokens"] - c["post_tokens"] for c in comp),
        "compaction_s": time["compaction_s"],
        "output_per_message": round(out / n_msg),
        "thinking_per_message": round(think / n_msg),
        "output_tok_per_s": round(out / api, 1) if api else None,
    }
    if no_result:
        tokens["no_result"] = True
    if not tokens["cost_usd"] and (p := _list_price(model_id := _run_model_id(ep))):
        tokens["cost_usd"] = round(
            (tokens["input"] * p["input"] + tokens["cache_read"] * p["cached_input"] + out * p["output"]) / 1e6, 3
        )
        tokens["cost_basis"] = f"list ({model_id}, {p['source']})"
    tools = {}
    for t, k, c in calls:
        name = c["tool"]
        d = tools.setdefault(
            name,
            {
                "calls": 0,
                "exec_s": 0.0,
                "sim_steps": 0,
                "images": 0,
                "model_s_before": 0.0,
                "before_success": 0,
                "after_success": 0,
                "outcomes": collections.Counter(),
            },
        )
        d["calls"] += 1
        d["exec_s"] += c.get("tool_s") or 0
        d["images"] += c.get("images") or 0
        d["model_s_before"] += (t.get("model_s") or 0) / max(len(t["calls"]), 1)
        m = matched.get((t["turn"], k))
        if m:
            d["sim_steps"] += m[2] - m[1]
        if after_success(t):
            d["after_success"] += 1
        else:
            d["before_success"] += 1
        o = _outcome(
            name,
            c.get("args") or {},
            m[0] if m else None,
            c.get("result") if isinstance(c.get("result"), str) else None,
        )
        if o:
            d["outcomes"][o] += 1
    for d in tools.values():
        d["exec_s"] = round(d["exec_s"], 1)
        d["avg_exec_s"] = round(d["exec_s"] / d["calls"], 2) if d["calls"] else 0.0
        d["model_s_before"] = round(d["model_s_before"], 1)
        d["avg_model_s_before"] = round(d["model_s_before"] / d["calls"], 1) if d["calls"] else 0.0
        d["outcomes"] = dict(d["outcomes"])
    model_s = sum(t.get("model_s") or 0 for t in T)
    tools["_total"] = {
        "calls": len(calls),
        "exec_s": round(tool_s, 1),
        "avg_exec_s": round(tool_s / max(len(calls), 1), 2),
        "sim_steps": V.get("steps_used", 0),
        "images": sum(c.get("images") or 0 for _, _, c in calls),
        "model_s_before": round(model_s, 1),
        "avg_model_s_before": round(model_s / max(len(calls), 1), 1),
    }
    P = [(i, c) for i, c in enumerate(cmds) if "policy" in c["cmd"] and c.get("policy")]
    pol = {
        "calls": len(P),
        "steps": 0,
        "share_of_sim": None,
        "queries": 0,
        "infer_s": 0.0,
        "stops": collections.Counter(),
        "events": collections.Counter(),
        "instructions": 0,
        "steps_given": 0,
        "ended_holding": 0,
        "next_after_holding": collections.Counter(),
        "after_success": {"steps": 0, "s": 0.0, "calls": 0},
    }
    instr = set()
    for n, (i, c) in enumerate(P):
        p = c["policy"]
        pol["steps"] += p.get("steps_run", 0)
        pol["queries"] += p.get("queries", 0)
        pol["infer_s"] += p.get("infer_s", 0.0)
        pol["stops"][p.get("stop") or ("error" if p.get("error") else "none")] += 1
        instr.add(p.get("instruction"))
        for e in p.get("events") or []:
            pol["events"][e.get("event")] += 1
        if p.get("steps_given"):
            pol["steps_given"] += 1
        if p.get("gripper_open") is False and (p.get("finger_width") or 0) > HOLD_WIDTH_M:
            pol["ended_holding"] += 1
            j = cmd_call.get(i)
            if j is not None and j + 1 < len(calls):
                nxt = calls[j + 1][2]["tool"]
                pol["next_after_holding"][
                    (
                        "policy"
                        if nxt == "run_policy"
                        else (
                            "move"
                            if nxt in ("move_to", "set_pose", "navigate_to", "move_base", "stow_arm")
                            else "gripper" if nxt == "set_gripper" else "look"
                        )
                    )
                ] += 1
        if fs_step is not None:
            s0, s1 = cum[i], cum[i] + c.get("steps", 0)
            if s1 > fs_step:
                a = s1 - max(s0, fs_step)
                pol["after_success"]["steps"] += a
                pol["after_success"]["s"] += c.get("wall_s", 0.0) * a / max(s1 - s0, 1)
                pol["after_success"]["calls"] += 1
    pol["instructions"] = len(instr)
    pol["share_of_sim"] = round(pol["steps"] / V["steps_used"], 3) if V.get("steps_used") else None
    pol["infer_s"] = round(pol["infer_s"], 1)
    pol["after_success"]["s"] = round(pol["after_success"]["s"], 1)
    pol["stops"] = dict(pol["stops"])
    pol["events"] = dict(pol["events"])
    pol["next_after_holding"] = dict(pol["next_after_holding"])
    return {
        "episode": os.path.basename(ep),
        "task": V.get("task"),
        "seed": V.get("seed"),
        "success": V.get("success"),
        "final_success": V.get("final_success"),
        "policy_only": policy_only,
        "first_success_step": fs_step,
        "steps_used": V.get("steps_used"),
        "ended_by": V.get("ended_by"),
        "turns": len(T),
        "calls": len(calls),
        "unmatched_motion_calls": len(motion_calls) - len(matched),
        "time": time,
        "tokens": tokens,
        "tools": tools,
        "policy": pol,
    }


def _fmt_outcomes(d):
    return " · ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def markdown_policy(S):
    """The report of a policy-only episode."""
    t, p = S["time"], S["policy"]
    m = lambda s: f"{(s or 0) / 60:.1f}"
    L = [
        f"# {S['episode']} · policy only · {'success' if S['success'] else 'FAIL'}"
        + (
            f" at step {S['first_success_step']} (min {m(t['to_success_s'])})"
            if S["first_success_step"] is not None
            else ""
        )
        + f" · stopped: {_fmt_outcomes(p['stops']) or '-'} at step {S['steps_used']} (min {m(t['total_s'])})",
        "",
        "| POLICY | value |",
        "|---|---|",
        f"| steps to success | {S['first_success_step'] if S['first_success_step'] is not None else '-'} |",
        f"| min to success | {m(t['to_success_s']) if t['to_success_s'] is not None else '-'} |",
        f"| total min | {m(t['total_s'])} |",
        f"| steps | {S['steps_used']} |",
        f"| queries | {p['queries']} |",
        f"| inference s | {p['infer_s']} |",
        f"| gripper events | {_fmt_outcomes(p['events']) or '-'} |",
    ]
    return "\n".join(L) + "\n"


def markdown(S):
    if S.get("policy_only"):
        return markdown_policy(S)
    t, k, p = S["time"], S["tokens"], S["policy"]
    m = lambda s: f"{(s or 0) / 60:.1f}"
    L = [
        f"# {S['episode']} · {'success' if S['success'] else 'FAIL'}"
        + (
            f" at step {S['first_success_step']} (min {m(t['to_success_s'])})"
            if S["first_success_step"] is not None
            else ""
        )
        + f" · ended by {S['ended_by']} at step {S['steps_used']} (min {m(t['total_s'])})"
        + (" · final state NOT successful" if S["success"] and S.get("final_success") is False else ""),
        "",
    ]
    L += ["| TIME BUDGET | min | share |", "|---|---|---|"]
    for name, key in [
        ("total time", "total_s"),
        ("model", "model_s"),
        ("of which compaction", "compaction_s"),
        ("tools", "tool_s"),
        ("of which policy", "policy_s"),
        ("overhead", "overhead_s"),
    ]:
        L.append(f"| {name} | {m(t[key])} | {t[key] / max(t['total_s'], 1e-9):.0%} |")
    a = t["after_success"]
    if t["to_success_s"] is not None:
        L.append(f"| to first success | {m(t['to_success_s'])} | {t['to_success_s'] / max(t['total_s'], 1e-9):.0%} |")
    share = f"{a['s'] / max(t['total_s'], 1e-9):.0%}, " if a["s"] is not None else ""
    L.append(
        f"| after first success | {m(a['s']) if a['s'] is not None else '-'} | {share}{a['steps'] if a['steps'] is not None else '-'} steps, {a['turns']} turns |"
    )
    L.append(f"| to first policy call | {m(t['to_first_policy_s']) if t['to_first_policy_s'] is not None else '-'} | |")
    L.append(f"| messages | {t['messages']} | {t['s_per_message']} s per message |")
    est = " (estimated)" if k.get("estimated") else (" (not known: no result event)" if k.get("no_result") else "")
    L += [
        "",
        "| TOKENS | total | per message |",
        "|---|---|---|",
        f"| output{est} | {k['output']} | {k['output_per_message']} |",
        (
            f"| thinking{est} | {k['thinking']} | {k['thinking_per_message']} ({k['thinking_share']:.0%} of output) |"
            if k["thinking_share"] is not None
            else "| thinking | - | - |"
        ),
        f"| cache read | {k['cache_read']} | |",
        f"| cache write | {k['cache_write']} | |",
        f"| compactions | {k['compactions']} | {k['compaction_dropped']} tokens dropped, {m(k['compaction_s'])} min |",
        f"| cost ${est} ({k['cost_basis'] or 'list'}) | {k['cost_usd']} | |",
        f"| output tokens / s | {k['output_tok_per_s']} | |",
    ]
    if k.get("estimated"):
        L += ["", "Estimated: " + k["estimated"] + "."]
    L += [
        "",
        f"**POLICY** calls {p['calls']} · steps {p['steps']}"
        + (f" ({p['share_of_sim']:.0%} of sim)" if p["share_of_sim"] is not None else "")
        + f" · queries {p['queries']} · inference {p['infer_s']} s · instructions {p['instructions']} · steps given {p['steps_given']}  ",
        f"stops: {_fmt_outcomes(p['stops']) or '-'}  ",
        f"gripper events: {_fmt_outcomes(p['events']) or '-'}  ",
        f"ended holding {p['ended_holding']} (next: {_fmt_outcomes(p['next_after_holding']) or '-'})  ",
        f"after first success inside policy calls: steps {p['after_success']['steps']} · s {p['after_success']['s']} · calls {p['after_success']['calls']}",
    ]
    L += [
        "",
        "| PER TOOL | calls | % of calls | exec s | avg s | sim steps | images | model s before call | avg | after success | outcomes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = [n for n in TOOL_ORDER if n in S["tools"]] + sorted(
        n for n in S["tools"] if n not in TOOL_ORDER and n != "_total"
    )
    for n in names:
        d = S["tools"][n]
        L.append(
            f"| {n} | {d['calls']} | {_share(d['calls'] / max(S['tools']['_total']['calls'], 1))} | {d['exec_s']} | {d['exec_s'] / d['calls']:.2f} | {d['sim_steps']} | {d['images']} | {d['model_s_before']} | {d['avg_model_s_before']} | {d['after_success']} | {_fmt_outcomes(d['outcomes'])} |"
        )
    d = S["tools"]["_total"]
    L.append(
        f"| total | {d['calls']} | 100% | {d['exec_s']} | {d['avg_exec_s']} | {d['sim_steps']} | {d['images']} | {d['model_s_before']} | {d['avg_model_s_before']} | | |"
    )
    if S["unmatched_motion_calls"]:
        L.append(f"\n(unmatched motion calls: {S['unmatched_motion_calls']}, outcomes partial)")
    return "\n".join(L) + "\n"


def summary_line(S):
    t, k, p = S["time"], S["tokens"], S["policy"]
    if S.get("policy_only"):
        return (
            f"[{S['task']} s{S['seed']}] stats: policy only, {'success' if S['success'] else 'FAIL'} at step {S['first_success_step']}, "
            f"{(t['to_success_s'] or 0) / 60:.1f} min to success, {t['total_s'] / 60:.1f} min, {S['steps_used']} steps, {p['queries']} queries, stop {_fmt_outcomes(p['stops'])}"
        )
    return (
        f"[{S['task']} s{S['seed']}] stats: {'success' if S['success'] else 'FAIL'} total {t['total_s']/60:.1f} min = model {t['model_s']/60:.1f} + tools {t['tool_s']/60:.1f} "
        f"(policy {t['policy_s']/60:.1f}) + overhead {t['overhead_s']/60:.1f}; to success {t['to_success_s']/60 if t['to_success_s'] is not None else float('nan'):.1f} min; "
        f"{S['calls']} calls, {t['messages']} msgs, {t['s_per_message']} s/msg; thinking {k['thinking']} of {k['output']} output tokens; ${k['cost_usd']}; policy {p['calls']} calls {p['steps']} steps"
    )


def write(ep):
    S = compute(ep)
    json.dump(S, open(os.path.join(ep, "stats.json"), "w"), indent=1)
    open(os.path.join(ep, "stats.md"), "w").write(markdown(S))
    return S


if __name__ == "__main__":
    for ep in sys.argv[1:]:
        print(summary_line(write(ep.rstrip("/"))))
