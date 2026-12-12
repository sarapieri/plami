"""Run-level statistics."""

import collections
import glob
import json
import os
import sys

from plami.stats import episode_stats
from plami.stats.results import COMP_SEEN, COMP_UNSEEN

ATOMIC = {
    "AdjustToasterOvenTemperature",
    "AdjustWaterTemperature",
    "CloseBlenderLid",
    "CloseCabinet",
    "CloseDishwasher",
    "CloseDrawer",
    "CloseElectricKettleLid",
    "CloseFridge",
    "CloseFridgeDrawer",
    "CloseMicrowave",
    "CloseOven",
    "CloseStandMixerHead",
    "CloseToasterOvenDoor",
    "CoffeeServeMug",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenBlenderLid",
    "OpenCabinet",
    "OpenDishwasher",
    "OpenDrawer",
    "OpenElectricKettleLid",
    "OpenFridge",
    "OpenFridgeDrawer",
    "OpenMicrowave",
    "OpenOven",
    "OpenStandMixerHead",
    "OpenToasterOvenDoor",
    "PickPlaceCabinetToCounter",
    "PickPlaceCounterToBlender",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToDrawer",
    "PickPlaceCounterToMicrowave",
    "PickPlaceCounterToOven",
    "PickPlaceCounterToSink",
    "PickPlaceCounterToStandMixer",
    "PickPlaceCounterToStove",
    "PickPlaceCounterToToasterOven",
    "PickPlaceDrawerToCounter",
    "PickPlaceFridgeDrawerToShelf",
    "PickPlaceFridgeShelfToDrawer",
    "PickPlaceMicrowaveToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceStoveToCounter",
    "PickPlaceToasterOvenToCounter",
    "PickPlaceToasterToCounter",
    "PreheatOven",
    "SlideDishwasherRack",
    "SlideOvenRack",
    "SlideToasterOvenRack",
    "StartCoffeeMachine",
    "TurnOffMicrowave",
    "TurnOffSinkFaucet",
    "TurnOffStove",
    "TurnOnBlender",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
    "TurnOnStove",
    "TurnOnToaster",
    "TurnOnToasterOven",
    "TurnSinkSpout",
    "MakeIcedCoffee",
    "CheesyBread",
    "LowerHeat",
    "PackDessert",
}


def is_atomic(task):
    try:
        from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS

        return task in ATOMIC_TASK_DATASETS
    except Exception:
        return task in ATOMIC


ROBOVOLO = {
    l.split()[0]
    for l in open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "robolab", "tasks", "all126.txt")
    )
    if l.strip() and not l.startswith("#")
}
SPLITS = ["atomic", "composite seen", "composite unseen", "composite (not in target50)", "RoboVoLo"]


def split_of(task):
    """The task's group: a RoboCasa365 split, or RoboVoLo."""
    if task in ROBOVOLO:
        return "RoboVoLo"
    if is_atomic(task):
        return "atomic"
    return (
        "composite seen"
        if task in COMP_SEEN
        else "composite unseen" if task in COMP_UNSEEN else "composite (not in target50)"
    )


def pct(x):
    return f"{x:.0%}" if x is not None else "-"


def _group(E, keys):
    """Totals and per-episode means over a list of episode stats for the given (section, key) pairs."""
    out = {}
    for sec, key in keys:
        vals = [e[sec][key] for e in E if e[sec].get(key) is not None]
        out[key] = {
            "total": round(sum(vals), 1),
            "mean": round(sum(vals) / len(vals), 1) if vals else None,
            "n": len(vals),
        }
    return out


def aggregate(E):
    G = {}
    for name, sel in [(s, [e for e in E if split_of(e["task"]) == s]) for s in SPLITS] + [("all", E)]:
        if not sel:
            continue
        ok = [e for e in sel if e["success"]]
        g = {
            "episodes": len(sel),
            "successes": len(ok),
            "final_not_successful": sum(1 for e in ok if e.get("final_success") is False),
        }
        g["time"] = _group(
            sel,
            [
                ("time", k)
                for k in (
                    "total_s",
                    "model_s",
                    "compaction_s",
                    "tool_s",
                    "policy_s",
                    "overhead_s",
                    "to_first_policy_s",
                    "messages",
                )
            ],
        )
        g["time"]["to_success_s"] = _group(ok, [("time", "to_success_s")])["to_success_s"]
        n_msg = g["time"]["messages"]["total"] or 1
        spm = round(g["time"]["model_s"]["total"] / n_msg, 1)
        g["time"]["s_per_message"] = {"total": spm, "mean": spm, "n": len(sel)}
        ok_total = sum(e["time"]["total_s"] for e in ok)
        g["time"]["to_success_share"] = round(g["time"]["to_success_s"]["total"] / ok_total, 3) if ok_total else None
        g["time"]["after_success_share"] = (
            round(sum(e["time"]["after_success"]["s"] or 0 for e in ok) / ok_total, 3) if ok_total else None
        )
        g["time"]["after_success_s"] = {
            "total": round(sum(e["time"]["after_success"]["s"] or 0 for e in ok), 1),
            "mean": round(sum(e["time"]["after_success"]["s"] or 0 for e in ok) / len(ok), 1) if ok else None,
            "n": len(ok),
        }
        g["time"]["after_success_steps"] = {
            "total": sum(e["time"]["after_success"]["steps"] or 0 for e in ok),
            "mean": round(sum(e["time"]["after_success"]["steps"] or 0 for e in ok) / len(ok), 1) if ok else None,
            "n": len(ok),
        }
        g["tokens"] = _group(
            sel,
            [
                ("tokens", k)
                for k in (
                    "output",
                    "thinking",
                    "text_and_calls",
                    "input",
                    "cache_read",
                    "cache_write",
                    "cost_usd",
                    "compactions",
                    "compaction_dropped",
                )
            ],
        )
        g["tokens"]["thinking_share"] = (
            round(g["tokens"]["thinking"]["total"] / g["tokens"]["output"]["total"], 3)
            if g["tokens"]["output"]["total"]
            else None
        )
        tools = {}
        for e in sel:
            for n, d in e["tools"].items():
                if n == "_total":
                    continue
                t = tools.setdefault(
                    n,
                    {
                        "calls": 0,
                        "exec_s": 0.0,
                        "sim_steps": 0,
                        "images": 0,
                        "model_s_before": 0.0,
                        "after_success": 0,
                        "outcomes": collections.Counter(),
                    },
                )
                for k in ("calls", "exec_s", "sim_steps", "images", "model_s_before", "after_success"):
                    t[k] += d[k]
                t["outcomes"].update(d["outcomes"])
        for t in tools.values():
            t["exec_s"] = round(t["exec_s"], 1)
            t["model_s_before"] = round(t["model_s_before"], 1)
            t["calls_per_episode"] = round(t["calls"] / len(sel), 1)
            t["avg_exec_s"] = round(t["exec_s"] / t["calls"], 2) if t["calls"] else 0.0
            t["avg_model_s_before"] = round(t["model_s_before"] / t["calls"], 1) if t["calls"] else 0.0
            t["outcomes"] = dict(t["outcomes"])
        g["tools"] = tools
        P = [e["policy"] for e in sel]
        pol = {
            "calls": sum(p["calls"] for p in P),
            "steps": sum(p["steps"] for p in P),
            "queries": sum(p["queries"] for p in P),
            "infer_s": round(sum(p["infer_s"] for p in P), 1),
            "instructions": sum(p["instructions"] for p in P),
            "steps_given": sum(p["steps_given"] for p in P),
            "ended_holding": sum(p["ended_holding"] for p in P),
            "stops": dict(sum((collections.Counter(p["stops"]) for p in P), collections.Counter())),
            "events": dict(sum((collections.Counter(p["events"]) for p in P), collections.Counter())),
            "next_after_holding": dict(
                sum((collections.Counter(p["next_after_holding"]) for p in P), collections.Counter())
            ),
            "after_success": {k: round(sum(p["after_success"][k] for p in P), 1) for k in ("steps", "s", "calls")},
            "episodes_with_policy": sum(1 for p in P if p["calls"]),
        }
        steps_all = sum(e["steps_used"] or 0 for e in sel)
        pol["share_of_sim"] = round(pol["steps"] / steps_all, 3) if steps_all else None
        pol["calls_per_episode"] = round(pol["calls"] / len(sel), 1)
        g["calls_per_episode"] = round(sum(e["calls"] for e in sel) / len(sel), 1)
        g["policy"] = pol
        G[name] = g
    return G


def summary_tables(E, G):
    """Summary tables: one row per split and per task, per-episode means."""
    m = lambda s: f"{(s or 0) / 60:.1f}" if s is not None else "-"
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    L = [
        "| split | episodes | success | total min | min to success | steps to success | calls | s/msg | policy calls | policy % sim | thinking k | $ per episode | $ total |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = lambda es: (lambda xs: f"{sum(xs) / len(xs):.0f}" if xs else "-")(
        [e["first_success_step"] for e in es if e["success"] and e["first_success_step"] is not None]
    )
    sel = lambda name: E if name == "all" else [e for e in E if split_of(e["task"]) == name]
    for name, g in G.items():
        T, K, P = g["time"], g["tokens"], g["policy"]
        L.append(
            f"| {name} | {g['episodes']} | {g['successes']} ({g['successes'] / g['episodes']:.0%}) | {m(T['total_s']['mean'])} | {m(T['to_success_s']['mean'])} | {st(sel(name))} | {g['calls_per_episode']} | "
            f"{T['s_per_message']['mean']} | {P['calls_per_episode']} | {pct(P['share_of_sim'])} | {(K['thinking']['mean'] or 0) / 1000:.1f} | {K['cost_usd']['mean'] or 0:.2f} | {K['cost_usd']['total']:.2f} |"
        )
    L += [
        "",
        "| task | split | success | total min | min to success | steps to success | calls | s/msg | policy calls | policy % sim | thinking k | $ per episode |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    by = collections.defaultdict(list)
    for e in E:
        by[e["task"]].append(e)
    for task in sorted(by, key=lambda t: (SPLITS.index(split_of(t)), t)):
        es = by[task]
        ok = [e for e in es if e["success"]]
        msgs = sum(e["time"]["messages"] or 0 for e in es)
        steps = sum(e["steps_used"] or 0 for e in es)
        spm = f"{sum(e['time']['model_s'] for e in es) / msgs:.1f}" if msgs else "-"
        L.append(
            f"| {task} | {split_of(task)} | {len(ok)}/{len(es)} | {m(mean([e['time']['total_s'] for e in es]))} | {m(mean([e['time']['to_success_s'] for e in ok if e['time']['to_success_s'] is not None]))} | {st(es)} | "
            f"{mean([e['calls'] for e in es]):.1f} | {spm} | {mean([e['policy']['calls'] for e in es]):.1f} | "
            f"{pct(sum(e['policy']['steps'] for e in es) / steps if steps else None)} | {mean([e['tokens']['thinking'] for e in es]) / 1000:.1f} | {mean([e['tokens']['cost_usd'] for e in es]):.2f} |"
        )
    return L


def episode_table(E):
    """One row per episode."""
    m = lambda s: f"{(s or 0) / 60:.1f}"
    L = [
        "| task | ok | total min | min to success | steps to success | calls | s/msg | policy calls | policy % sim | thinking k | $ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = sorted(E, key=lambda e: (SPLITS.index(split_of(e["task"])), e["task"], e["seed"]))
    for e in rows:
        t, k, p = e["time"], e["tokens"], e["policy"]
        L.append(
            f"| {e['task']} s{e['seed']} | {'OK' if e['success'] else 'NO'}{'*' if e['success'] and e.get('final_success') is False else ''} | {m(t['total_s'])} | {m(t['to_success_s']) if t['to_success_s'] is not None else '-'} | {e['first_success_step'] if e['first_success_step'] is not None else '-'} | "
            f"{e['calls']} | {t['s_per_message']} | {p['calls']} | {pct(p['share_of_sim'])} | {k['thinking'] / 1000:.1f} | {k['cost_usd']:.2f} |"
        )
    L.append("\n(* = success latched but the final state is not successful)")
    return L


def policy_tables(E, G, episodes_inline):
    """The report of a policy-only run."""
    m = lambda s: f"{(s or 0) / 60:.1f}" if s is not None else "-"
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    f1 = lambda x: f"{x:.0f}" if x is not None else "-"
    head = "| {} | episodes | success | steps to success | min to success | total min | steps | queries | inference s | stopped at horizon |"

    def row(label, es, split=None):
        ok = [e for e in es if e["success"]]
        return (
            f"| {label} |{f' {split} |' if split else ''} {len(es)} | {len(ok)} ({len(ok) / len(es):.0%}) | {f1(mean([e['first_success_step'] for e in ok]))} | "
            f"{m(mean([e['time']['to_success_s'] for e in ok if e['time']['to_success_s'] is not None]))} | {m(mean([e['time']['total_s'] for e in es]))} | "
            f"{f1(mean([e['steps_used'] or 0 for e in es]))} | {f1(mean([e['policy']['queries'] for e in es]))} | {mean([e['policy']['infer_s'] for e in es]):.1f} | "
            f"{sum(1 for e in es if e['policy']['stops'].get('horizon'))} |"
        )

    L = [head.format("split"), "|" + "---|" * 10]
    for s in SPLITS + ["all"]:
        es = E if s == "all" else [e for e in E if split_of(e["task"]) == s]
        if es:
            L.append(row(s, es))
    L += ["", head.format("task | split"), "|" + "---|" * 11]
    by = collections.defaultdict(list)
    for e in E:
        by[e["task"]].append(e)
    for task in sorted(by, key=lambda t: (SPLITS.index(split_of(t)), t)):
        L.append(row(task, by[task], split_of(task)))
    for name, g in G.items():
        p = g["policy"]
        L.append(
            f"\n{name}: stops: {episode_stats._fmt_outcomes(p['stops']) or '-'}; gripper events: {episode_stats._fmt_outcomes(p['events']) or '-'}"
        )
    ep_rows = [
        "| episode | ok | steps to success | min to success | total min | steps | queries | inference s | stop |",
        "|" + "---|" * 9,
    ]
    for e in sorted(E, key=lambda e: (SPLITS.index(split_of(e["task"])), e["task"], e["seed"])):
        ep_rows.append(
            f"| {e['task']} s{e['seed']} | {'OK' if e['success'] else 'NO'} | {e['first_success_step'] if e['first_success_step'] is not None else '-'} | "
            f"{m(e['time']['to_success_s'])} | {m(e['time']['total_s'])} | {e['steps_used']} | {e['policy']['queries']} | {e['policy']['infer_s']} | {episode_stats._fmt_outcomes(e['policy']['stops'])} |"
        )
    return L, ep_rows


def markdown(E, G, run, episodes_inline=True):
    if E and all(e.get("policy_only") for e in E):
        L, ep_rows = policy_tables(E, G, episodes_inline)
        L = [f"# {os.path.basename(run)} · policy only · {sum(1 for e in E if e['success'])}/{len(E)}", ""] + L + [""]
        L += ep_rows if episodes_inline else [f"Per-episode list ({len(E)} episodes): stats_episodes.md"]
        return "\n".join(L) + "\n"
    m = lambda s: f"{(s or 0) / 60:.1f}"
    fo = episode_stats._fmt_outcomes
    L = [f"# {os.path.basename(run)} · {sum(1 for e in E if e['success'])}/{len(E)}", ""] + summary_tables(E, G) + [""]
    L += episode_table(E) if episodes_inline else [f"Per-episode list ({len(E)} episodes): stats_episodes.md"]
    L += [
        "",
        "| TIME BUDGET (min) | episodes | total time | model | of which compaction | tools | of which policy | overhead | to success (ok) | after success (ok) | to first policy | s/msg |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, g in G.items():
        T = g["time"]
        tot = T["total_s"]["total"] or 1e-9
        ms = lambda key, which: f"{m(T[key][which])} ({pct(T[key]['total'] / tot)})"
        L.append(
            f"| {name} total | {g['successes']}/{g['episodes']} | {m(T['total_s']['total'])} | {ms('model_s', 'total')} | {ms('compaction_s', 'total')} | {ms('tool_s', 'total')} | {ms('policy_s', 'total')} | {ms('overhead_s', 'total')} | {m(T['to_success_s']['total'])} ({pct(T['to_success_share'])}) | {m(T['after_success_s']['total'])} ({pct(T['after_success_share'])}) | {m(T['to_first_policy_s']['total'])} | |"
        )
        L.append(
            f"| {name} per episode | | {m(T['total_s']['mean'])} | {ms('model_s', 'mean')} | {ms('compaction_s', 'mean')} | {ms('tool_s', 'mean')} | {ms('policy_s', 'mean')} | {ms('overhead_s', 'mean')} | {m(T['to_success_s']['mean'])} | {m(T['after_success_s']['mean'])} | {m(T['to_first_policy_s']['mean'])} | {T['s_per_message']['mean']} |"
        )
    L += [
        "",
        "(minutes and share of the total time; to success and after success: over the successful episodes, share of those episodes' total time)",
    ]
    L += [
        "",
        "| TOKENS | output k | thinking k | thinking % | cache read M | cache write k | compactions | dropped k | $ | $ per episode |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, g in G.items():
        K = g["tokens"]
        L.append(
            f"| {name} | {K['output']['total'] / 1000:.0f} | {K['thinking']['total'] / 1000:.0f} | {K['thinking_share']:.0%} | {K['cache_read']['total'] / 1e6:.1f} | {K['cache_write']['total'] / 1000:.0f} | {K['compactions']['total']:.0f} | {K['compaction_dropped']['total'] / 1000:.0f} | {K['cost_usd']['total']:.2f} | {K['cost_usd']['mean']:.2f} |"
            if K["thinking_share"] is not None
            else f"| {name} | - | - | - | - | - | - | - | - | - |"
        )
    n_est = sum(1 for e in E if (e.get("tokens") or {}).get("estimated"))
    n_unk = sum(
        1 for e in E if (e.get("tokens") or {}).get("no_result") and not (e.get("tokens") or {}).get("estimated")
    )
    if n_est:
        L += [
            "",
            f"({n_est} of {len(E)} episodes have no result event (ended at the wall cap): their output and thinking tokens and their cost are ESTIMATED from the run's finished episodes; input and cache tokens are exact; see each episode's stats.md)",
        ]
    if n_unk:
        L += [
            "",
            f"({n_unk} of {len(E)} episodes have no result event and too few finished episodes to estimate from: their output tokens and cost are missing from the totals)",
        ]
    L += [
        "",
        "| POLICY | calls | per episode | episodes with policy | steps | % of sim | queries | infer s | instructions | steps given | ended holding → next | after success: steps / s / calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, g in G.items():
        p = g["policy"]
        a = p["after_success"]
        L.append(
            f"| {name} | {p['calls']} | {p['calls_per_episode']} | {p['episodes_with_policy']}/{g['episodes']} | {p['steps']} | {pct(p['share_of_sim'])} | {p['queries']} | {p['infer_s']} | {p['instructions']} | {p['steps_given']} | {p['ended_holding']} → {fo(p['next_after_holding']) or '-'} | {a['steps']} / {a['s']} / {a['calls']} |"
        )
    for name, g in G.items():
        p = g["policy"]
        L.append(f"\n{name}: stops: {fo(p['stops']) or '-'}; gripper events: {fo(p['events']) or '-'}")
    for name, g in G.items():
        L += [
            "",
            f"| PER TOOL ({name}) | calls | % of calls | per episode | exec s | avg s | sim steps | images | model s before call | avg | after success | outcomes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        names = [n for n in episode_stats.TOOL_ORDER if n in g["tools"]] + sorted(
            n for n in g["tools"] if n not in episode_stats.TOOL_ORDER
        )
        n_all = sum(x["calls"] for x in g["tools"].values())
        for n in names:
            t = g["tools"][n]
            L.append(
                f"| {n} | {t['calls']} | {t['calls'] / max(n_all, 1):.0%} | {t['calls_per_episode']} | {t['exec_s']} | {t['avg_exec_s']} | {t['sim_steps']} | {t['images']} | {t['model_s_before']} | {t['avg_model_s_before']} | {t['after_success']} | {fo(t['outcomes'])} |"
            )
    return "\n".join(L) + "\n"


def main(run, recompute=True):
    eps = sorted(
        d
        for d in glob.glob(os.path.join(run, "*_s*"))
        if os.path.isdir(d)
        and ".failed_" not in os.path.basename(d)
        and os.path.exists(os.path.join(d, "verdict.json"))
    )
    E = []
    for d in eps:
        try:
            E.append(
                episode_stats.write(d)
                if (recompute or not os.path.exists(os.path.join(d, "stats.json")))
                else json.load(open(os.path.join(d, "stats.json")))
            )
        except Exception as e:
            print(f"{os.path.basename(d)}: stats failed ({type(e).__name__}: {e}); skipped", file=sys.stderr)
    try:
        for e in episode_stats.estimate_missing(E):
            d = os.path.join(run, e["episode"]) if e.get("episode") else None
            if d and os.path.isdir(d):
                json.dump(e, open(os.path.join(d, "stats.json"), "w"), indent=1)
                open(os.path.join(d, "stats.md"), "w").write(episode_stats.markdown(e))
    except Exception as ex:
        print(f"token estimate failed ({type(ex).__name__}: {ex})", file=sys.stderr)
    G = aggregate(E)
    json.dump(
        {"run": os.path.basename(run), "episodes": E, "groups": G}, open(os.path.join(run, "stats.json"), "w"), indent=1
    )
    try:
        run_set = json.load(open(os.path.join(run, "run.json"))).get("set", "")
    except Exception:
        run_set = ""
    inline = not str(run_set).startswith("target50")
    md = markdown(E, G, run, episodes_inline=inline)
    open(os.path.join(run, "stats.md"), "w").write(md)
    ep_path = os.path.join(run, "stats_episodes.md")
    if inline:
        if os.path.exists(ep_path):
            os.remove(ep_path)
    else:
        rows = policy_tables(E, G, False)[1] if E and all(e.get("policy_only") for e in E) else episode_table(E)
        open(ep_path, "w").write("\n".join([f"# {os.path.basename(run)} · episodes", ""] + rows) + "\n")
    return md


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    print(main(args[0].rstrip("/"), recompute="--no-recompute" not in sys.argv))
