"""Result tables over runs/."""

import argparse, csv, json, os

ATOMIC = {
    "CloseBlenderLid",
    "CloseFridge",
    "CloseToasterOvenDoor",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenCabinet",
    "OpenDrawer",
    "OpenStandMixerHead",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
}
COMP_SEEN = {
    "DeliverStraw",
    "GetToastedBread",
    "KettleBoiling",
    "LoadDishwasher",
    "PackIdenticalLunches",
    "PreSoakPan",
    "PrepareCoffee",
    "RinseSinkBasin",
    "ScrubCuttingBoard",
    "SearingMeat",
    "SetUpCuttingStation",
    "StackBowlsCabinet",
    "SteamInMicrowave",
    "StirVegetables",
    "StoreLeftoversInBowl",
    "WashLettuce",
}
COMP_UNSEEN = {
    "ArrangeBreadBasket",
    "ArrangeTea",
    "BreadSelection",
    "CategorizeCondiments",
    "CuttingToolSelection",
    "GarnishPancake",
    "GatherTableware",
    "HeatKebabSandwich",
    "MakeIceLemonade",
    "PanTransfer",
    "PortionHotDogs",
    "RecycleBottlesByType",
    "SeparateFreezerRack",
    "WaffleReheat",
    "WashFruitColander",
    "WeighIngredients",
}


def split_of(task):
    return (
        "atomic"
        if task in ATOMIC
        else "comp_seen" if task in COMP_SEEN else "comp_unseen" if task in COMP_UNSEEN else "other"
    )


def episodes(run_dir):
    rows = []
    for name in sorted(os.listdir(run_dir)):
        ep = os.path.join(run_dir, name)
        vp = os.path.join(ep, "verdict.json")
        if not os.path.isdir(ep) or "_s" not in name or ".failed" in name:
            continue
        task, seed = name.rsplit("_s", 1)
        v = json.load(open(vp)) if os.path.exists(vp) else {}
        ap = os.path.join(ep, "agent.jsonl")
        turns = sum(1 for _ in open(ap, errors="replace")) if os.path.exists(ap) else 0
        rows.append(
            {
                "task": task,
                "seed": int(seed) if seed.isdigit() else seed,
                "split": split_of(task),
                "success": v.get("success"),
                "first_success_step": v.get("first_success_step"),
                "steps": v.get("steps_used"),
                "turns": turns,
                "ended_by": v.get("ended_by"),
                "agent_wall_min": round((v.get("wall_s") or v.get("agent_wall_s") or 0) / 60, 1),
                "done": os.path.exists(vp),
            }
        )
    return rows


def runs(root):
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        rp = os.path.join(d, "run.json")
        if not os.path.isdir(d) or not os.path.exists(rp):
            continue
        meta = json.load(open(rp))
        eps = episodes(d)
        done = [e for e in eps if e["done"]]
        by = {}
        for s in ("atomic", "comp_seen", "comp_unseen"):
            es = [e for e in done if e["split"] == s]
            by[s] = (sum(1 for e in es if e["success"]), len(es))
        out.append(
            {
                **{k: meta.get(k) for k in ("run", "model", "toolset", "cfg", "set", "date", "model_id")},
                "bench": meta.get("bench") or "robocasa",
                "episodes": len(eps),
                "done": len(done),
                "success": sum(1 for e in done if e["success"]),
                "by_split": by,
                "jobs": meta.get("jobs", []),
                "notes": meta.get("notes", ""),
            }
        )
    return out


def pct(k, n):
    return f"{100 * k / n:5.1f}% ({k}/{n})" if n else "   –"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs")
    p.add_argument("--run")
    p.add_argument("--compare", nargs="+")
    a = p.parse_args()
    if a.run:
        rows = episodes(os.path.join(a.root, a.run))
        with open(os.path.join(a.root, a.run, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["task"])
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(
                f"{r['task']:28s} s{r['seed']:<3} {str(r['success']):6s} first={str(r['first_success_step']):6s} steps={str(r['steps']):6s} turns={r['turns']:4d} {r['ended_by'] or '-':12s} {r['agent_wall_min']} min"
            )
        done = [r for r in rows if r["done"]]
        print(f"== {a.run}: {pct(sum(1 for r in done if r['success']), len(done))}")
    elif a.compare:
        grids = {name: {(e["task"], e["seed"]): e for e in episodes(os.path.join(a.root, name))} for name in a.compare}
        keys = sorted(set(k for g in grids.values() for k in g))
        print(f"{'task':28s} seed  " + "  ".join(f"{n[:22]:22s}" for n in a.compare))
        for t, s in keys:
            print(
                f"{t:28s} {s:<5} "
                + "  ".join(
                    f"{('✓' if g.get((t, s), {}).get('success') else '✗' if g.get((t, s), {}).get('done') else '·'):22s}"
                    for g in grids.values()
                )
            )
        for n, g in grids.items():
            d = [e for e in g.values() if e["done"]]
            print(f"{n}: {pct(sum(1 for e in d if e['success']), len(d))}")
    else:
        for r in runs(a.root):
            b = r["by_split"]
            print(
                f"{r['run']:45s} {r['done']:3d}/{r['episodes']:<3d} overall {pct(r['success'], r['done'])}  atomic {pct(*b['atomic'])}  comp-seen {pct(*b['comp_seen'])}  comp-unseen {pct(*b['comp_unseen'])}"
            )


if __name__ == "__main__":
    main()
