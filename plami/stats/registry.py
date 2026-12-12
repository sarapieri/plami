"""Run naming and metadata."""

import argparse, datetime, json, os, subprocess

FIELDS = ("model", "toolset", "cfg", "set")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = ("plami", "scripts/slurm")


def run_name(model, toolset, cfg, set_, date=None):
    for v in (model, toolset, set_) + ((cfg,) if cfg else ()):
        if not v or "_" in v or " " in v:
            raise SystemExit(f"bad field value {v!r}: lowercase, no spaces or underscores")
    return "_".join(x for x in (model, toolset, cfg, set_, date or datetime.date.today().strftime("%Y%m%d")) if x)


def parse_name(name):
    parts = name.split("_")
    if len(parts) == 4:
        parts.insert(2, None)
    return dict(zip(FIELDS + ("date",), parts)) if len(parts) == 5 else None


def git_info(repo=REPO):
    try:
        quiet = dict(text=True, stderr=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], **quiet).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], **quiet
            ).strip()
        )
        return commit, dirty
    except Exception:
        return None, None


def cfg_check(root, cfg):
    """A cfg label means one code state."""
    if not cfg or git_info()[0] is None:  # outside a git checkout a label cannot be tied to a code state
        return
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--", *CODE], text=True).strip():
        raise SystemExit(f"cfg {cfg}: commit the code first (git status shows changes under {', '.join(CODE)})")
    for name in sorted(os.listdir(root)):
        meta = parse_name(name)
        rp = os.path.join(root, name, "run.json")
        if not meta or meta["cfg"] != cfg or not os.path.exists(rp):
            continue
        prev = (json.load(open(rp)).get("git") or [{}])[-1].get("commit")
        if prev and subprocess.call(["git", "-C", REPO, "diff", "--quiet", prev, "HEAD", "--", *CODE]):
            raise SystemExit(f"cfg {cfg} already ran at {prev} ({name}) and the code differs now: pick a new cfg label")


def init(
    root,
    model,
    toolset,
    cfg,
    set_,
    date=None,
    model_id=None,
    job=None,
    partition=None,
    loop=None,
    notes=None,
    wall_cap_min=None,
    policy=None,
    split=None,
    bench=None,
):
    cfg_check(root, cfg)
    name = run_name(model, toolset, cfg, set_, date)
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "run.json")
    import fcntl

    lock = open(p + ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    meta = (
        json.load(open(p))
        if os.path.exists(p)
        else {
            "run": name,
            "model": model,
            "toolset": toolset,
            "cfg": cfg or None,
            "set": set_,
            "date": name.rsplit("_", 1)[1],
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "jobs": [],
        }
    )
    commit, dirty = git_info()
    if commit:
        meta.setdefault("git", []).append(
            {"commit": commit, "dirty": dirty, "at": datetime.datetime.now().isoformat(timespec="seconds")}
        )
    if model_id:
        meta["model_id"] = model_id
    if partition:
        meta["partition"] = partition
    if loop:
        meta["loop"] = {**meta.get("loop", {}), **loop}
    if wall_cap_min:
        meta["wall_cap_min"] = wall_cap_min
    if split:
        meta["split"] = split
    if bench:
        meta["bench"] = bench
    if policy:
        from plami.policy.backends import spec

        sp = spec(policy)
        meta["policy"] = {"name": policy, "model": sp["model"], "chunk": sp["chunk"], "max_steps": sp["max_steps"]}
    if notes:
        meta["notes"] = (meta.get("notes", "") + "\n" + notes).strip()
    if job and job not in meta["jobs"]:
        meta["jobs"].append(job)
    with open(p + ".tmp", "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(p + ".tmp", p)
    lock.close()
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "name"])
    p.add_argument("--root", default="runs")
    p.add_argument("--date")
    for f in FIELDS:
        p.add_argument("--" + f, required=f != "cfg", **({"default": ""} if f == "cfg" else {}))
    p.add_argument("--model-id")
    p.add_argument("--job")
    p.add_argument("--partition")
    p.add_argument("--loop")
    p.add_argument("--notes")
    p.add_argument("--wall-cap-min", type=float)
    p.add_argument("--policy", help="policy spec name (plami/policy/backends.py), e.g. xr1; recorded in run.json")
    p.add_argument("--split")
    p.add_argument("--bench")
    a = p.parse_args()
    if a.cmd == "name":
        print(run_name(a.model, a.toolset, a.cfg, a.set, a.date))
        return
    print(
        init(
            a.root,
            a.model,
            a.toolset,
            a.cfg,
            a.set,
            a.date,
            a.model_id,
            a.job,
            a.partition,
            json.loads(a.loop) if a.loop else None,
            a.notes,
            a.wall_cap_min,
            a.policy,
            a.split,
            a.bench,
        )
    )


if __name__ == "__main__":
    main()
