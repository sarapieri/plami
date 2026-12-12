"""Benchmarks by name: simulator server, robot, policy, camera views, texts."""

import sys

SPECS = {
    "robocasa": {
        "name": "robocasa",
        "sim": "plami.sim.robocasa.env_server",
        "robot": "pandaomron",
        "policy": "xr1",
        "views": ["agentview", "agentview_right", "wrist"],
        "tasks": "plami/sim/robocasa/tasks",
        "splits": ["target", "pretrain"],
        "text": "robocasa",
        "venv": "venv",
        "package": "robocasa",
    },
    "robovolo": {
        "name": "robovolo",
        "sim": "plami.sim.robolab.env_server",
        "robot": "franka_robotiq",
        "policy": "pi05_droid",
        "views": ["agentview", "wrist"],
        "tasks": "plami/sim/robolab/tasks",
        "splits": [],
        "text": "robovolo",
        "venv": None,
        "package": "robolab",
        "sim_launch": "scripts/slurm/sim_isaac.sh",
    },
}
NAMES = list(SPECS)
DEFAULT = "robocasa"


def spec(name: str) -> dict:
    """The row of a benchmark name."""
    if name not in SPECS:
        raise ValueError(f"unknown benchmark {name!r}: expected one of {', '.join(NAMES)} (plami/sim/benchmarks.py)")
    return dict(SPECS[name])


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python -m plami.sim.benchmarks <bench> <field>")
    s = spec(sys.argv[1])
    if sys.argv[2] == "poses":
        from plami.sim.robots import SPECS as ROBOTS

        v = list((ROBOTS[s["robot"]].get("poses") or {}).keys())
    elif sys.argv[2] == "joints":
        from plami.sim.robots import SPECS as ROBOTS

        v = str(len(ROBOTS[s["robot"]].get("joints") or []) or 7)
    elif sys.argv[2] == "image_size":
        from plami.sim.robots import SPECS as ROBOTS

        v = ROBOTS[s["robot"]].get("image_size") or ""
    elif sys.argv[2] == "box_timeout":
        from plami.sim.robots import SPECS as ROBOTS

        v = str(ROBOTS[s["robot"]].get("box_query_timeout_s") or "")
    elif sys.argv[2] == "stroke":
        from plami.sim.robots import SPECS as ROBOTS

        v = str(ROBOTS[s["robot"]].get("gripper_stroke_m") or 0.08)
    else:
        v = s.get(sys.argv[2])
    print(" ".join(v) if isinstance(v, list) else "" if v is None else v)


if __name__ == "__main__":
    main()
