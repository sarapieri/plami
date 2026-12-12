"""Toolset names."""

import os

TABLE = {
    "basic-tools": {
        "interface": "rgbd",
        "family": "rgbd",
        "policy": False,
        "stow": False,
        "box": False,
        "reach": False,
        "proprio": False,
        "depth": False,
        "check": False,
    },
    "plami": {
        "interface": "plami",
        "family": "extended",
        "policy": True,
        "stow": True,
        "box": True,
        "reach": True,
        "proprio": True,
        "depth": True,
        "check": True,
    },
    "plami-nomanual": {
        "interface": "plami",
        "family": "extended",
        "policy": True,
        "stow": False,
        "box": True,
        "reach": False,
        "proprio": True,
        "depth": True,
        "check": True,
        "manual": False,
    },
    "plami-nopolicy": {
        "interface": "plami",
        "family": "extended",
        "policy": False,
        "stow": True,
        "box": True,
        "reach": True,
        "proprio": True,
        "depth": True,
        "check": False,
    },
    "plami-privileged": {
        "interface": "plami",
        "family": "extended",
        "policy": True,
        "stow": True,
        "box": True,
        "reach": True,
        "proprio": True,
        "depth": True,
        "check": True,
        "privileged": True,
    },
}
for _n, _f in TABLE.items():
    assert not (_f["box"] and not _f["depth"]), f"{_n}: box needs depth"
    assert not (_f["depth"] and _f["family"] != "extended"), f"{_n}: depth needs the extended tools"
    assert not (
        (_f["stow"] or _f["reach"]) and _f["family"] != "extended"
    ), f"{_n}: stow and reach need the extended tools"
    assert not (_f["check"] and not _f["policy"]), f"{_n}: check_policy needs the policy"
    _f.setdefault("manual", True)
    _f.setdefault("privileged", False)
    assert _f["manual"] or (
        _f["family"] == "extended" and _f["policy"] and not _f["stow"] and not _f["reach"]
    ), f"{_n}: no manual control needs the policy and no stow/reach"
    assert _f["interface"] == (
        "rgbd" if (_f["family"] == "rgbd" and not _f["policy"] and not _f["proprio"]) else "plami"
    ), f"{_n}: interface"
NAMES = list(TABLE)
DEFAULT = "basic-tools"


def flags(name: str) -> dict:
    """The switches of a toolset name."""
    if name not in TABLE:
        raise ValueError(f"unknown toolset {name!r}: expected one of {', '.join(NAMES)}")
    return TABLE[name]


def interface_dir(name: str) -> str:
    """Absolute path of the interface folder (tools.py, manifest.json) that serves the toolset."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), flags(name)["interface"])


def check_policy(name: str, policy_given: bool, error=ValueError) -> dict:
    """The policy address must be given exactly when the toolset's policy flag is on."""
    fl = flags(name)
    if fl["policy"] != bool(policy_given):
        raise error(f"toolset {name} {'needs' if fl['policy'] else 'takes no'} --policy (a policy server address)")
    return fl
