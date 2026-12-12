"""MuJoCo warnings to stderr instead of MUJOCO_LOG.TXT."""

import sys


def install(prefix: str = "mujoco warning") -> None:
    import mujoco

    mujoco.set_mju_user_warning(lambda msg: print(f"{prefix}: {msg}", file=sys.stderr, flush=True))
