"""Contact forces on the hand and arm, used to classify how a motion ended."""

import mujoco
import numpy as np

HAND, ARM, ROBOT, OTHER = 0, 1, 2, 3


def geom_kinds(m) -> np.ndarray:
    """int8 per geom: HAND, ARM, ROBOT or OTHER (the scene)."""
    kinds = np.full(m.ngeom, OTHER, np.int8)
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        if b.startswith("gripper0") or "right_hand" in b or b == "robot0_link7":
            kinds[g] = HAND
        elif b.startswith("robot0_link") and b != "robot0_link0":
            kinds[g] = ARM
        elif b.startswith(("robot0", "mobilebase0")):
            kinds[g] = ROBOT
    return kinds


def net_forces(m, d, kinds) -> tuple:
    """(hand, arm): norms of the net contact force from scene contacts on the hand and on the arm bodies."""
    n = int(d.ncon)
    if n == 0:
        return 0.0, 0.0
    try:
        g1 = np.asarray(d.contact.geom1[:n])
        g2 = np.asarray(d.contact.geom2[:n])
    except (TypeError, AttributeError):
        g1 = np.array([d.contact[i].geom1 for i in range(n)])
        g2 = np.array([d.contact[i].geom2 for i in range(n)])
    k1, k2 = kinds[g1], kinds[g2]
    sel = np.where(((k1 <= ARM) & (k2 == OTHER)) | ((k2 <= ARM) & (k1 == OTHER)))[0]
    if len(sel) == 0:
        return 0.0, 0.0
    f = np.zeros(6)
    hand = np.zeros(3)
    arm = np.zeros(3)
    for i in sel:
        i = int(i)
        mujoco.mj_contactForce(m, d, i, f)
        fw = np.asarray(d.contact[i].frame).reshape(3, 3).T @ f[:3]
        robot_is_1 = k1[i] <= ARM
        fr = -fw if robot_is_1 else fw
        if (k1[i] if robot_is_1 else k2[i]) == HAND:
            hand += fr
        else:
            arm += fr
    return float(np.linalg.norm(hand)), float(np.linalg.norm(arm))
