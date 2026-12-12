"""Franka Panda arm kinematics without a simulator."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]
FLANGE = (0.0, 0.107, 0.0)
LIMITS = np.array(
    [
        (-2.8973, 2.8973),
        (-1.7628, 1.7628),
        (-2.8973, 2.8973),
        (-3.0718, -0.0698),
        (-2.8973, 2.8973),
        (-0.0175, 3.7525),
        (-2.8973, 2.8973),
    ]
)


def _T(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array(
        [[ct, -st, 0.0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0.0, 0.0, 0.0, 1.0]]
    )


def fk(q, base: np.ndarray | None = None, tool: np.ndarray | None = None) -> np.ndarray:
    """4x4 pose of the flange (or of `tool`, a fixed 4x4 transform from the flange) in the base frame (or in the world, with `base` = the base's 4x4 pose)."""
    T = np.eye(4) if base is None else np.asarray(base, float)
    for (a, d, al), th in zip(DH, q):
        T = T @ _T(a, d, al, th)
    T = T @ _T(*FLANGE, 0.0)
    return T if tool is None else T @ tool


def jacobian(q, base=None, tool=None, eps=1e-6) -> np.ndarray:
    """Numerical geometric Jacobian (6 x 7) of the tool pose."""
    T0 = fk(q, base, tool)
    J = np.zeros((6, 7))
    R0 = R.from_matrix(T0[:3, :3])
    for i in range(7):
        dq = np.array(q, float)
        dq[i] += eps
        T1 = fk(dq, base, tool)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
        J[3:, i] = (R.from_matrix(T1[:3, :3]) * R0.inv()).as_rotvec() / eps
    return J


def reach(pos, rot: R, seeds, limits, pos_tol, rot_tol, iters, step_rad, damp, base=None, tool=None):
    """Damped-least-squares reach test on this model."""
    lo, hi = np.asarray(limits, float).T
    pw = np.asarray(pos, float)
    best = None
    for seed in seeds:
        q = np.clip(np.array(seed, float), lo, hi)
        for it in range(iters + 1):
            T = fk(q, base, tool)
            ep = pw - T[:3, 3]
            er = (rot * R.from_matrix(T[:3, :3]).inv()).as_rotvec()
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                return True, q, float(np.linalg.norm(ep)), float(np.degrees(np.linalg.norm(er)))
            if it == iters:
                break
            J = jacobian(q, base, tool)
            dq = J.T @ np.linalg.solve(J @ J.T + (damp**2) * np.eye(6), np.concatenate([ep, er]))
            n = np.linalg.norm(dq)
            if n > step_rad:
                dq *= step_rad / n
            q = np.clip(q + dq, lo, hi)
        err = float(np.linalg.norm(ep))
        if best is None or err < best[2]:
            best = (False, q.copy(), err, float(np.degrees(np.linalg.norm(er))))
    return best
