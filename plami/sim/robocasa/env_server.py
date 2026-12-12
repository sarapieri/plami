"""RoboCasa365 simulator server: one process is one episode.

usage: python -m plami.sim.robocasa.env_server --task OpenDrawer --seed 0 --out runs/x --base-port 8100"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import io
import json
import logging
import os
import threading
import time
import urllib.parse
import zipfile

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

log = logging.getLogger("env_server")

from plami.tools.rgbd.sensors import encode_snapshot, obs_wh, normalized_xy
from plami.sim import mujoco_warnings
from plami.sim.robocasa.end_check import check_terms
from plami.sim import policy_grid

mujoco_warnings.install()

CAMS = {
    "agentview": "robot0_agentview_left",
    "agentview_right": "robot0_agentview_right",
    "wrist": "robot0_eye_in_hand",
}
POS_STEP, ROT_STEP = 0.05, 0.5
POS_TOL, ROT_TOL = 0.004, np.deg2rad(2.0)
MAX_WAYPOINT_STEPS, STALL_STEPS = 400, 25
FRAME_BUFFER = 8
BOX_CELLS = (8, 16)
BOX_CELL_MIN_PX = 2
BOX_CELL_VALID = 0.25
BOX_GAP_M = 0.03
BOX_FRONT_MIN = 0.10
BOX_DEPTH_BIN = 0.005
BOX_PCT = (2, 98)
BOX_PLANE_WARN_MM = 10.0
BASE_TOL_M, BASE_TOL_RAD, MAX_BASE_STEPS = 0.02, np.deg2rad(2.0), 400
TORSO_JOINT, TORSO_STEP = "mobilebase0_joint_torso_height", 0.05
HOLD_M, HOLD_RAD = 0.02, 0.06
GRIP_MIN_STEPS, GRIP_MAX_STEPS, GRIP_SETTLE_M, GRIP_SETTLE_STEPS = 4, 40, 0.0001, 3
HOLD_WIDTH_M = 0.005
STOW_NEAR_M = 0.15
STOW_RATE_RAD = 0.05
STOW_MIN_STEPS = 16
STOW_KP = 50
STOW_DONE_RAD = 0.05
STOW_IDLE_STEPS = 32
REACH_SHIFTS_M = (-0.1, -0.2, -0.3, 0.1, 0.2)
REACH_ITERS = 300
REACH_STEP_RAD = 0.2
REACH_DAMP = 0.05
JOINT_LIMIT_MARGIN = 0.05
CONTACT_N = 5.0
CONTACT_WINDOW = 5
IDLE_CHUNKS = 2
GRIP_EVENT_M = 0.0005


class _JointStandIn:
    """Stands in for the arm's OSC part during a stow."""

    def __init__(self, osc, kp: float):
        from robosuite.controllers.parts.generic.joint_pos import JointPositionController

        self.osc = osc
        self.control_dim = osc.control_dim
        self.part_name = osc.part_name
        self.naming_prefix = osc.naming_prefix
        self.jp = JointPositionController(
            osc.sim,
            {"joints": list(osc.joint_index), "qpos": list(osc.qpos_index), "qvel": list(osc.qvel_index)},
            (osc.actuator_min, osc.actuator_max),
            ref_name=osc.ref_name,
            kp=kp,
            part_name=osc.part_name,
            naming_prefix=osc.naming_prefix,
            lite_physics=osc.lite_physics,
        )
        self.jp.reset_goal()

    def set_qpos(self, q):
        self.jp.set_goal(np.zeros(len(self.jp.qpos_index)), set_qpos=np.asarray(q, float))

    def set_goal(self, action):
        pass

    def run_controller(self):
        return self.jp.run_controller()

    def update_origin(self, *a, **k):
        return self.osc.update_origin(*a, **k)

    def reset_goal(self, *a, **k):
        self.jp.reset_goal()

    def __getattr__(self, name):
        return getattr(self.osc, name)


STOP_ON_SUCCESS = False


class RoboCasaEpisode:
    def __init__(
        self,
        task: str,
        seed: int,
        out: str,
        size: int = 448,
        step_budget: int | None = None,
        policy: str | None = None,
        policy_name: str = "xr1",
        split: str = "target",
    ):
        """policy: host:port of a policy server, enabling the policy command. step_budget: simulation steps after which the episode ends (None = no horizon)."""
        from robocasa.utils.env_utils import create_env
        from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
        from robosuite.utils.camera_utils import (
            get_camera_intrinsic_matrix,
            get_camera_extrinsic_matrix,
            get_real_depth_map,
        )

        self._K, self._E, self._real_depth = (
            get_camera_intrinsic_matrix,
            get_camera_extrinsic_matrix,
            get_real_depth_map,
        )
        self.task, self.seed, self.out, self.size = task, seed, out, size
        os.makedirs(out, exist_ok=True)
        self.screenshots_dir = os.path.join(out, "screenshots")
        os.makedirs(self.screenshots_dir, exist_ok=True)
        reg = {**ATOMIC_TASK_DATASETS, **COMPOSITE_TASK_DATASETS}
        self.horizon = int(reg[task]["horizon"])
        self.task_kind = "atomic" if task in ATOMIC_TASK_DATASETS else "composite"
        self.step_budget = step_budget
        self.split_name = split
        self.env = create_env(
            env_name=task,
            split=split,
            camera_names=list(CAMS.values()),
            camera_widths=size,
            camera_heights=size,
            camera_depths=True,
            seed=seed,
        )
        self.env.use_camera_obs = False
        self.env.rng = np.random.default_rng(seed)
        self.obs = self.env.reset()
        self.language = self.env.get_ep_meta().get("lang", "")
        self.robot = self.env.robots[0]
        split = getattr(self.robot.composite_controller, "_action_split_indexes", None)
        self.split = {k: (int(a), int(b)) for k, (a, b) in (split() if callable(split) else split).items()}
        self.low, self.high = self.env.action_spec
        self.has_base = any(k.endswith("base") for k in self.split)
        self.num_step, self.first_success, self.episode_over, self.ended_by = 0, None, False, None
        self.first_success_at = None
        self.gripper_open = True
        self.update_seq, self.lock = 0, threading.Lock()
        self.frames = {}
        self.policy_name, self.last_policy = None, None
        from plami.sim.robots import SPECS

        self.robot_spec = SPECS.get(type(self.robot.robot_model).__name__.lower())
        self.last_stow, self.last_move = None, None
        from plami.sim import contacts

        self._geom_kinds = contacts.geom_kinds(self.env.sim.model._model)
        self._contact_recent = collections.deque(maxlen=CONTACT_WINDOW)
        self._contact_base = (0.0, 0.0)
        if policy:
            self._policy_setup(policy, policy_name)
        self.rgbd = self.capture()
        self.update_seq = 1
        mujoco.mj_saveModel(self.env.sim.model._model, os.path.join(out, "scene.mjb"))
        self.states = []
        self.state_seq = []
        self._record_state()
        self.save_snapshot_images()
        log.info("task %s seed %s horizon %s lang %r split %s", task, seed, self.horizon, self.language, self.split)

    def _record_state(self, contact=None):
        d = self.env.sim.data
        hand, arm = contact if contact is not None else self._arm_contact()
        self.states.append(
            np.concatenate(
                [
                    [self.num_step, d.time],
                    d.qpos.copy(),
                    d.qvel.copy(),
                    [hand, arm],
                    np.array(self.env.sim.data._data.ctrl),
                ]
            )
        )
        self.state_seq.append(getattr(self, "update_seq_executing", self.update_seq))
        if len(self.states) % 500 == 0:
            self.save_states()

    def save_states(self):
        m = self.env.sim.model
        path = os.path.join(self.out, "states.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(
                f,
                states=np.array(self.states, dtype=np.float32),
                seq=np.array(self.state_seq, dtype=np.int32),
                nq=m.nq,
                nv=m.nv,
                nu=m.nu,
                layout="step,time,qpos[nq],qvel[nv],hand_n,arm_n,ctrl[nu]",
            )
        os.replace(path + ".tmp", path)

    def save_snapshot_images(self):
        """The images the agent can see after this command, as files (jpeg/png bytes straight from the snapshot)."""
        for view, v in self.rgbd["views"].items():
            for key, ext in (("rgb", "jpg"), ("depth", "png")):
                with open(
                    os.path.join(self.screenshots_dir, f"seq{self.update_seq:04d}_{view}_{key}.{ext}"), "wb"
                ) as f:
                    f.write(base64.b64decode(v[key]))

    def _obs(self, *keys):
        for k in keys:
            if k in self.obs:
                return np.array(self.obs[k], float)
        raise KeyError(f"none of {keys} in obs: {sorted(self.obs)}")

    def eef_pos(self):
        return self._obs("robot0_eef_pos", "robot0_right_eef_pos")

    def eef_rot(self) -> R:
        return R.from_quat(
            self._obs("robot0_eef_quat_site", "robot0_right_eef_quat_site", "robot0_eef_quat", "robot0_right_eef_quat")
        )

    def base_pose(self):
        p = np.array(self.obs["robot0_base_pos"], float)
        yaw = R.from_quat(np.array(self.obs["robot0_base_quat"], float)).as_euler("xyz")[2]
        return p[:2], float(yaw)

    def joints_at_limit(self):
        """Arm joints close to a range end, named in words."""
        q = self.arm_joints()
        lo, hi = self.env.sim.model._model.jnt_range[self.robot._ref_arm_joint_indexes].T
        names = [j[0] for j in (self.robot_spec or {}).get("joints") or []] or [f"joint {i + 1}" for i in range(len(q))]
        return [
            n for n, qi, l, h in zip(names, q, lo, hi) if qi - l < JOINT_LIMIT_MARGIN or h - qi < JOINT_LIMIT_MARGIN
        ]

    def robot_json(self):
        bp, byaw = self.base_pose()
        return {
            "arms": {
                "robot0": {
                    "side": None,
                    "position": self.eef_pos().round(5).tolist(),
                    "euler": self.eef_rot().as_euler("xyz").round(5).tolist(),
                    "gripper_open": bool(self.gripper_open),
                    "finger_width": round(self.finger_width(), 4),
                    "joints_deg": np.degrees(self.arm_joints()).round(1).tolist(),
                    "joints_at_limit": self.joints_at_limit(),
                    "jaw_axis": (self.robot_spec or {}).get("jaw_axis") or [0, 1, 0],
                }
            },
            "base": {"position": bp.round(4).tolist(), "yaw": round(byaw, 5)},
            "update_seq": self.update_seq,
            "torso_height": round(self.torso_height(), 4),
            "jaw_axis_world": self.jaw_axis_world(),
        }

    def env_json(self):
        return {
            "task": self.task,
            "task_name": self.task,
            "language": self.language,
            "task_kind": self.task_kind,
            "arms": ["robot0"],
            "base": self.has_base,
            "split": self.split_name,
            "cams": list(CAMS),
            "camera_views": list(CAMS),
            "ui_z_offset": 0.0,
            "robot_base": [0, 0, 0],
            "demo_folder": os.path.abspath(self.out),
            "screenshots_dir": os.path.abspath(self.screenshots_dir),
            "sim_steps_budget": self.step_budget,
            "task_horizon": self.horizon,
            "sim_steps_used": self.num_step,
            "episode_over": self.episode_over,
            "frame_ready": True,
            "policy": self.policy_name,
            "last_policy": self.last_policy,
            "last_stow": self.last_stow,
            "last_move": self.last_move,
            "first_success_step": self.first_success,
        }

    def capture(self):
        cams, raw = {}, {}
        for label, cam in CAMS.items():
            rgb, depth = self.env.sim.render(camera_name=cam, width=self.size, height=self.size, depth=True)
            rgb = np.asarray(rgb)[::-1].copy()
            d = self._real_depth(self.env.sim, np.asarray(depth))[::-1].squeeze().copy()
            cams[label] = {
                "rgb": rgb,
                "depth": d,
                "K": self._K(self.env.sim, cam, self.size, self.size),
                "E": self._E(self.env.sim, cam),
            }
            raw[label] = {"depth": d, "K": np.asarray(cams[label]["K"]), "E": np.asarray(cams[label]["E"])}
        snap = encode_snapshot(cams, self.update_seq + 1)
        self.frames[snap["frame_id"]] = raw
        while len(self.frames) > FRAME_BUFFER:
            self.frames.pop(next(iter(self.frames)))
        return snap

    def point_at(self, view: str, u: float, v: float, frame_id: int | None = None, win: int = 5):
        """query_depth at a pixel: the world-frame 3D point at pixel (u, v) of a camera view in a stored snapshot."""
        if not self.frames:
            return {"error": "no frame yet"}
        fid = int(frame_id) if frame_id is not None else max(self.frames)
        if fid not in self.frames:
            return {
                "error": f"frame {fid} is not available (kept: {min(self.frames)}..{max(self.frames)}); observe again and use the new frame_id"
            }
        if view not in self.frames[fid]:
            return {"error": f"unknown view {view!r}; available: {list(self.frames[fid])}"}
        r = self.frames[fid][view]
        d, K, E = r["depth"], r["K"], r["E"]
        h, w = d.shape
        ow, oh = obs_wh(w, h)
        un, vn = (float(u) + 0.5) * w / ow - 0.5, (float(v) + 0.5) * h / oh - 0.5
        ui, vi = int(round(un)), int(round(vn))
        if not (0 <= ui < w and 0 <= vi < h):
            return {"view": view, "u": u, "v": v, "frame_id": fid, "valid": False, "reason": "pixel outside the image"}
        k = max(0, int(win) // 2)
        patch = d[max(0, vi - k) : vi + k + 1, max(0, ui - k) : ui + k + 1]
        ok = np.isfinite(patch) & (patch >= 0.05) & (patch <= 3.0)
        if not ok.any():
            return {
                "view": view,
                "u": u,
                "v": v,
                "frame_id": fid,
                "valid": False,
                "reason": "no valid depth in the window (black in the depth image)",
            }
        z = float(np.median(patch[ok]))
        xn, yn = normalized_xy(un, vn, K)
        pc = np.array([float(xn) * z, float(yn) * z, z, 1.0])
        pw = E @ pc
        return {
            "view": view,
            "u": u,
            "v": v,
            "frame_id": fid,
            "valid": True,
            "depth_m": round(z, 4),
            "point_world": [round(float(c), 4) for c in pw[:3]],
            "window": int(win),
            "valid_fraction": round(float(ok.mean()), 2),
        }

    def jaw_offset(self, point, fid: int | None = None):
        """The offset of a world point from the fingertip midpoint in the gripper's own axes."""
        try:
            rot = self.eef_rot()
            d = np.asarray(point, float) - np.asarray(self.eef_pos(), float)
            a = rot.apply([0.0, 0.0, 1.0])
            o = rot.apply(np.asarray((self.robot_spec or {}).get("jaw_axis") or [0, 1, 0], float))
            n = np.cross(a, o)
            out = {
                "ahead_m": round(float(d @ a), 3),
                "opening_m": round(float(d @ o), 3),
                "across_m": round(float(d @ n), 3),
                "image": None,
            }
            fr = self.frames.get(int(fid) if fid is not None else max(self.frames), {}) if self.frames else {}
            w = fr.get("wrist")
            if w is not None:
                K, E = w["K"], np.asarray(self._E(self.env.sim, CAMS["wrist"]))
                Einv = np.linalg.inv(E)
                p0 = np.asarray(self.eef_pos(), float)

                def uv(pw):
                    pc = Einv @ np.array([pw[0], pw[1], pw[2], 1.0])
                    if pc[2] <= 1e-6:
                        return None
                    return (K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2])

                c0, co, cn = uv(p0), uv(p0 + 0.05 * o), uv(p0 + 0.05 * n)
                if c0 and co and cn:
                    o_right = co[0] >= c0[0]
                    n_up = cn[1] <= c0[1]
                    do, dn = (co[0] - c0[0], co[1] - c0[1]), (cn[0] - c0[0], cn[1] - c0[1])
                    if abs(do[0]) + abs(dn[1]) >= abs(do[1]) + abs(dn[0]):
                        right = out["opening_m"] * (1 if o_right else -1)
                        up = out["across_m"] * (1 if n_up else -1)
                    else:
                        right = out["across_m"] * (1 if dn[0] >= 0 else -1)
                        up = out["opening_m"] * (1 if do[1] <= 0 else -1)
                    out["image"] = {"right_m": round(float(right), 3), "up_m": round(float(up), 3)}
            return out
        except Exception as e:
            return {"error": str(e)}

    def region_at(self, view: str, box, cells: int = 8, frame_id: int | None = None):
        """query_depth over a box: depth grids and a front-surface summary for the pixels inside the box."""
        if not self.frames:
            return {"error": "no frame yet"}
        fid = int(frame_id) if frame_id is not None else max(self.frames)
        if fid not in self.frames:
            return {
                "error": f"frame {fid} is not available (kept: {min(self.frames)}..{max(self.frames)}); observe again and use the new frame_id"
            }
        if view not in self.frames[fid]:
            return {"error": f"unknown view {view!r}; available: {list(self.frames[fid])}"}
        try:
            u0, v0, u1, v1 = [float(x) for x in box]
        except Exception:
            return {"error": "box must be [u0, v0, u1, v1] in the 224x224 image"}
        _h, _w = self.frames[fid][view]["depth"].shape
        ow, oh = obs_wh(_w, _h)
        u0, u1 = sorted((min(max(u0, 0.0), ow - 1), min(max(u1, 0.0), ow - 1)))
        v0, v1 = sorted((min(max(v0, 0.0), oh - 1), min(max(v1, 0.0), oh - 1)))
        cells = int(cells)
        if cells not in BOX_CELLS:
            return {"error": f"cells must be one of {list(BOX_CELLS)}"}
        side = min(u1 - u0 + 1, v1 - v0 + 1)
        if side < BOX_CELL_MIN_PX * min(BOX_CELLS):
            return {"error": f"box too small: at least {BOX_CELL_MIN_PX * min(BOX_CELLS)} px on each side"}
        cells_used = max(c for c in BOX_CELLS if side / c >= BOX_CELL_MIN_PX and c <= cells)
        r = self.frames[fid][view]
        d, K, E = r["depth"], r["K"], r["E"]
        h, w = d.shape
        sx, sy = w / ow, h / oh
        un0, un1 = int(np.floor(u0 * sx)), int(np.floor((u1 + 1) * sx)) - 1
        vn0, vn1 = int(np.floor(v0 * sy)), int(np.floor((v1 + 1) * sy)) - 1
        un0, un1, vn0, vn1 = max(0, un0), min(w - 1, un1), max(0, vn0), min(h - 1, vn1)
        ue = np.linspace(un0, un1 + 1, cells_used + 1)
        ve = np.linspace(vn0, vn1 + 1, cells_used + 1)
        u_centres = [round(float(u0 + (i + 0.5) * (u1 - u0 + 1) / cells_used - 0.5), 1) for i in range(cells_used)]
        v_centres = [round(float(v0 + (i + 0.5) * (v1 - v0 + 1) / cells_used - 0.5), 1) for i in range(cells_used)]
        D = d[vn0 : vn1 + 1, un0 : un1 + 1]
        ok = np.isfinite(D) & (D >= 0.05) & (D <= 3.0)
        out = {
            "view": view,
            "box": [u0, v0, u1, v1],
            "frame_id": fid,
            "cells": cells_used,
            "cell_px": [round((u1 - u0 + 1) / cells_used, 1), round((v1 - v0 + 1) / cells_used, 1)],
            "valid_fraction": round(float(ok.mean()), 3),
            "u_centres": u_centres,
            "v_centres": v_centres,
        }
        if not ok.any():
            out.update(valid=False, reason="no valid depth in the box (black in the depth image)")
            return out
        vv, uu = np.nonzero(ok)
        z = D[vv, uu].astype(float)
        un, vn = uu + un0, vv + vn0
        xn, yn = normalized_xy(un, vn, K)
        pc = np.stack([xn * z, yn * z, z, np.ones_like(z)])
        pw = (E @ pc)[:3].T
        bins = np.unique(np.round(z / BOX_DEPTH_BIN).astype(int))
        gaps = np.diff(bins) * BOX_DEPTH_BIN
        cands = []
        for i, g in enumerate(gaps):
            if g < BOX_GAP_M:
                continue
            split = float((bins[i] + 0.5) * BOX_DEPTH_BIN)
            share = float((z <= split).mean())
            if share >= BOX_FRONT_MIN:
                cands.append((float(g), split, share))
        front = np.ones_like(z, bool)
        split_m = gap_m = None
        warning = None
        if cands:
            gap_m, split_m, _ = cands[0]
            front = z <= split_m
            if len(cands) > 1:
                warning = {
                    "layers_m": [round(cands[0][1], 3), round(cands[1][1], 3)],
                    "gaps_m": [round(cands[0][0], 3), round(cands[1][0], 3)],
                    "front_taken_m": round(split_m, 3),
                }
        zf, pf = z[front], pw[front]
        lo, hi = BOX_PCT
        centre = pf.mean(axis=0)
        plane = None
        if len(pf) >= 3:
            q = pf - centre
            _, _, vt = np.linalg.svd(q, full_matrices=False)
            n = vt[-1]
            cam = E[:3, 3]
            if float(np.dot(n, cam - centre)) < 0:
                n = -n
            resid_mm = float(np.sqrt(np.mean((q @ n) ** 2)) * 1000.0)
            tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n[2]))))))
            plane = {
                "normal": [round(float(c), 3) for c in n],
                "tilt_deg": round(tilt, 1),
                "residual_mm": round(resid_mm, 1),
                "one_surface": resid_mm <= BOX_PLANE_WARN_MM,
            }
        out.update(
            valid=True,
            front={
                "share": round(float(front.mean()), 3),
                "depth_m": round(float(np.median(zf)), 3),
                "depth_range_m": [round(float(np.percentile(zf, lo)), 3), round(float(np.percentile(zf, hi)), 3)],
                "split_m": None if split_m is None else round(split_m, 3),
                "gap_m": None if gap_m is None else round(gap_m, 3),
                "centre": [round(float(c), 4) for c in centre],
                "extent": [
                    [round(float(np.percentile(pf[:, k], lo)), 3), round(float(np.percentile(pf[:, k], hi)), 3)]
                    for k in range(3)
                ],
            },
            plane=plane,
            behind=(
                None
                if split_m is None
                else {"share": round(float((~front).mean()), 3), "depth_m": round(float(np.median(z[~front])), 3)}
            ),
            warning=warning,
            jaw=self.jaw_offset(centre, fid),
        )
        Z = np.full(D.shape, np.nan)
        Z[ok] = z
        Hh = np.full(D.shape, np.nan)
        Hh[ok] = pw[:, 2]

        def cell_grid(A):
            g = []
            for i in range(cells_used):
                row = []
                for j in range(cells_used):
                    a = A[int(ve[i]) - vn0 : int(ve[i + 1]) - vn0, int(ue[j]) - un0 : int(ue[j + 1]) - un0]
                    good = np.isfinite(a)
                    row.append(
                        round(float(np.median(a[good])), 3) if a.size and good.mean() >= BOX_CELL_VALID else None
                    )
                g.append(row)
            return g

        out["depth_grid"] = cell_grid(Z)
        if cells_used <= 8:
            out["height_grid"] = cell_grid(Hh)
        return out

    def _action(self, part_values: dict) -> np.ndarray:
        a = np.zeros_like(self.low)
        for part, v in part_values.items():
            s, e = self.split[part]
            a[s:e] = np.clip(v, -1, 1)[: e - s]
        return a

    def step(self, action):
        self.obs, _, _, _ = self.env.step(action)
        self.num_step += 1
        contact = self._arm_contact()
        self._record_state(contact)
        self._contact_recent.append(contact)
        if self.first_success is None and self.env._check_success():
            self.first_success = self.num_step
            self.first_success_at = time.time()
            log.info("success predicate first true at step %d", self.num_step)
        if STOP_ON_SUCCESS and self.first_success is not None and not self.episode_over:
            self.end("success")
        if self.step_budget is not None and self.num_step >= self.step_budget and not self.episode_over:
            self.end("sim")

    def arm_part(self):
        for k in ("right", "arm", "robot0_right", "robot0"):
            if k in self.split:
                return k
        raise KeyError(f"no arm part in {self.split}")

    def base_part(self):
        for k in self.split:
            if k.endswith("base"):
                return k
        raise KeyError(f"no base part in {self.split}")

    def gripper_part(self):
        for k in self.split:
            if "gripper" in k:
                return k
        raise KeyError(f"no gripper part in {self.split}")

    def jaw_axis_world(self):
        """World direction of the first finger slide joint."""
        g = self.robot.gripper
        g = g["right"] if isinstance(g, dict) else g
        jid = mujoco.mj_name2id(self.env.sim.model._model, mujoco.mjtObj.mjOBJ_JOINT, g.joints[0])
        return np.array(self.env.sim.data._data.xaxis[jid], float).round(5).tolist()

    def finger_width(self):
        """Distance between the fingers in metres."""
        q = self._obs("robot0_gripper_qpos", "robot0_right_gripper_qpos")
        return float(q[0] - q[1])

    def torso_height(self):
        return float(self.env.sim.data.get_joint_qpos(TORSO_JOINT))

    def _hold_ref(self):
        p, yaw = self.base_pose()
        return p.copy(), yaw, self.torso_height()

    def _hold(self, ref, base=True):
        """Per-step actions that bring the base (if `base`) and the torso lift back to `ref` (_hold_ref at the start of the command)."""
        p0, yaw0, z0 = ref
        out = {}
        if base:
            p, yaw = self.base_pose()
            dw = p0 - p
            dyaw = (yaw0 - yaw + np.pi) % (2 * np.pi) - np.pi
            dr = np.array([np.cos(yaw) * dw[0] + np.sin(yaw) * dw[1], -np.sin(yaw) * dw[0] + np.cos(yaw) * dw[1]])
            out[self.base_part()] = [dr[0] / HOLD_M, dr[1] / HOLD_M, dyaw / HOLD_RAD]
        if "torso" in self.split:
            out["torso"] = [(z0 - self.torso_height()) / TORSO_STEP]
        return out

    def world_to_base(self, v):
        """OSC_POSE on PandaOmron takes deltas in the robot base frame (input_ref_frame 'base' in default_pandaomron.json)."""
        _, yaw = self.base_pose()
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])

    def move_to(self, pos, euler, gripper_open: bool):
        """Move the fingertip midpoint to a world-frame pose; returns how the arm loop ended ('reached', 'stalled' or 'cap')."""
        target_rot = R.from_euler("xyz", euler)
        best, best_rot, stalled, reason = np.inf, np.inf, 0, "cap"
        ref = self._hold_ref()
        for _ in range(MAX_WAYPOINT_STEPS):
            if self.episode_over:
                break
            dp = pos - self.eef_pos()
            drot = (target_rot * self.eef_rot().inv()).as_rotvec()
            err, err_rot = np.linalg.norm(dp), np.linalg.norm(drot)
            if err < POS_TOL and err_rot < ROT_TOL:
                reason = "reached"
                break
            progress = False
            if err < best - 1e-4:
                best, progress = err, True
            if err_rot < best_rot - 1e-3:
                best_rot, progress = err_rot, True
            stalled = 0 if progress else stalled + 1
            if stalled >= STALL_STEPS:
                reason = "stalled"
                break
            self.step(
                self._action(
                    {
                        self.arm_part(): np.concatenate(
                            [self.world_to_base(dp) / POS_STEP, self.world_to_base(drot) / ROT_STEP]
                        ),
                        self.gripper_part(): [1.0 if not self.gripper_open else -1.0],
                        **self._hold(ref),
                    }
                )
            )
        if gripper_open != self.gripper_open and not self.episode_over:
            self.gripper_open = gripper_open
            self._settle_gripper(ref)
        return reason

    def _arm_contact(self):
        """(hand_N, arm_N): net external contact force on the hand and on the arm."""
        from plami.sim import contacts

        return contacts.net_forces(self.env.sim.model._model, self.env.sim.data._data, self._geom_kinds)

    def _command_start(self):
        """Called before every command."""
        self._contact_recent.clear()
        self._contact_base = self._arm_contact()

    def _arm_result(self, reason: str):
        """Classify how an arm motion ended: 'reached', 'contact' or short of the goal."""
        b_hand, b_arm = self._contact_base
        hand = max((h - b_hand for h, _ in self._contact_recent), default=0.0)
        arm = max((a - b_arm for _, a in self._contact_recent), default=0.0)
        if self.gripper_open or self.finger_width() <= HOLD_WIDTH_M:
            hand = max(hand, max((h for h, _ in self._contact_recent), default=0.0))
            arm = max(arm, max((a for _, a in self._contact_recent), default=0.0))
        lim = self.joints_at_limit()
        if reason == "reached":
            res = "reached"
        elif max(hand, arm) >= CONTACT_N:
            res = "contact"
        elif lim:
            res = "limit"
        else:
            res = "no_progress"
        return {
            "result": res,
            "where": (("hand" if hand >= arm else "arm") if res == "contact" else None),
            "limits": lim,
            "loop": reason,
            "contact_n": [round(hand, 2), round(arm, 2)],
            "baseline_n": [round(b_hand, 2), round(b_arm, 2)],
        }

    def _finger_objects(self):
        """The task's movable objects the gripper touches."""
        g = self.robot.gripper
        g = g["right"] if isinstance(g, dict) else g
        return sorted(n for n, o in (getattr(self.env, "objects", None) or {}).items() if self.env.check_contact(g, o))

    def _effector_changed(self, before: bool) -> bool:
        """The command's gripper state differs from the one before it."""
        return self.gripper_open != before

    def _gripper_result(self):
        """The Franka grasp criterion."""
        w = self.finger_width()
        return {
            "result": "open" if self.gripper_open else ("holding" if w > HOLD_WIDTH_M else "empty"),
            "width": round(w, 4),
        }

    def _held(self):
        return (not self.gripper_open) and self.finger_width() > HOLD_WIDTH_M

    def _slip(self, held):
        """The policy's slip rule for the manual tools."""
        return (
            {"result": "slipped", "width": round(self.finger_width(), 4)}
            if held and not self.gripper_open and self.finger_width() <= HOLD_WIDTH_M
            else None
        )

    def _settle_gripper(self, ref):
        """Step the current gripper command (base and torso held at `ref`) until the fingers are quiet."""
        prev, quiet, s0 = self.finger_width(), 0, self.num_step
        for i in range(GRIP_MAX_STEPS):
            if self.episode_over:
                break
            self.step(self._action({self.gripper_part(): [-1.0 if self.gripper_open else 1.0], **self._hold(ref)}))
            w = self.finger_width()
            quiet = quiet + 1 if abs(w - prev) < GRIP_SETTLE_M else 0
            if i + 1 >= GRIP_MIN_STEPS and quiet >= GRIP_SETTLE_STEPS:
                break
            prev = w
        return self.num_step - s0

    def base_move(self, d_x, d_y, d_yaw_deg):
        p0, yaw0 = self.base_pose()
        c, s = np.cos(yaw0), np.sin(yaw0)
        target = p0 + np.array([c * d_x - s * d_y, s * d_x + c * d_y])
        target_yaw = yaw0 + np.deg2rad(d_yaw_deg)
        return self.base_to(target, target_yaw)

    def base_to(self, target, target_yaw):
        """Drive the base to a world-frame goal (position x, y and yaw in radians)."""
        best, stalled, reason = np.inf, 0, "cap"
        ref = self._hold_ref()
        p_start, _ = self.base_pose()
        for _ in range(MAX_BASE_STEPS):
            if self.episode_over:
                break
            p, yaw = self.base_pose()
            dw = target - p
            dyaw = (target_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            dr = np.array([np.cos(yaw) * dw[0] + np.sin(yaw) * dw[1], -np.sin(yaw) * dw[0] + np.cos(yaw) * dw[1]])
            err = np.linalg.norm(dr) + 0.3 * abs(dyaw)
            if np.linalg.norm(dr) < BASE_TOL_M and abs(dyaw) < BASE_TOL_RAD:
                reason = "reached"
                break
            if err < best - 1e-3:
                best, stalled = err, 0
            else:
                stalled += 1
            if stalled >= STALL_STEPS:
                reason = "stalled"
                break
            act = self._action(
                {self.base_part(): [dr[0] / 0.1, dr[1] / 0.1, dyaw / 0.3], **self._hold(ref, base=False)}
            )
            self.step(act)
        p_end, yaw_end = self.base_pose()
        short = float(np.linalg.norm(target - p_end))
        dyaw = float((target_yaw - yaw_end + np.pi) % (2 * np.pi) - np.pi)
        reached = reason == "reached" or (short < 0.05 and abs(dyaw) < np.deg2rad(5))
        return {
            "result": "reached" if reached else "blocked",
            "moved_m": round(float(np.linalg.norm(p_end - p_start)), 3),
            "short_m": round(short, 3),
            "yaw_off_deg": round(float(np.degrees(dyaw)), 1),
            "loop": reason,
        }

    def arm_joints(self):
        return np.array(self.env.sim.data.qpos[self.robot._ref_arm_joint_pos_indexes], float)

    def _pose_world(self, joints):
        """World position and xyz Euler of the grip site with the arm at `joints` and everything else (base, torso) as now."""
        m = self.env.sim.model._model
        d = mujoco.MjData(m)
        d.qpos[:] = self.env.sim.data.qpos
        d.qpos[self.robot._ref_arm_joint_pos_indexes] = np.asarray(joints, float)
        mujoco.mj_kinematics(m, d)
        sid = next(iter(self.robot.eef_site_id.values()))
        return np.array(d.site_xpos[sid]), R.from_matrix(np.array(d.site_xmat[sid]).reshape(3, 3)).as_euler("xyz")

    def reach_at(self, pos, euler=None, base=None) -> dict:
        """check_reach: whether the arm can hold a fingertip pose from a base pose, by inverse kinematics without physics."""
        m = self.env.sim.model._model
        d = mujoco.MjData(m)
        d.qpos[:] = self.env.sim.data.qpos
        jids = list(self.robot._ref_arm_joint_indexes)
        qadr = list(self.robot._ref_arm_joint_pos_indexes)
        dadr = [int(m.jnt_dofadr[j]) for j in jids]
        lo, hi = m.jnt_range[jids].T
        lo = lo + JOINT_LIMIT_MARGIN
        hi = hi - JOINT_LIMIT_MARGIN
        sid = next(iter(self.robot.eef_site_id.values()))
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p_cur, yaw_cur = self.base_pose()
        site_now = R.from_matrix(np.array(d.site_xmat[sid]).reshape(3, 3))
        rot = R.from_euler("xyz", euler) * (self.eef_rot().inv() * site_now) if euler is not None else site_now
        names = [j[0] for j in (self.robot_spec or {}).get("joints", [])] or [f"joint {i + 1}" for i in range(7)]
        home = np.array(
            ((self.robot_spec or {}).get("poses") or {}).get("home", {}).get("joints", self.arm_joints()), float
        )

        def to_current_base(pw, rw, b):
            bx, by, byaw = b
            c, sn = np.cos(byaw), np.sin(byaw)
            rel = np.array([c * (pw[0] - bx) + sn * (pw[1] - by), -sn * (pw[0] - bx) + c * (pw[1] - by), pw[2]])
            dyaw = yaw_cur - byaw
            c2, s2 = np.cos(yaw_cur), np.sin(yaw_cur)
            return (
                np.array([p_cur[0] + c2 * rel[0] - s2 * rel[1], p_cur[1] + s2 * rel[0] + c2 * rel[1], rel[2]]),
                R.from_euler("z", dyaw) * rw,
            )

        def solve(pw, rw):
            jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            best = None
            for seed in (self.arm_joints(), home):
                q = np.clip(np.array(seed, float), lo, hi)
                for it in range(REACH_ITERS + 1):
                    d.qpos[qadr] = q
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    ep = pw - d.site_xpos[sid]
                    er = (rw * R.from_matrix(np.array(d.site_xmat[sid]).reshape(3, 3)).inv()).as_rotvec()
                    e = np.concatenate([ep, er])
                    if np.linalg.norm(ep) < POS_TOL and np.linalg.norm(er) < ROT_TOL:
                        return {
                            "reachable": True,
                            "joints_deg": np.degrees(q).round(1).tolist(),
                            "pos_err_m": round(float(np.linalg.norm(ep)), 4),
                            "rot_err_deg": round(float(np.degrees(np.linalg.norm(er))), 2),
                        }
                    if it == REACH_ITERS:
                        break
                    mujoco.mj_jacSite(m, d, jacp, jacr, sid)
                    J = np.vstack([jacp[:, dadr], jacr[:, dadr]])
                    dq = J.T @ np.linalg.solve(J @ J.T + (REACH_DAMP**2) * np.eye(6), e)
                    n = np.linalg.norm(dq)
                    if n > REACH_STEP_RAD:
                        dq *= REACH_STEP_RAD / n
                    q = np.clip(q + dq, lo, hi)
                err = float(np.linalg.norm(ep))
                err_r = float(np.degrees(np.linalg.norm(er)))
                if best is None or err < best[0]:
                    best = (err, q.copy(), err_r)
            q = best[1]
            at = [names[i] for i in range(len(q)) if q[i] <= lo[i] + 1e-6 or q[i] >= hi[i] - 1e-6]
            why = (
                "too close"
                if (len(q) > 3 and q[3] <= lo[3] + 1e-6)
                else "too far" if (len(q) > 3 and q[3] >= hi[3] - 1e-6) else "limits"
            )
            return {
                "reachable": False,
                "why": why,
                "limits": at,
                "pos_err_m": round(best[0], 4),
                "rot_err_deg": round(best[2], 2),
                "joints_deg": np.degrees(q).round(1).tolist(),
            }

        b0 = (
            (float(base[0]), float(base[1]), float(base[2]))
            if base is not None
            else (float(p_cur[0]), float(p_cur[1]), float(yaw_cur))
        )
        pw, rw = to_current_base(np.asarray(pos, float), rot, b0)
        out = {
            "base": [round(b0[0], 3), round(b0[1], 3), round(float(np.degrees(b0[2])), 1)],
            "given_base": base is not None,
            "target_now": [round(float(x), 4) for x in pw],
            "target_rpy_deg": rw.as_euler("xyz", degrees=True).round(1).tolist(),
            **solve(pw, rw),
        }
        if not out["reachable"]:
            fwd = np.array([np.cos(b0[2]), np.sin(b0[2])])
            tried = (
                [s for s in REACH_SHIFTS_M if (s < 0) == (out["why"] == "too close")]
                if out["why"] in ("too close", "too far")
                else REACH_SHIFTS_M
            )
            for sh in tried:
                b1 = (b0[0] + sh * fwd[0], b0[1] + sh * fwd[1], b0[2])
                pw1, rw1 = to_current_base(np.asarray(pos, float), rot, b1)
                if solve(pw1, rw1)["reachable"]:
                    out["shift"] = {
                        "m": sh,
                        "base": [round(b1[0], 3), round(b1[1], 3), round(float(np.degrees(b1[2])), 1)],
                    }
                    break
            else:
                out["shift"] = None
        return out

    def arm_pose(self, name: str, look: str | None = None):
        """Drive the arm to the named configuration in joint space."""
        poses = (self.robot_spec or {}).get("poses") or {}
        if name not in poses:
            self.last_stow = {
                "pose": name,
                "stowed": False,
                "reason": f"unknown configuration {name!r}; known: {sorted(poses)}",
            }
            return self.last_stow
        s0 = self.num_step
        if not self.gripper_open:
            self._settle_gripper(self._hold_ref())
        w = self.finger_width()
        if not self.gripper_open and w > HOLD_WIDTH_M:
            self.last_stow = {"pose": name, "stowed": False, "reason": "holding", "finger_width": round(w, 4)}
            return self.last_stow
        target = list(poses[name]["joints"])
        looks = poses[name].get("look") or {}
        if looks:
            look = look or poses[name].get("look_default", "mid")
            if look not in looks or look == "joint":
                self.last_stow = {
                    "pose": name,
                    "stowed": False,
                    "reason": f"unknown look {look!r}; known: {sorted(k for k in looks if k != 'joint')}",
                }
                return self.last_stow
            target[looks["joint"]] = looks[look]
        else:
            look = None
        s1 = self.num_step
        if self.gripper_open:
            grip = {"result": "open"}
        elif touching := self._finger_objects():
            grip = {"result": "kept closed", "touching": touching}
        else:
            self.gripper_open = True
            self._settle_gripper(self._hold_ref())
            grip = {"result": "opened", "steps": self.num_step - s1}
        tp, _ = self._pose_world(target)
        legs = []
        if name != "home" and "home" in poses:
            hp, _ = self._pose_world(poses["home"]["joints"])
            cur = self.eef_pos()
            if np.linalg.norm(cur - hp) > STOW_NEAR_M and np.linalg.norm(cur - tp) > STOW_NEAR_M:
                legs.append(list(poses["home"]["joints"]))
        legs.append(target)
        reason = "cap"
        pc = self.robot.composite_controller.part_controllers
        arm = self.arm_part()
        osc = pc[arm]
        standin = _JointStandIn(osc, STOW_KP)
        pc[arm] = standin
        try:
            for q in legs:
                if self.episode_over:
                    break
                reason = self._joint_leg(np.asarray(q, float), standin)
        finally:
            pc[arm] = osc
            osc.reset_goal(getattr(osc, "_goal_update_mode", "achieved"))
        off = float(np.abs(self.arm_joints() - np.array(target)).max())
        self.last_stow = {
            "pose": name,
            "look": look,
            "stowed": True,
            "via_home": len(legs) > 1,
            "joint_offset_rad": round(off, 3),
            "steps": self.num_step - s0,
            "arm": self._arm_result(reason),
            "gripper": grip,
        }
        log.info(
            "stow %s%s: %d steps, joint offset %.3f rad%s",
            name,
            f" ({look})" if look else "",
            self.num_step - s0,
            off,
            ", via home" if len(legs) > 1 else "",
        )
        return self.last_stow

    def _joint_leg(self, target, standin) -> str:
        """One joint-space leg of a stow."""
        q0 = self.arm_joints()
        dq = target - q0
        n = max(STOW_MIN_STEPS, int(np.ceil(float(np.abs(dq).max()) / STOW_RATE_RAD)))
        ref = self._hold_ref()
        best, stalled, reason = np.inf, 0, "cap"
        s, e = self.split[self.arm_part()]
        for k in range(MAX_WAYPOINT_STEPS):
            if self.episode_over:
                break
            err = float(np.abs(self.arm_joints() - target).max())
            if k >= n and err < STOW_DONE_RAD:
                reason = "reached"
                break
            if err < best - 1e-3:
                best, stalled = err, 0
            else:
                stalled += 1
            if stalled >= STOW_IDLE_STEPS:
                reason = "stalled"
                break
            standin.set_qpos(q0 + dq * min(1.0, (k + 1) / n))
            self.step(
                self._action(
                    {
                        self.arm_part(): np.zeros(e - s),
                        self.gripper_part(): [1.0 if not self.gripper_open else -1.0],
                        **self._hold(ref),
                    }
                )
            )
        return reason

    def _policy_setup(self, policy: str, name: str):
        from plami.policy import backends

        host, port = policy.rsplit(":", 1)
        self.policy_spec = backends.spec(name)
        self.policy_addr, self.policy_client = (host, int(port)), None
        self.policy_name, self.policy_calls, self.policy_cur = name, 0, [None, 0]
        self.policy_hist = None
        self.policy_dir = os.path.join(self.out, "policy_frames")
        os.makedirs(self.policy_dir, exist_ok=True)
        log.info(
            "policy %s at %s (chunk %d, max %d)", name, policy, self.policy_spec["chunk"], self.policy_spec["max_steps"]
        )

    def _policy_frames(self):
        """The policy's cameras at its resolution, flipped like the gym wrapper's images (H, W, 3 uint8 RGB)."""
        res = self.policy_spec["resolution"]
        return {
            key: np.ascontiguousarray(np.asarray(self.env.sim.render(camera_name=cam, width=res, height=res))[::-1])
            for key, cam in self.policy_spec["cameras"].items()
        }

    def _policy_mark(self):
        bp, byaw = self.base_pose()
        return {
            "pos": self.eef_pos().copy(),
            "rot": self.eef_rot(),
            "base": bp.copy(),
            "yaw": byaw,
            "open": self.gripper_open,
            "width": self.finger_width(),
        }

    @staticmethod
    def _moved(m0, m1, pos_tol=0.01, ang_tol=np.deg2rad(2.0), width_tol=GRIP_EVENT_M):
        """Stall test over one chunk."""
        dyaw = (m1["yaw"] - m0["yaw"] + np.pi) % (2 * np.pi) - np.pi
        return bool(
            np.linalg.norm(m1["pos"] - m0["pos"]) >= pos_tol
            or (m1["rot"] * m0["rot"].inv()).magnitude() >= ang_tol
            or np.linalg.norm(m1["base"] - m0["base"]) >= pos_tol
            or abs(dyaw) >= ang_tol
            or m0["open"] != m1["open"]
            or abs(m1["width"] - m0["width"]) >= width_tol
        )

    def _policy(self):
        """The policy client, connected at first use."""
        if self.policy_client is None:
            from plami.policy.client import PolicyClient

            try:
                self.policy_client = PolicyClient(*self.policy_addr, retries=3)
                log.info("connected to the policy server at %s:%d", *self.policy_addr)
            except OSError:
                return None
        return self.policy_client

    def policy_run(self, instruction: str, steps: int | None = None, protocol: bool = False):
        """Run the policy for up to `steps` simulator steps, stopping early when motion stagnates or a policy query fails."""
        from plami.policy import backends

        sp = self.policy_spec
        chunk, interval, hist, replan = sp["chunk"], sp["interval"], sp["history"], sp["replan"]
        text = backends.normalize_instruction(instruction)
        given = steps is not None
        budget = int(steps) if given else int(sp["max_steps"])
        steps = int(min(max(budget, chunk), sp["max_steps"]))
        steps = int(np.ceil(steps / chunk) * chunk)
        if protocol:
            steps = max(1, int(self.horizon) - self.num_step)
        if self._policy() is None:
            self.last_policy = {
                "call": self.policy_calls,
                "instruction": text,
                "requested": steps,
                "steps_run": 0,
                "total_for_instruction": self.policy_cur[1] if self.policy_cur[0] == text else 0,
                "moving": False,
                "unavailable": True,
                "episode_over": self.episode_over,
            }
            log.warning("policy server not reachable; run_policy reports unavailable")
            return self.last_policy
        if self.policy_cur[0] != text:
            self.policy_cur = [text, 0]
        self.policy_calls += 1
        k = self.policy_calls
        ph = self.policy_hist
        cont = bool(ph and ph["instruction"] == text and ph["seq"] == self.update_seq and not protocol)
        if cont:
            frames, states = ph["frames"], ph["states"]
        else:
            frames = {key: collections.deque(maxlen=hist) for key in sp["cameras"]}
            states = collections.deque(maxlen=hist)
        zf = zipfile.ZipFile(os.path.join(self.policy_dir, f"call{k:04d}.zip"), "w", zipfile.ZIP_STORED)

        def observe(i, keep=True):
            f = self._policy_frames()
            for key, img in f.items():
                if keep:
                    frames[key].append(img)
                zf.writestr(
                    f"step{i:04d}_{key.rsplit('.', 1)[-1]}.jpg",
                    cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(),
                )
            if keep:
                states.append(
                    (backends.robocasa_state_quat if sp.get("state") == "quat" else backends.robocasa_state)(self.obs)
                )

        observe(0, keep=not cont)
        marks = [self._policy_mark()]
        plan = collections.deque()
        applied = []
        n = 0
        t0 = time.time()
        infer_s = []
        widths = [self.finger_width()]
        cmds, still, stop = [], 0, None
        events = []
        last_r = self._gripper_result()["result"]

        def grip_event(step):
            nonlocal last_r
            g = self._gripper_result()
            r = g["result"]
            if r != last_r:
                events.append(
                    {
                        "step": step,
                        "event": "slipped" if (last_r == "holding" and r == "empty") else r,
                        "width": g["width"],
                    }
                )
                last_r = r

        try:
            while n < steps and not self.episode_over:
                if not plan:
                    t1 = time.time()
                    try:
                        acts = self.policy_client.infer(
                            {key: backends.sample_history(q, hist) for key, q in frames.items()},
                            backends.sample_history(states, hist),
                            text,
                            sp["crop"],
                        )
                    except Exception as e:
                        log.error("policy query failed at step %d: %s", n, e)
                        self.policy_client.close()
                        self.policy_client = None
                        stop = "error"
                        break
                    infer_s.append(time.time() - t1)
                    plan.extend(np.asarray(acts, np.float32)[: sp["replan"]])
                act = np.asarray(plan.popleft(), np.float32)
                parts = backends.robocasa_unmap_action(act)
                named = {
                    self.arm_part(): parts["right"],
                    self.gripper_part(): parts["right_gripper"],
                    self.base_part(): parts["base"],
                }
                if "torso" in self.split:
                    named["torso"] = parts["torso"]
                a = self._action(named)
                a[-1] = parts["base_mode"]
                self.step(a)
                n += 1
                applied.append(act)
                self.gripper_open = bool(act[6] < 0.5)
                widths.append(self.finger_width())
                cmds.append(self.gripper_open)
                if n % interval == 0 and (n % replan == 0 or replan - n % replan <= (hist - 1) * interval):
                    observe(n)
                if n % chunk == 0:
                    marks.append(self._policy_mark())
                    still = 0 if self._moved(marks[-2], marks[-1]) else still + 1
                    last = cmds[-chunk:]
                    settled = abs(widths[-1] - widths[-1 - chunk]) < GRIP_EVENT_M
                    if all(c == last[0] for c in last) and settled:
                        grip_event(n)
                    if still >= IDLE_CHUNKS and not protocol:
                        stop = "idle"
                        break
                if protocol and self.first_success is not None:
                    stop = "success"
                    break
        finally:
            buf = io.BytesIO()
            np.save(buf, np.array(applied, np.float32))
            zf.writestr("actions.npy", buf.getvalue())
            zf.close()
        moving = self._moved(marks[-2], marks[-1]) if len(marks) >= 2 else False
        if stop is None:
            stop = "ended" if self.episode_over else ("horizon" if protocol else "budget")
        settle = 0
        fingers_moving = len(widths) >= 3 and abs(widths[-1] - widths[-3]) > GRIP_SETTLE_M
        flipped = len(cmds) >= 2 and any(c != cmds[-1] for c in cmds[-chunk:])
        if (fingers_moving or flipped) and not self.episode_over and not protocol:
            settle = self._settle_gripper(self._hold_ref())
        if not self.episode_over:
            grip_event(n)
        arm = self._arm_result("stalled") if stop in ("idle", "budget") else None
        if arm and arm["result"] not in ("contact", "limit"):
            arm = None
        self.policy_cur[1] += n
        self.policy_hist = {"instruction": text, "frames": frames, "states": states, "seq": self.update_seq + 1}
        self.last_policy = {
            "call": k,
            "instruction": text,
            "requested": steps,
            "steps_given": given,
            "steps_run": n,
            "total_for_instruction": self.policy_cur[1],
            "continued": cont,
            "moving": moving,
            "stop": stop,
            "events": events,
            "arm": arm,
            "queries": len(infer_s),
            "infer_s": round(float(np.sum(infer_s)), 2),
            "wall_s": round(time.time() - t0, 2),
            "settle_steps": settle,
            "gripper_open": bool(self.gripper_open),
            "finger_width": round(self.finger_width(), 4),
            "episode_over": self.episode_over,
        }
        log.info(
            "policy call %d %r: %d/%d steps, stop %s%s, gripper events %s, %d queries, %.1f s%s",
            k,
            text,
            n,
            steps,
            stop,
            f" ({arm['result']})" if arm else "",
            [(e["step"], e["event"]) for e in events],
            len(infer_s),
            time.time() - t0,
            f", gripper settled over {settle} more steps" if settle else "",
        )
        return self.last_policy

    def policy_grid(self, columns=policy_grid.COLUMNS, events=True):
        """check_policy: the last policy call as one image."""
        lp = self.last_policy or {}
        if not lp.get("steps_run"):
            return {
                "error": "no policy call has run any steps yet" if not lp else "the last run_policy call ran no steps"
            }
        if not policy_grid.MIN_COLUMNS <= columns <= policy_grid.MAX_COLUMNS:
            return {"error": f"columns must be {policy_grid.MIN_COLUMNS} to {policy_grid.MAX_COLUMNS}"}
        jpg, cols = policy_grid.render(
            os.path.join(self.policy_dir, f"call{lp['call']:04d}.zip"),
            (lp.get("events") or []) if events else [],
            columns,
        )
        with open(os.path.join(self.screenshots_dir, f"seq{self.update_seq:04d}_check_policy.jpg"), "wb") as f:
            f.write(jpg)
        return {"image": base64.b64encode(jpg).decode(), "call": lp["call"], "columns": cols}

    def end(self, by: str):
        self.episode_over, self.ended_by = True, by
        try:
            final, end_check = check_terms(self.env)
        except Exception:
            log.exception("end check not recorded")
            final, end_check = bool(self.env._check_success()), None
        verdict = {
            "task": self.task,
            "seed": self.seed,
            "split": self.split_name,
            "success": self.first_success is not None,
            "first_success_step": self.first_success,
            "steps_used": self.num_step,
            "task_horizon": self.horizon,
            "step_budget": self.step_budget,
            "ended_by": by,
            "final_success": final,
            "end_check": end_check,
            "first_success_at": self.first_success_at,
            "ended_at": time.time(),
        }
        vp = os.path.join(self.out, "verdict.json")
        with open(vp + ".tmp", "w") as f:
            json.dump(verdict, f, indent=1)
        os.replace(vp + ".tmp", vp)
        try:
            self.save_states()
        except OSError:
            log.exception("states.npz not saved")
        log.info("episode over (%s): success=%s steps=%d", by, self.first_success is not None, self.num_step)

    def apply(self, cmd: dict):
        with self.lock:
            if self.episode_over:
                return
            t0, s0, extra = time.time(), self.num_step, None
            self.update_seq_executing = self.update_seq + 1
            self._command_start()
            try:
                if cmd.get("done"):
                    self.end(cmd.get("done_by") or "agent")
                elif "robot_waypoint" in cmd:
                    w = cmd["robot_waypoint"]
                    eff_before = self.gripper_open
                    held = self._held()
                    reason = self.move_to(
                        np.asarray(w["position"], float), np.asarray(w["euler"], float), bool(w["gripper_open"])
                    )
                    self.last_move = {"arm": self._arm_result(reason)}
                    if self._effector_changed(eff_before):
                        self.last_move["gripper"] = self._gripper_result()
                    elif self._slip(held):
                        self.last_move["gripper"] = self._slip(held)
                    extra = self.last_move
                elif "base_move" in cmd:
                    b = cmd["base_move"]
                    held = self._held()
                    self.last_move = extra = {
                        "base": self.base_move(float(b.get("d_x", 0)), float(b.get("d_y", 0)), float(b.get("d_yaw", 0)))
                    }
                    if self._slip(held):
                        self.last_move["gripper"] = self._slip(held)
                elif "base_goto" in cmd:
                    g = cmd["base_goto"]
                    p0, yaw0 = self.base_pose()
                    held = self._held()
                    self.last_move = extra = {
                        "base": self.base_to(
                            np.array([float(g.get("x", p0[0])), float(g.get("y", p0[1]))]),
                            float(g["yaw"]) if g.get("yaw") is not None else yaw0,
                        )
                    }
                    if self._slip(held):
                        self.last_move["gripper"] = self._slip(held)
                elif "policy" in cmd:
                    if self.policy_name is None:
                        log.warning("policy command without a policy server")
                        extra = {"error": "no policy server"}
                    else:
                        st = cmd["policy"].get("steps")
                        extra = self.policy_run(
                            str(cmd["policy"].get("instruction", "")),
                            int(st) if st is not None else None,
                            protocol=bool(cmd["policy"].get("protocol")),
                        )
                        self.last_move = {"arm": extra.get("arm")} if extra.get("arm") else None
                elif "arm_pose" in cmd:
                    extra = self.arm_pose(str(cmd["arm_pose"].get("pose", "")), cmd["arm_pose"].get("look"))
                    self.last_move = {"arm": extra.get("arm")} if extra.get("arm") else None
                else:
                    log.warning("unknown command %s", list(cmd))
            except Exception as e:
                log.exception("command %s failed", list(cmd))
                extra = {"error": f"{type(e).__name__}: {e}"}
                self.last_move = {"error": extra["error"]}
                if "policy" in cmd:
                    self.last_policy = {
                        "call": self.policy_calls,
                        "instruction": str(cmd["policy"].get("instruction", "")),
                        "steps_run": 0,
                        "unavailable": True,
                        "error": extra["error"],
                        "episode_over": self.episode_over,
                    }
                if "arm_pose" in cmd:
                    self.last_stow = {
                        "pose": str(cmd["arm_pose"].get("pose", "")),
                        "stowed": False,
                        "reason": extra["error"],
                    }
            self.rgbd = self.capture()
            self.update_seq += 1
            self.save_snapshot_images()
            with open(os.path.join(self.out, "commands.jsonl"), "a") as f:
                f.write(
                    json.dumps(
                        {
                            "t": round(t0, 2),
                            "cmd": cmd,
                            "steps": self.num_step - s0,
                            "wall_s": round(time.time() - t0, 2),
                            "seq": self.update_seq,
                            **(
                                {("policy" if "policy" in cmd else "stow" if "arm_pose" in cmd else "move"): extra}
                                if extra
                                else {}
                            ),
                        }
                    )
                    + "\n"
                )


async def serve(ep: RoboCasaEpisode, base_port: int, forever: bool = False):
    from websockets.asyncio.server import serve as ws_serve
    from websockets.http11 import Response
    from websockets.datastructures import Headers

    def body(payload: dict):
        data = json.dumps(payload).encode()
        return Response(
            200, "OK", Headers([("Content-Type", "application/json"), ("Content-Length", str(len(data)))]), data
        )

    routes = {
        "/env.json": lambda: body(ep.env_json()),
        "/robot.json": lambda: body(ep.robot_json()),
        "/rgbd.json": lambda: body(ep.rgbd),
    }

    def process_request(connection, request):
        path, _, query = request.path.partition("?")
        if path == "/ui/live" and getattr(ep, "ws_live", None) is not None:
            return None
        if path == "/point.json":
            q = dict(urllib.parse.parse_qsl(query))
            try:
                return body(
                    ep.point_at(
                        q.get("view", ""),
                        float(q.get("u", "nan")),
                        float(q.get("v", "nan")),
                        int(q["frame_id"]) if q.get("frame_id") not in (None, "", "None") else None,
                        int(q.get("win", 5)),
                    )
                )
            except Exception as e:
                return body({"error": f"{type(e).__name__}: {e}"})
        if path == "/region.json":
            q = dict(urllib.parse.parse_qsl(query))
            try:
                return body(
                    ep.region_at(
                        q.get("view", ""),
                        [float(x) for x in q.get("box", "").split(",")],
                        int(q.get("cells", 8)),
                        int(q["frame_id"]) if q.get("frame_id") not in (None, "", "None") else None,
                    )
                )
            except Exception as e:
                return body({"error": f"{type(e).__name__}: {e}"})
        if path == "/reach.json":
            q = dict(urllib.parse.parse_qsl(query))
            try:
                eul = (
                    [np.radians(float(q[k])) for k in ("roll", "pitch", "yaw")]
                    if all(q.get(k) not in (None, "") for k in ("roll", "pitch", "yaw"))
                    else None
                )
                if eul is None and any(q.get(k) not in (None, "") for k in ("roll", "pitch", "yaw")):
                    cur = np.degrees(ep.eef_rot().as_euler("xyz"))
                    eul = [np.radians(float(q.get(k) or cur[i])) for i, k in enumerate(("roll", "pitch", "yaw"))]
                base = None
                if any(q.get(k) not in (None, "") for k in ("base_x", "base_y", "base_yaw")):
                    bp, byaw = ep.base_pose()
                    base = (
                        float(q.get("base_x") or bp[0]),
                        float(q.get("base_y") or bp[1]),
                        np.radians(float(q["base_yaw"])) if q.get("base_yaw") not in (None, "") else byaw,
                    )
                return body(ep.reach_at([float(q["x"]), float(q["y"]), float(q["z"])], eul, base))
            except Exception as e:
                return body({"error": f"{type(e).__name__}: {e}"})
        if path == "/policy_grid.json":
            q = dict(urllib.parse.parse_qsl(query))
            try:
                return body(
                    ep.policy_grid(
                        int(q.get("columns") or policy_grid.COLUMNS),
                        **({"events": q["events"] != "0"} if "events" in q else {}),
                    )
                )
            except Exception as e:
                return body({"error": f"{type(e).__name__}: {e}"})
        h = routes.get(path)
        if h is None:
            extra = getattr(ep, "http_extra", None)
            r = extra(path, dict(urllib.parse.parse_qsl(query))) if extra else None
            if r is None:
                return Response(404, "Not Found", Headers(), b"")
            status, hs, data = r
            return Response(status, "OK" if status == 200 else "Not Found", Headers(hs), data)
        return h()

    async def on_cmd(ws):
        async for msg in ws:
            for cmd in json.loads(msg):
                await asyncio.get_event_loop().run_in_executor(None, ep.apply, cmd)

    async def on_http_ws(ws):
        live = getattr(ep, "ws_live", None)
        if live is not None and ws.request.path.startswith("/ui/live"):
            await live(ws)

    async with (
        ws_serve(on_http_ws, "localhost", base_port + 1, process_request=process_request),
        ws_serve(on_cmd, "localhost", base_port + 2),
    ):
        log.info("serving http on %d, commands on %d", base_port + 1, base_port + 2)
        while (not getattr(ep, "shutdown", False)) if forever else (not ep.episode_over):
            await asyncio.sleep(0.5)
        lock = getattr(ep, "lock", None)
        if lock is not None:
            await asyncio.get_event_loop().run_in_executor(None, lambda: (lock.acquire(), lock.release()))
        await asyncio.sleep(2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--base-port", type=int, default=int(os.environ.get("PLAMI_BASE_PORT", 8100)))
    p.add_argument(
        "--size",
        type=int,
        default=448,
        help="native render size = 2 x OBS_SIZE (224): camera_raw is native, query_depth halves its pixels",
    )
    p.add_argument("--step-budget", type=int, default=None, help="simulation-step cap; default none")
    p.add_argument(
        "--policy", default=None, help="host:port of a policy server; enables the policy command (run_policy tool)"
    )
    p.add_argument("--policy-name", default="xr1", help="policy spec in plami/policy/backends.py")
    p.add_argument(
        "--stop-on-success",
        action="store_true",
        help="end the episode at the first success (plami-privileged; boxed_episode.sh sets it from the toolset flag)",
    )
    p.add_argument("--split", default="target", choices=["target", "pretrain"], help="RoboCasa kitchen split")
    a = p.parse_args()
    global STOP_ON_SUCCESS
    STOP_ON_SUCCESS = a.stop_on_success
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ep = RoboCasaEpisode(a.task, a.seed, a.out, a.size, a.step_budget, a.policy, a.policy_name, a.split)
    asyncio.run(serve(ep, a.base_port))


if __name__ == "__main__":
    main()
