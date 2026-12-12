"""RoboLab / RoboVoLo simulator server (Isaac Lab): one process is one episode. Inherits the generic parts of the RoboCasa server."""

# Isaac Sim requires an NVIDIA GPU.
from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from plami.sim import policy_grid
from plami.sim.robocasa.env_server import (
    RoboCasaEpisode,
    FRAME_BUFFER,
    IDLE_CHUNKS,
    JOINT_LIMIT_MARGIN,
    STALL_STEPS,
    MAX_WAYPOINT_STEPS,
    POS_TOL as MOVE_POS_TOL,
    ROT_TOL as MOVE_ROT_TOL,
    REACH_ITERS,
    REACH_STEP_RAD,
    REACH_DAMP,
    CONTACT_WINDOW,
    HOLD_WIDTH_M,
    STOW_RATE_RAD,
    STOW_DONE_RAD,
    STOW_IDLE_STEPS,
    STOW_MIN_STEPS,
    GRIP_EVENT_M,
    GRIP_SETTLE_STEPS,
    GRIP_MIN_STEPS,
    GRIP_MAX_STEPS,
    GRIP_SETTLE_M,
)
from plami.sim.robolab import panda_kin
from plami.tools.rgbd.sensors import encode_snapshot

log = logging.getLogger("robolab_env")

CAMS = {"agentview": "over_shoulder_left_camera", "wrist": "wrist_cam"}
POLICY_KEYS = {"agentview": "observation/exterior_image_1_left", "wrist": "observation/wrist_image_left"}
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINT = "finger_joint"
EE_BODY = "base_link"
Q_CLOSED = np.pi / 4
STROKE_M = 0.085
FINGERTIP_M = 0.1628
HAND_BODIES = "(base_link|left_outer_knuckle|left_inner_knuckle|left_outer_finger|left_inner_finger|right_outer_knuckle|right_inner_knuckle|right_outer_finger|right_inner_finger)"
MOVE_STEP_M, MOVE_STEP_RAD = 0.01, np.deg2rad(3.0)
GRIP_WAIT_STEPS = 20
RENDER_WARM = 2
WATCHDOG_S = 300
STOW_NEAR_RAD = 0.3
CONTROL_HZ = 15
TASK_SUBDIR = "robovolo"


class OpenPIClient:
    """openpi's websocket policy protocol."""

    def __init__(self, host: str, port: int):
        import websockets.sync.client
        from openpi_client import msgpack_numpy

        self._ws = websockets.sync.client.connect(
            f"ws://{host}:{port}", compression=None, max_size=None, ping_interval=None, open_timeout=10
        )
        self.metadata = msgpack_numpy.unpackb(self._ws.recv())
        self._packer = msgpack_numpy.Packer()
        self._unpack = msgpack_numpy.unpackb

    def infer(self, obs: dict) -> np.ndarray:
        self._ws.send(self._packer.pack(obs))
        r = self._ws.recv()
        if isinstance(r, str):
            raise RuntimeError("policy server: " + r)
        return np.asarray(self._unpack(r)["actions"], np.float32)

    def close(self):
        try:
            self._ws.close()
        except Exception:
            pass


def _np(x, env_id=0):
    """One env's row of an Isaac Lab tensor / ProxyArray as a numpy array."""
    t = getattr(x, "torch", x)
    return np.asarray(t[env_id].detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)[env_id])


class RobolabEpisode(RoboCasaEpisode):
    def __init__(
        self,
        task: str,
        seed: int,
        out: str,
        size: int = 448,
        step_budget: int | None = None,
        policy: str | None = None,
        policy_name: str = "pi05_droid",
        device: str = "cuda:0",
        extra_cam_types: tuple = (),
        variant: dict | None = None,
    ):
        """Build the task's environment with RoboLab's factory, plus depth on the policy cameras and contact sensors."""
        import torch
        import omni.kit.app, omni.timeline
        import robolab.constants
        from robolab.constants import set_output_dir
        from robolab.core.environments.factory import create_env_cfg
        from robolab.core.environments.env import RobolabEnv
        from robolab.core.environments.runtime import _apply_render_settings, check_scene_valid
        from robolab.core.task.instruction import select_instruction_fields, primary_instruction
        from robolab.core.utils.isaaclab_compat import prepare_env_cfg
        from robolab.core.world.world_state import get_world
        from robolab.robots.droid import (
            DroidCfg,
            DroidJointPositionActionCfg,
            ProprioceptionObservationCfg,
            WristCameraCfg,
            contact_gripper,
        )
        from robolab.variations.camera import OverShoulderLeftCameraCfg, with_depth
        from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
        from robolab.variations.lighting import SphereLightCfg
        from robolab.core.observations.observation_utils import generate_image_obs_from_cameras, generate_obs_cfg
        from isaaclab.sensors import ContactSensorCfg

        self.torch = torch
        log.info("building the task configuration for %s", task)
        self.task, self.seed, self.out, self.size, self.device = task, seed, out, size, device
        os.makedirs(out, exist_ok=True)
        self.screenshots_dir = os.path.join(out, "screenshots")
        os.makedirs(self.screenshots_dir, exist_ok=True)
        set_output_dir(os.path.join(out, "robolab"))
        import copy
        from isaaclab.utils import configclass
        from robolab.robots import droid as droid_mod

        V = {"lazy": True, "contact": True, "depth": True, **(variant or {})}
        OSL, WristD = (
            (with_depth(OverShoulderLeftCameraCfg), with_depth(WristCameraCfg))
            if V["depth"]
            else (OverShoulderLeftCameraCfg, WristCameraCfg)
        )
        wrist = copy.deepcopy(droid_mod._WRIST_CAM)
        if V["depth"] and "depth" not in wrist.data_types:
            wrist.data_types = [*wrist.data_types, "depth"]
        if extra_cam_types:
            wrist.data_types = [*wrist.data_types, *extra_cam_types]
            osl = copy.deepcopy(
                OverShoulderLeftCameraCfg.__dataclass_fields__["over_shoulder_left_camera"].default_factory()
            )
            osl.data_types = [*osl.data_types, "depth", *extra_cam_types]
            OSL = configclass(
                type(
                    "OverShoulderLeftCameraCfgWithAnnotators",
                    (OverShoulderLeftCameraCfg,),
                    {"over_shoulder_left_camera": osl},
                )
            )
        RobotD = configclass(type("DroidCfgWithDepth", (DroidCfg,), {"wrist_cam": wrist}))
        ImageObs = generate_image_obs_from_cameras([OSL, WristD])
        Obs = generate_obs_cfg({"image_obs": ImageObs(), "proprio_obs": ProprioceptionObservationCfg()})
        import re, glob

        files = [
            f
            for f in sorted(glob.glob(os.path.join(robolab.constants.TASK_DIR, TASK_SUBDIR, "*.py")))
            if re.search(rf"^class\s+{re.escape(task)}\s*\(", open(f).read(), re.M)
        ]
        if len(files) != 1:
            raise ValueError(f"task {task!r}: {len(files)} files define it under {TASK_SUBDIR}/ ({files})")
        log.info("task file %s", files[0])
        cfg_cls = create_env_cfg(
            files[0],
            observations_cfg=Obs(),
            actions_cfg=DroidJointPositionActionCfg(),
            robot_cfg=RobotD,
            camera_cfg=[OSL],
            lighting_cfg=SphereLightCfg,
            background_cfg=HomeOfficeBackgroundCfg,
            contact_gripper=contact_gripper,
            lazy_sensor_update=V["lazy"],
            dt=1 / (60 * 2),
            render_interval=8,
            decimation=8,
            seed=1,
        )
        cfg = cfg_cls()
        cfg.sim.device = device
        cfg.seed = int(seed)
        cfg.scene.num_envs = 1
        cfg.num_envs = 1
        if V["contact"]:
            cfg.scene.plami_hand = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/robot/Gripper/Robotiq_2F_85/" + HAND_BODIES, update_period=0.0
            )
        if V["contact"]:
            cfg.scene.plami_arm = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/robot/panda_link[1-7]", update_period=0.0)
        succ = cfg.terminations.success
        self.success_fn, self.success_params = succ.func, dict(succ.params or {})
        self.horizon = int(round(float(cfg.episode_length_s) * CONTROL_HZ))
        cfg.terminations.success = None
        cfg.episode_length_s = 10**7
        cfg._instruction_variants = cfg.instruction
        cfg.instruction = select_instruction_fields(cfg.instruction, ["default"])
        _, self.language = primary_instruction(cfg.instruction)
        _apply_render_settings(cfg, "realtime", None)
        prepare_env_cfg(cfg)

        class RobolabEnv(RobolabEnv):
            """Environment that never freezes or resets after the first reset."""

            def _reset_idx(self_, env_ids):
                if not self_._has_stepped:
                    return super()._reset_idx(env_ids)
                log.warning(
                    "reset requested at step %d (ignored: the server owns the episode)",
                    int(self_.episode_length_buf[0].item()),
                )

        log.info("configuration built (%d steps budget); creating the environment", self.horizon)
        self.env = RobolabEnv(cfg)
        check_scene_valid(self.env)
        log.info("environment created; resetting")
        if hasattr(self.env.sim, "_app_control_on_stop_handle"):
            self.env.sim._app_control_on_stop_handle = None
        self.env.output_dir = robolab.constants.get_output_dir()
        self.cfg, self.world = cfg, get_world(self.env)
        self.timeline, self.kit_app = omni.timeline.get_timeline_interface(), omni.kit.app.get_app()
        self.obs, _ = self.env.reset()
        self.obs, _ = self.env.reset()
        self.task_kind = "robovolo"
        self.step_budget = step_budget
        self.split_name = None
        self.robot = self.env.scene["robot"]
        names = list(self.robot.joint_names)
        self.arm_jids = [names.index(n) for n in ARM_JOINTS]
        self.finger_jid = names.index(FINGER_JOINT)
        bodies = list(self.robot.body_names)
        self.ee_bidx = bodies.index(EE_BODY)
        self.is_fixed = bool(getattr(self.robot, "is_fixed_base", True))
        self.base_dofs = int(getattr(self.robot, "num_base_dofs", 0))
        lim = getattr(self.robot.data, "joint_pos_limits", None)
        self.arm_range = np.asarray(_np(lim)[self.arm_jids], float) if lim is not None else panda_kin.LIMITS.copy()
        log.info(
            "arm joint ranges from %s: %s",
            "the articulation" if lim is not None else "the datasheet",
            np.round(self.arm_range, 3).tolist(),
        )
        self.hand_sensor, self.arm_sensor = self.env.scene.sensors.get("plami_hand"), self.env.scene.sensors.get(
            "plami_arm"
        )
        log.info(
            "contact sensors: hand %s; arm %s",
            getattr(self.hand_sensor, "body_names", None),
            getattr(self.arm_sensor, "body_names", None),
        )
        self.objects = [n for n in (cfg.contact_object_list or []) if n not in ("table", "robot")]
        q = self.arm_joints()
        T_live = np.eye(4)
        T_live[:3, 3] = self._bl_pos()
        T_live[:3, :3] = self._bl_rot().as_matrix()
        self.T_base = np.eye(4)
        self.T_base[:3, 3] = _np(self.robot.data.root_pos_w)
        self.T_base[:3, :3] = R.from_quat(
            self._quat_wxyz(_np(self.robot.data.root_quat_w)), scalar_first=True
        ).as_matrix()
        self.T_tool = np.linalg.inv(panda_kin.fk(q, self.T_base)) @ T_live
        self.R_tool = R.from_matrix(self.T_tool[:3, :3])
        E0, B0 = self._cam_E_sensor("wrist"), self._bl_T()
        self._wrist_mount = np.linalg.inv(B0) @ E0
        cfg_pos = np.asarray((getattr(self.cfg.scene, "wrist_cam", None) or droid_mod._WRIST_CAM).offset.pos, float)
        got = self._wrist_mount[:3, 3]
        log.info(
            "wrist camera mount on the gripper body: position %s (camera config offset %s), axes %s",
            np.round(got, 4).tolist(),
            cfg_pos.tolist(),
            np.round(self._wrist_mount[:3, :3], 3).tolist(),
        )
        if np.linalg.norm(got - cfg_pos) > 0.005:
            raise RuntimeError(
                f"wrist camera mount {np.round(got, 4).tolist()} differs from the config offset {cfg_pos.tolist()} by more than 5 mm: the start pose of the sensor is not the arm's"
            )
        zw = self.eef_rot().apply([0.0, 0.0, 1.0])
        log.info(
            "hand frame check: the approach axis at the start pose is %s (world; expected pointing down)",
            np.round(zw, 3).tolist(),
        )
        assert zw[2] < -0.8, f"the hand frame's z does not point down at the start pose: {zw}"
        self.has_base = False
        self.gripper_open = True
        self.num_step, self.first_success, self.episode_over, self.ended_by = 0, None, False, None
        self.first_success_at, self.final_success, self.stage = None, None, None
        self._t_env = self._t_extra = 0.0
        self._render_on, self._last_rendered, self._rendered_steps = False, True, 0
        self.render_switch = os.environ.get("PLAMI_RENDER_SWITCH", "0") == "1"
        self.update_seq, self.lock = 0, threading.Lock()
        self.frames = {}
        self.policy_name, self.last_policy = None, None
        from plami.sim.robots import SPECS

        self.robot_spec = SPECS.get("franka_robotiq")
        self.last_stow, self.last_move = None, None
        self._contact_recent = collections.deque(maxlen=CONTACT_WINDOW)
        self._contact_base = (0.0, 0.0)
        self.jaw_axis = self._measure_jaw_axis()
        if policy:
            self._policy_setup(policy, policy_name)
        self.rgbd = self.capture()
        self.update_seq = 1
        self.states, self.state_seq = [], []
        self._record_state()
        self.save_snapshot_images()
        self._cache = {"robot": self.robot_json(), "env": self.env_json()}
        log.info(
            "task %s seed %s horizon %s lang %r objects %s tool offset %s",
            task,
            seed,
            self.horizon,
            self.language,
            self.objects,
            np.round(self.T_tool[:3, 3], 4).tolist(),
        )

    @staticmethod
    def _quat_wxyz(q):
        from robolab.core.utils.isaaclab_compat import quat_isaaclab_to_wxyz

        return np.asarray(quat_isaaclab_to_wxyz(np.asarray(q, float)), float)

    def arm_joints(self):
        return np.asarray(_np(self.robot.data.joint_pos)[self.arm_jids], float)

    def finger_q(self):
        return float(_np(self.robot.data.joint_pos)[self.finger_jid])

    def finger_width(self):
        return float(STROKE_M * max(0.0, 1.0 - self.finger_q() / Q_CLOSED))

    def _bl_pos(self):
        return np.asarray(_np(self.robot.data.body_pos_w)[self.ee_bidx], float)

    def _bl_rot(self) -> R:
        return R.from_quat(self._quat_wxyz(_np(self.robot.data.body_quat_w)[self.ee_bidx]), scalar_first=True)

    def eef_rot(self) -> R:
        return self._bl_rot() * self.R_tool.inv()

    def eef_pos(self):
        return self._bl_pos() + FINGERTIP_M * self.eef_rot().apply([0.0, 0.0, 1.0])

    def _hand_to_bl(self, pos, rot: R):
        """A hand pose (fingertip midpoint, hand frame) -> the gripper body's pose, which the IK and the DH solver work on."""
        return np.asarray(pos, float) - FINGERTIP_M * rot.apply([0.0, 0.0, 1.0]), rot * self.R_tool

    def base_pose(self):
        return np.zeros(2), 0.0

    def joints_at_limit(self):
        q = self.arm_joints()
        lo, hi = self.arm_range.T
        names = [n for n, _, _ in (self.robot_spec or {}).get("joints") or []] or [f"joint {i + 1}" for i in range(7)]
        return [names[i] for i in range(7) if q[i] - lo[i] <= JOINT_LIMIT_MARGIN or hi[i] - q[i] <= JOINT_LIMIT_MARGIN]

    def _measure_jaw_axis(self):
        """The fingers' opening line in the HAND frame (z = approach)."""
        spec = np.asarray((self.robot_spec or {}).get("jaw_axis") or [0, 1, 0], float)
        v = self.R_tool.apply([0.0, 1.0, 0.0])
        log.info(
            "jaw axis in the hand frame (the gripper body's y axis): %s (spec %s)",
            np.round(v, 3).tolist(),
            spec.tolist(),
        )
        assert (
            abs(float(v @ spec)) > 0.99
        ), f"the gripper body's y axis {np.round(v, 3).tolist()} (hand frame) is not the spec's jaw axis {spec.tolist()}"
        return spec

    def jaw_axis_world(self):
        return self.eef_rot().apply(self.jaw_axis).round(5).tolist()

    def robot_json(self):
        return {
            "arms": {
                "robot0": {
                    "side": None,
                    "position": self.eef_pos().round(5).tolist(),
                    "euler": self.eef_rot().as_euler("xyz").round(5).tolist(),
                    "gripper_open": bool(self.gripper_open),
                    "fingers_open": bool(self._fingers_open()),
                    "finger_width": round(self.finger_width(), 4),
                    "joints_deg": np.degrees(self.arm_joints()).round(1).tolist(),
                    "joints_at_limit": self.joints_at_limit(),
                    "jaw_axis": self.jaw_axis.round(3).tolist(),
                }
            },
            "update_seq": self.update_seq,
            "jaw_axis_world": self.jaw_axis_world(),
        }

    def env_json(self):
        return {
            "task": self.task,
            "task_name": self.task,
            "language": self.language,
            "task_kind": self.task_kind,
            "arms": ["robot0"],
            "base": False,
            "split": None,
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
        }

    def _record_state(self, contact=None):
        hand_n, arm_n = contact if contact is not None else (0.0, 0.0)
        objs = []
        for n in self.objects:
            try:
                p, q = self.world.get_pose(n, is_relative=True, env_id=0)
                objs += [*p.detach().cpu().numpy().tolist(), *q.detach().cpu().numpy().tolist()]
            except Exception:
                objs += [np.nan] * 7
        ee = np.concatenate([self.eef_pos(), self.eef_rot().as_quat(scalar_first=True)])
        self.states.append(
            np.concatenate(
                [
                    [self.num_step, self.num_step / CONTROL_HZ],
                    self.arm_joints(),
                    [self.finger_q()],
                    ee,
                    [hand_n, arm_n],
                    np.asarray(objs, float),
                ]
            )
        )
        self.state_seq.append(getattr(self, "update_seq_executing", self.update_seq))
        if len(self.states) % 500 == 0:
            self.save_states()

    def save_states(self):
        path = os.path.join(self.out, "states.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(
                f,
                states=np.array(self.states, dtype=np.float32),
                seq=np.array(self.state_seq, dtype=np.int32),
                objects=np.array(self.objects),
                layout="step,time,arm_q[7],finger_q,ee_pos[3],ee_quat_wxyz[4],hand_n,arm_n,objects[k x (pos3, quat_wxyz4)]",
            )
        os.replace(path + ".tmp", path)

    def _fit(self, img, size, nearest=False):
        h, w = img.shape[:2]
        nh, nw = size, int(w * size / h)
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA), nw / w, nh / h

    def _bl_T(self):
        T = np.eye(4)
        T[:3, :3] = self._bl_rot().as_matrix()
        T[:3, 3] = self._bl_pos()
        return T

    def _cam_E(self, view):
        """Camera-to-world, OpenCV axes."""
        if view == "wrist" and getattr(self, "_wrist_mount", None) is not None:
            return self._bl_T() @ self._wrist_mount
        return self._cam_E_sensor(view)

    def _cam_E_sensor(self, view):
        im = self.obs["image_obs"]
        cam = CAMS[view]
        p = _np(im[f"{cam}_pos"])
        q = _np(im[f"{cam}_quat"])
        E = np.eye(4)
        E[:3, :3] = R.from_quat(np.asarray(q, float), scalar_first=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        E[:3, 3] = p
        return E

    def _fresh_frames(self):
        """Two steps with the renderer on, the arm held at its joint targets and the gripper command unchanged, when the last step skipped the renderer."""
        if self._last_rendered or not hasattr(self, "env"):
            return
        q = self.arm_joints()
        self._render_on = True
        for _ in range(RENDER_WARM):
            self.step(self._act(q, not self.gripper_open))
        self._render_on = False

    def capture(self):
        self._fresh_frames()
        cams, raw = {}, {}
        im = self.obs["image_obs"]
        for view, cam in CAMS.items():
            rgb = np.ascontiguousarray(_np(im[cam])[..., :3].astype(np.uint8))
            d = np.asarray(_np(im[f"{cam}_depth"]), np.float32).reshape(rgb.shape[:2])
            d = np.where(np.isfinite(d), d, 0.0).astype(np.float32)
            K0 = np.asarray(_np(im[f"{cam}_K"]), float)
            rgb_s, sx, sy = self._fit(rgb, self.size)
            d_s, _, _ = self._fit(d, self.size, nearest=True)
            K = np.array([[sx * K0[0, 0], 0, sx * K0[0, 2]], [0, sy * K0[1, 1], sy * K0[1, 2]], [0, 0, 1]], float)
            E = self._cam_E(view)
            cams[view] = {"rgb": rgb_s, "depth": d_s, "K": K, "E": E}
            raw[view] = {"depth": d_s, "K": K, "E": E}
        snap = encode_snapshot(cams, self.update_seq + 1)
        self.frames[snap["frame_id"]] = raw
        while len(self.frames) > FRAME_BUFFER:
            self.frames.pop(next(iter(self.frames)))
        return snap

    def jaw_offset(self, point, fid=None):
        """The offset of a world point from the fingertip midpoint in the gripper's own axes."""
        try:
            rot = self.eef_rot()
            d = np.asarray(point, float) - self.eef_pos()
            a = rot.apply([0.0, 0.0, 1.0])
            o = rot.apply(self.jaw_axis)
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
                K, E = w["K"], self._cam_E("wrist")
                Einv = np.linalg.inv(E)
                p0 = self.eef_pos()

                def uv(pw):
                    pc = Einv @ np.array([pw[0], pw[1], pw[2], 1.0])
                    return (
                        None
                        if pc[2] <= 1e-6
                        else (K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2])
                    )

                c0, co, cn = uv(p0), uv(p0 + 0.05 * o), uv(p0 + 0.05 * n)
                if c0 and co and cn:
                    do, dn = (co[0] - c0[0], co[1] - c0[1]), (cn[0] - c0[0], cn[1] - c0[1])
                    if abs(do[0]) + abs(dn[1]) >= abs(do[1]) + abs(dn[0]):
                        right = out["opening_m"] * (1 if do[0] >= 0 else -1)
                        up = out["across_m"] * (1 if dn[1] <= 0 else -1)
                    else:
                        right = out["across_m"] * (1 if dn[0] >= 0 else -1)
                        up = out["opening_m"] * (1 if do[1] <= 0 else -1)
                    out["image"] = {"right_m": round(float(right), 3), "up_m": round(float(up), 3)}
            return out
        except Exception as e:
            return {"error": str(e)}

    def _act(self, q, closed: bool):
        return self.torch.tensor(
            [[*np.asarray(q, np.float32), 1.0 if closed else 0.0]], dtype=self.torch.float32, device=self.env.device
        )

    def _success_now(self) -> bool:
        v = self.success_fn(self.env, **self.success_params)
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        return bool(np.asarray(v).reshape(-1)[0])

    def _stage_info(self):
        try:
            from robolab.core.events.subtask_recorder import SubtaskCompletionRecorderTerm

            term = self.env.recorder_manager.get_term(SubtaskCompletionRecorderTerm)
            info = term.infos[0] if term is not None and getattr(term, "infos", None) else None
            return (
                {
                    k: (float(v) if k == "score" else v)
                    for k, v in info.items()
                    if k in ("status", "completed", "score", "info")
                }
                if info
                else None
            )
        except Exception as e:
            log.debug("stage info: %s", e)
            return None

    def step(self, action):
        while not self.timeline.is_playing():
            self.kit_app.update()
        t0 = time.time()
        r = bool(self._render_on) or not self.render_switch
        self.env.render_enabled = r
        self._last_rendered = r
        self._rendered_steps += int(r)
        self.obs, _, _, _, _ = self.env.step(action)
        t1 = time.time()
        self.num_step += 1
        c = self._arm_contact()
        self._contact_recent.append(c)
        self._record_state(c)
        try:
            ok = self._success_now()
        except Exception:
            log.exception("success predicate failed at step %d", self.num_step)
            ok = False
        self.final_success = ok
        if self.first_success is None and ok:
            self.first_success = self.num_step
            self.first_success_at = time.time()
            log.info("success predicate first true at step %d", self.num_step)
        self.stage = self._stage_info() or self.stage
        self._t_env += t1 - t0
        self._t_extra += time.time() - t1
        if self.step_budget is not None and self.num_step >= self.step_budget and not self.episode_over:
            self.end("sim")

    def _arm_contact(self):
        """(hand_N, arm_N)."""

        def tot(s):
            if s is None:
                return 0.0
            f = _np(s.data.net_forces_w)
            return float(np.linalg.norm(np.asarray(f, float).reshape(-1, 3), axis=1).sum())

        return tot(self.hand_sensor), tot(self.arm_sensor)

    def _command_start(self):
        self._contact_recent.clear()
        self._contact_base = self._arm_contact()

    def _na(self, what):
        raise RuntimeError(f"{what} is not available on this robot")

    def base_move(self, *a, **k):
        self._na("base_move")

    def base_to(self, *a, **k):
        self._na("base_goto")

    def _jacobian(self):
        d = self.robot.data
        J = getattr(d, "body_link_jacobian_w", None)
        if J is None:
            J = getattr(d, "body_jacobian_w")
        jb = self.ee_bidx - 1 if self.is_fixed else self.ee_bidx
        jids = [j + self.base_dofs for j in self.arm_jids]
        return np.asarray(getattr(J, "torch", J)[0, jb][:, jids].detach().cpu().numpy(), float)

    def _ik_step(self, dp, drot):
        """Joint targets for one step."""
        J = self._jacobian()
        e = np.concatenate([dp, drot])
        dq = J.T @ np.linalg.solve(J @ J.T + (REACH_DAMP**2) * np.eye(6), e)
        lo, hi = self.arm_range.T
        return np.clip(self.arm_joints() + dq, lo + JOINT_LIMIT_MARGIN, hi - JOINT_LIMIT_MARGIN)

    def move_to(self, pos, euler, gripper_open: bool):
        """-> how the arm loop ended."""
        goal_p, goal_r = self._hand_to_bl(pos, R.from_euler("xyz", euler))
        best, best_rot, stalled, reason = np.inf, np.inf, 0, "cap"
        s_move = self.num_step
        self._grip_again = False
        for _ in range(MAX_WAYPOINT_STEPS):
            if self.episode_over:
                break
            dp = goal_p - self._bl_pos()
            drot = (goal_r * self._bl_rot().inv()).as_rotvec()
            err, err_rot = np.linalg.norm(dp), np.linalg.norm(drot)
            if err < MOVE_POS_TOL and err_rot < MOVE_ROT_TOL:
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
            if err > MOVE_STEP_M:
                dp *= MOVE_STEP_M / err
            if err_rot > MOVE_STEP_RAD:
                drot *= MOVE_STEP_RAD / err_rot
            self.step(self._act(self._ik_step(dp, drot), not self.gripper_open))
        again = bool(gripper_open) and self.gripper_open and self.num_step == s_move and not self._fingers_open()
        if (bool(gripper_open) != self.gripper_open or again) and not self.episode_over:
            self._grip_again = again
            self.gripper_open = bool(gripper_open)
            self._settle_gripper(None, wait=True)
        return reason

    def _settle_gripper(self, ref=None, wait=False):
        """The current gripper command held (arm targets = the current joints) until the fingers are quiet."""
        prev, quiet, s0 = self.finger_width(), 0, self.num_step
        q = self.arm_joints()
        for i in range(GRIP_MAX_STEPS):
            if self.episode_over:
                break
            self.step(self._act(q, not self.gripper_open))
            w = self.finger_width()
            quiet = quiet + 1 if abs(w - prev) < GRIP_SETTLE_M else 0
            at_end = (not wait) or (not self.gripper_open) or self._fingers_open()
            if i + 1 >= GRIP_MIN_STEPS and quiet >= GRIP_SETTLE_STEPS and (at_end or i + 1 >= GRIP_WAIT_STEPS):
                break
            prev = w
        return self.num_step - s0

    def _fingers_open(self) -> bool:
        return self.finger_width() >= STROKE_M - HOLD_WIDTH_M

    def _gripper_result(self):
        if self.gripper_open and not self._fingers_open():
            return {"result": "not_open", "width": round(self.finger_width(), 4), "stroke": STROKE_M}
        return super()._gripper_result()

    def _effector_changed(self, before: bool) -> bool:
        again, self._grip_again = getattr(self, "_grip_again", False), False
        return again or super()._effector_changed(before)

    def _finger_objects(self):
        """The task's objects the gripper touches."""
        out = []
        for n in self.objects:
            try:
                c = self.world.in_contact(n, "gripper", env_id=0)
                if bool(c.item() if hasattr(c, "item") else c):
                    out.append(n)
            except Exception:
                pass
        return sorted(out)

    def _pose_world(self, joints):
        """The hand pose (fingertip midpoint, hand frame) at a joint configuration."""
        T = panda_kin.fk(np.asarray(joints, float), self.T_base)
        rot = R.from_matrix(T[:3, :3])
        return T[:3, 3] + FINGERTIP_M * rot.apply([0.0, 0.0, 1.0]), rot

    def arm_pose(self, name: str, look: str | None = None):
        """stow_arm: drive the arm to a named configuration in joint space."""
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
            self._settle_gripper()
        w = self.finger_width()
        if not self.gripper_open and w > HOLD_WIDTH_M:
            self.last_stow = {"pose": name, "stowed": False, "reason": "holding", "finger_width": round(w, 4)}
            return self.last_stow
        s1 = self.num_step
        if self.gripper_open:
            grip = {"result": "open"}
        elif touching := self._finger_objects():
            grip = {"result": "kept closed", "touching": touching}
        else:
            self.gripper_open = True
            self._settle_gripper(wait=True)
            grip = (
                {"result": "opened", "steps": self.num_step - s1}
                if self._fingers_open()
                else {
                    "result": "not opened",
                    "steps": self.num_step - s1,
                    "width": round(self.finger_width(), 4),
                    "stroke": STROKE_M,
                }
            )
        target = np.asarray(poses[name]["joints"], float)
        legs = []
        if name != "home" and "home" in poses:
            home_q = np.asarray(poses["home"]["joints"], float)
            q_now = self.arm_joints()
            if np.abs(q_now - home_q).max() > STOW_NEAR_RAD and np.abs(q_now - target).max() > STOW_NEAR_RAD:
                legs.append(home_q)
        legs.append(target)
        reason = "cap"
        for leg_q in legs:
            if self.episode_over:
                break
            reason = self._joint_leg(leg_q)
        off = float(np.abs(self.arm_joints() - target).max())
        self.last_stow = {
            "pose": name,
            "look": None,
            "stowed": True,
            "via_home": len(legs) > 1,
            "joint_offset_rad": round(off, 3),
            "steps": self.num_step - s0,
            "arm": self._arm_result(reason),
            "gripper": grip,
        }
        log.info("stow %s: %d steps, joint offset %.3f rad, %s", name, self.num_step - s0, off, reason)
        return self.last_stow

    def _joint_leg(self, target) -> str:
        """One joint-space leg of a stow."""
        q0 = self.arm_joints()
        dq = np.asarray(target, float) - q0
        n = max(STOW_MIN_STEPS, int(np.ceil(float(np.abs(dq).max()) / STOW_RATE_RAD)))
        best, stalled = np.inf, 0
        for k in range(MAX_WAYPOINT_STEPS):
            if self.episode_over:
                return "cap"
            err = float(np.abs(self.arm_joints() - target).max())
            if k >= n and err < STOW_DONE_RAD:
                return "reached"
            if err < best - 1e-3:
                best, stalled = err, 0
            else:
                stalled += 1
            if stalled >= STOW_IDLE_STEPS:
                return "stalled"
            self.step(self._act(q0 + dq * min(1.0, (k + 1) / n), not self.gripper_open))
        return "cap"

    def reach_at(self, pos, euler=None, base=None) -> dict:
        """check_reach: inverse-kinematics test on the Panda model, without physics or obstacles."""
        rw = R.from_euler("xyz", euler) if euler is not None else self.eef_rot()
        pw = np.asarray(pos, float)
        names = [n for n, _, _ in (self.robot_spec or {}).get("joints") or []] or [f"joint {i + 1}" for i in range(7)]
        home = np.asarray(
            ((self.robot_spec or {}).get("poses") or {}).get("home", {}).get("joints", self.arm_joints()), float
        )
        lim = self.arm_range + np.array([JOINT_LIMIT_MARGIN, -JOINT_LIMIT_MARGIN])
        pb, rb = self._hand_to_bl(pw, rw)
        ok, q, ep, er = panda_kin.reach(
            pb,
            rb,
            [self.arm_joints(), home],
            lim,
            MOVE_POS_TOL,
            MOVE_ROT_TOL,
            REACH_ITERS,
            REACH_STEP_RAD,
            REACH_DAMP,
            self.T_base,
            self.T_tool,
        )
        out = {
            "base": None,
            "given_base": False,
            "target_now": [round(float(x), 4) for x in pw],
            "target_rpy_deg": rw.as_euler("xyz", degrees=True).round(1).tolist(),
            "reachable": bool(ok),
            "joints_deg": np.degrees(q).round(1).tolist(),
            "pos_err_m": round(ep, 4),
            "rot_err_deg": round(er, 2),
        }
        if not ok:
            lo, hi = lim.T
            at = [names[i] for i in range(7) if q[i] <= lo[i] + 1e-6 or q[i] >= hi[i] - 1e-6]
            out.update(
                {
                    "why": "too close" if q[3] <= lo[3] + 1e-6 else "too far" if q[3] >= hi[3] - 1e-6 else "limits",
                    "limits": at,
                    "shift": None,
                }
            )
        return out

    def _policy(self):
        if self.policy_client is None:
            try:
                self.policy_client = OpenPIClient(*self.policy_addr)
                log.info("connected to the openpi server at %s:%d (%s)", *self.policy_addr, self.policy_client.metadata)
            except Exception as e:
                log.warning("openpi server not reachable: %s", e)
                return None
        return self.policy_client

    def _policy_images(self):
        """The two camera images as the policy receives them."""
        from openpi_client import image_tools

        res = int(self.policy_spec["resolution"])
        im = self.obs["image_obs"]
        return {
            view: image_tools.resize_with_pad(np.ascontiguousarray(_np(im[cam])[..., :3].astype(np.uint8)), res, res)
            for view, cam in CAMS.items()
        }

    def _policy_mark(self):
        return {
            "pos": self.eef_pos().copy(),
            "rot": self.eef_rot(),
            "open": self.gripper_open,
            "width": self.finger_width(),
        }

    @staticmethod
    def _moved(m0, m1, pos_tol=0.01, ang_tol=np.deg2rad(2.0), width_tol=GRIP_EVENT_M):
        return bool(
            np.linalg.norm(m1["pos"] - m0["pos"]) >= pos_tol
            or (m1["rot"] * m0["rot"].inv()).magnitude() >= ang_tol
            or m0["open"] != m1["open"]
            or abs(m1["width"] - m0["width"]) >= width_tol
        )

    def policy_run(self, instruction: str, steps: int | None = None, protocol: bool = False):
        """Run the policy for up to `steps` simulator steps, one query per executed chunk, stopping early when motion stagnates."""
        from plami.policy import backends

        sp = self.policy_spec
        chunk = int(sp["chunk"])
        horizon = int(sp.get("horizon", chunk))
        idle_chunks = int(sp.get("idle_chunks", IDLE_CHUNKS))
        text = (
            backends.normalize_instruction(instruction)
            if sp.get("normalize", False)
            else " ".join(str(instruction).split())
        )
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
            log.warning("openpi server not reachable; run_policy reports unavailable")
            return self.last_policy
        if self.policy_cur[0] != text:
            self.policy_cur = [text, 0]
        self.policy_calls += 1
        k = self.policy_calls
        zf = zipfile.ZipFile(os.path.join(self.policy_dir, f"call{k:04d}.zip"), "w", zipfile.ZIP_STORED)

        def observe(i):
            imgs = self._policy_images()
            im = self.obs["image_obs"]
            for view, cam in CAMS.items():
                small = self._fit(np.ascontiguousarray(_np(im[cam])[..., :3].astype(np.uint8)), self.size // 2)[0]
                zf.writestr(
                    f"step{i:04d}_{view}.jpg",
                    cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(),
                )
            return imgs

        marks = [self._policy_mark()]
        applied = []
        n = 0
        t0 = time.time()
        infer_s = []
        still, stop = 0, None
        acts = None
        try:
            while n < steps and not self.episode_over:
                if n % chunk == 0:
                    imgs = observe(n)
                    req = {POLICY_KEYS[v]: imgs[v] for v in CAMS}
                    req["observation/joint_position"] = self.arm_joints().astype(np.float32)
                    req["observation/gripper_position"] = np.array(
                        [min(1.0, max(0.0, self.finger_q() / Q_CLOSED))], np.float32
                    )
                    req["prompt"] = text
                    t1 = time.time()
                    try:
                        acts = self.policy_client.infer(req)
                    except Exception as e:
                        log.error("policy query failed at step %d: %s", n, e)
                        self.policy_client.close()
                        self.policy_client = None
                        stop = "error"
                        break
                    infer_s.append(time.time() - t1)
                    acts = np.asarray(acts, np.float32).reshape(-1, 8)[:horizon]
                a = acts[n % chunk]
                self._render_on = (chunk - 1 - n % chunk) < RENDER_WARM or (steps - 1 - n) < RENDER_WARM
                self.step(self._act(a[:7], bool(a[7] > 0.5)))
                n += 1
                applied.append(a)
                if n % chunk == 0:
                    marks.append(self._policy_mark())
                    still = 0 if self._moved(marks[-2], marks[-1]) else still + 1
                    if still >= idle_chunks and not protocol:
                        stop = "idle"
                        break
                if protocol and self.first_success is not None:
                    stop = "success"
                    break
            if not self.episode_over:
                self._fresh_frames()
                observe(n)
        finally:
            self._render_on = False
            buf = io.BytesIO()
            np.save(buf, np.array(applied, np.float32))
            zf.writestr("actions.npy", buf.getvalue())
            zf.close()
        moving = self._moved(marks[-2], marks[-1]) if len(marks) >= 2 else False
        if stop is None:
            stop = "ended" if self.episode_over else ("horizon" if protocol else "budget")
        settle = 0
        if applied:
            self.gripper_open = not bool(applied[-1][7] > 0.5)
            if not protocol and not self.episode_over:
                settle = self._settle_gripper()
        self.policy_cur[1] += n
        self.last_policy = {
            "call": k,
            "instruction": text,
            "requested": steps,
            "steps_given": given,
            "steps_run": n,
            "total_for_instruction": self.policy_cur[1],
            "continued": False,
            "moving": moving,
            "stop": stop,
            "events": [],
            "arm": None,
            "queries": len(infer_s),
            "infer_s": round(float(np.sum(infer_s)), 2),
            "wall_s": round(time.time() - t0, 2),
            "settle_steps": settle,
            "rendered_steps": self._rendered_steps,
            "gripper_open": bool(self.gripper_open),
            "finger_width": round(self.finger_width(), 4),
            "episode_over": self.episode_over,
        }
        log.info(
            "policy call %d %r: %d/%d steps, stop %s, %d queries, %.1f s (cumulative: env.step %.1f s, our per-step work %.1f s over %d steps)",
            k,
            text,
            n,
            steps,
            stop,
            len(infer_s),
            time.time() - t0,
            self._t_env,
            self._t_extra,
            self.num_step,
        )
        return self.last_policy

    def policy_grid(self, columns=policy_grid.COLUMNS):
        lp = self.last_policy or {}
        if not lp.get("steps_run"):
            return {
                "error": "no policy call has run any steps yet" if not lp else "the last run_policy call ran no steps"
            }
        if not policy_grid.MIN_COLUMNS <= columns <= policy_grid.MAX_COLUMNS:
            return {"error": f"columns must be {policy_grid.MIN_COLUMNS} to {policy_grid.MAX_COLUMNS}"}
        jpg, cols = policy_grid.render(
            os.path.join(self.policy_dir, f"call{lp['call']:04d}.zip"), lp.get("events") or [], columns, rows=list(CAMS)
        )
        with open(os.path.join(self.screenshots_dir, f"seq{self.update_seq:04d}_check_policy.jpg"), "wb") as f:
            f.write(jpg)
        return {"image": __import__("base64").b64encode(jpg).decode(), "call": lp["call"], "columns": cols}

    def apply(self, cmd: dict):
        super().apply(cmd)
        self._cache = {"robot": self.robot_json(), "env": self.env_json()}

    def end(self, by: str):
        from plami.sim.robolab.end_check import check_terms

        self.episode_over, self.ended_by = True, by
        try:
            final, end_check = check_terms(self, bool(self.final_success))
        except Exception:
            log.exception("end check not recorded")
            final, end_check = bool(self.final_success), None
        verdict = {
            "task": self.task,
            "seed": self.seed,
            "split": None,
            "bench": "robovolo",
            "views": dict(CAMS),
            "success": self.first_success is not None,
            "first_success_step": self.first_success,
            "steps_used": self.num_step,
            "task_horizon": self.horizon,
            "step_budget": self.step_budget,
            "ended_by": by,
            "final_success": final,
            "end_check": end_check,
            "stage": self.stage,
            "language": self.language,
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
        log.info(
            "episode over (%s): success=%s final=%s stage=%s steps=%d",
            by,
            self.first_success is not None,
            final,
            (self.stage or {}).get("score"),
            self.num_step,
        )


def serve_main_thread(ep: RobolabEpisode, base_port: int):
    """The HTTP and command sockets of the RoboCasa server, with the dispatcher in the main thread."""
    import urllib.parse
    from websockets.asyncio.server import serve as ws_serve
    from websockets.http11 import Response
    from websockets.datastructures import Headers

    cmds: queue.Queue = queue.Queue()

    def body(payload: dict):
        data = json.dumps(payload).encode()
        return Response(
            200, "OK", Headers([("Content-Type", "application/json"), ("Content-Length", str(len(data)))]), data
        )

    def process_request(connection, request):
        path, _, query = request.path.partition("?")
        q = dict(urllib.parse.parse_qsl(query))
        try:
            if path == "/env.json":
                return body({**ep._cache["env"], "sim_steps_used": ep.num_step, "episode_over": ep.episode_over})
            if path == "/robot.json":
                return body(ep._cache["robot"])
            if path == "/rgbd.json":
                return body(ep.rgbd)
            if path == "/point.json":
                return body(
                    ep.point_at(
                        q.get("view", ""),
                        float(q.get("u", "nan")),
                        float(q.get("v", "nan")),
                        int(q["frame_id"]) if q.get("frame_id") not in (None, "", "None") else None,
                        int(q.get("win", 5)),
                    )
                )
            if path == "/region.json":
                return body(
                    ep.region_at(
                        q.get("view", ""),
                        [float(x) for x in q.get("box", "").split(",")],
                        int(q.get("cells", 8)),
                        int(q["frame_id"]) if q.get("frame_id") not in (None, "", "None") else None,
                    )
                )
            if path == "/reach.json":
                eul = (
                    [np.radians(float(q[k])) for k in ("roll", "pitch", "yaw")]
                    if all(q.get(k) not in (None, "") for k in ("roll", "pitch", "yaw"))
                    else None
                )
                if eul is None and any(q.get(k) not in (None, "") for k in ("roll", "pitch", "yaw")):
                    cur = np.degrees(np.asarray(ep._cache["robot"]["arms"]["robot0"]["euler"]))
                    eul = [np.radians(float(q.get(k) or cur[i])) for i, k in enumerate(("roll", "pitch", "yaw"))]
                return body(ep.reach_at([float(q["x"]), float(q["y"]), float(q["z"])], eul, None))
            if path == "/policy_grid.json":
                return body(ep.policy_grid(int(q.get("columns") or policy_grid.COLUMNS)))
        except Exception as e:
            return body({"error": f"{type(e).__name__}: {e}"})
        return Response(404, "Not Found", Headers(), b"")

    async def on_cmd(ws):
        async for msg in ws:
            for cmd in json.loads(msg):
                cmds.put(cmd)

    async def sockets():
        async with (
            ws_serve(lambda ws: asyncio.sleep(0), "localhost", base_port + 1, process_request=process_request),
            ws_serve(on_cmd, "localhost", base_port + 2),
        ):
            log.info("serving http on %d, commands on %d", base_port + 1, base_port + 2)
            while True:
                await asyncio.sleep(0.5)

    threading.Thread(target=lambda: asyncio.run(sockets()), daemon=True).start()
    busy = {"since": None, "step": 0}

    def watchdog():
        """WATCHDOG_S without a simulator step during a command."""
        import faulthandler

        while True:
            time.sleep(5.0)
            t0 = busy["since"]
            if t0 is None:
                continue
            if ep.num_step != busy["step"]:
                busy["step"], busy["since"] = ep.num_step, time.time()
                continue
            if time.time() - t0 > WATCHDOG_S:
                log.error(
                    "WATCHDOG: no simulator step for %d s during a command (step %d): the simulator is hung; thread stacks follow, exiting",
                    WATCHDOG_S,
                    ep.num_step,
                )
                for h in log.handlers + logging.getLogger().handlers:
                    h.flush()
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                sys.stderr.flush()
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    while not ep.episode_over:
        try:
            cmd = cmds.get(timeout=0.5)
        except queue.Empty:
            continue
        busy["step"], busy["since"] = ep.num_step, time.time()
        try:
            ep.apply(cmd)
        finally:
            busy["since"] = None
    time.sleep(2.0)


def main():
    import cv2 as _cv2  # noqa: F401  (RoboLab: cv2 must be imported before isaaclab)

    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--base-port", type=int, default=int(os.environ.get("PLAMI_BASE_PORT", 8100)))
    p.add_argument(
        "--size",
        type=int,
        default=448,
        help="native frame height: the 1280x720 cameras scaled to it in their own aspect (2 x OBS_SIZE)",
    )
    p.add_argument("--step-budget", type=int, default=None, help="simulation-step cap; default none")
    p.add_argument(
        "--policy",
        default=None,
        help="host:port of the openpi websocket server; enables the policy command (run_policy tool)",
    )
    p.add_argument("--policy-name", default="pi05_droid", help="policy spec in plami/policy/backends.py")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    a.headless = True
    a.enable_cameras = True
    import faulthandler

    faulthandler.enable()
    a.kit_args = " ".join(
        x
        for x in (
            getattr(a, "kit_args", None) or "",
            "--/crashreporter/enabled=false --/exts/omni.kit.telemetry/skipDeferredStartup=true",
        )
        if x
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = AppLauncher(a).app
    import robolab.constants  # noqa: F401  (the task registry's paths)

    rc = 0
    try:
        ep = RobolabEpisode(
            a.task, a.seed, a.out, a.size, a.step_budget, a.policy, a.policy_name, device=getattr(a, "device", "cuda:0")
        )
        serve_main_thread(ep, a.base_port)
        try:
            ep.env.close()
        except Exception:
            log.exception("env close")
    except BaseException as e:
        log.exception("env server failed: %s: %s", type(e).__name__, e)
        rc = 1
    finally:
        app.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
