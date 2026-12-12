"""Learned policies usable through run_policy: one spec per policy, each served by its own process."""

from __future__ import annotations

import numpy as np

XR1_CAMERAS = {
    "video.robot0_agentview_left": "robot0_agentview_left",
    "video.robot0_agentview_right": "robot0_agentview_right",
    "video.robot0_eye_in_hand": "robot0_eye_in_hand",
}

SPECS = {
    "xr1": {
        "name": "xr1",
        "model": "XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365",
        "chunk": 16,
        "max_steps": 448,
        "rate": 20,
        "base": True,
        "examples": [
            "open the right drawer",
            "turn on the sink faucet",
            "press the start button on the microwave",
            "pick the mug from the counter and place it in the cabinet",
            "navigate to the sink",
        ],
        "history": 4,
        "interval": 2,
        "crop": 0.95,
        "resolution": 256,
        "replan": 16,
        "cameras": XR1_CAMERAS,
        "port": 10086,
    },
    "rldx1": {
        "name": "rldx1",
        "model": "RLWRLD/RLDX-1-FT-RC365",
        "chunk": 16,
        "max_steps": 448,
        "rate": 20,
        "base": True,
        "examples": [
            "open the right drawer",
            "turn on the sink faucet",
            "press the start button on the microwave",
            "pick the mug from the counter and place it in the cabinet",
            "navigate to the sink",
        ],
        "history": 4,
        "interval": 2,
        "replan": 8,
        "crop": 1.0,
        "resolution": 256,
        "cameras": XR1_CAMERAS,
        "state": "quat",
        "port": 10086,
    },
    "gr00t15": {
        "name": "gr00t15",
        "model": "robocasa/robocasa365_checkpoints:gr00t_n1-5/multitask_learning/checkpoint-120000",
        "chunk": 16,
        "max_steps": 448,
        "rate": 20,
        "base": True,
        "examples": [
            "open the right drawer",
            "turn on the sink faucet",
            "press the start button on the microwave",
            "pick the mug from the counter and place it in the cabinet",
            "navigate to the sink",
        ],
        "history": 1,
        "interval": 1,
        "replan": 16,
        "crop": 1.0,
        "resolution": 256,
        "cameras": XR1_CAMERAS,
        "state": "quat",
        "port": 10086,
    },
    "pi05_rc365": {
        "name": "pi05_rc365",
        "model": "robocasa/robocasa365_checkpoints:pi05_pretrain_human300/multitask_learning/75000",
        "chunk": 16,
        "max_steps": 448,
        "rate": 20,
        "base": True,
        "examples": [
            "open the right drawer",
            "turn on the sink faucet",
            "press the start button on the microwave",
            "pick the mug from the counter and place it in the cabinet",
            "navigate to the sink",
        ],
        "history": 1,
        "interval": 1,
        "replan": 5,
        "crop": 1.0,
        "resolution": 256,
        "cameras": XR1_CAMERAS,
        "state": "quat",
        "port": 10086,
    },
    "pi05_droid": {
        "name": "pi05_droid",
        "model": "openpi:pi05_droid_jointpos",
        "chunk": 8,
        "horizon": 15,
        "max_steps": 448,
        "rate": 15,
        "base": False,
        "examples": [
            "put the lemon in the bowl",
            "pick up the red block and place it on the table",
            "move the can to the left of the bowl",
            "put the banana in the bin",
        ],
        "cameras": {"exterior": "agentview", "wrist": "wrist"},
        "resolution": 224,
        "normalize": False,
        "idle_chunks": 4,
        "port": 8000,
    },
}


def spec(name: str) -> dict:
    """The policy's spec."""
    if name not in SPECS:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(SPECS)}")
    return dict(SPECS[name])


def normalize_instruction(s: str) -> str:
    """Capitalise the instruction and end it with a period, as in the policy's training sentences."""
    s = " ".join(str(s).split())
    if not s:
        return s
    s = s[0].upper() + s[1:]
    return s if s[-1] in ".!?" else s + "."


def quat_xyzw_to_axis_angle(q):
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.zeros(3, np.float32)
    q = q / n
    if q[3] < 0:
        q = -q
    xyz = q[:3]
    sin_half = np.linalg.norm(xyz)
    if sin_half < 1e-12:
        return np.zeros(3, np.float32)
    angle = 2.0 * np.arctan2(sin_half, np.clip(q[3], -1.0, 1.0))
    return (xyz / sin_half * angle).astype(np.float32)


def robocasa_state(obs) -> np.ndarray:
    """14-D policy state from robosuite's raw observation dict."""
    s = np.concatenate(
        [
            np.asarray(obs["robot0_base_to_eef_pos"], np.float32).reshape(-1),
            quat_xyzw_to_axis_angle(obs["robot0_base_to_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"], np.float32).reshape(-1),
            np.asarray(obs["robot0_base_pos"], np.float32).reshape(-1),
            quat_xyzw_to_axis_angle(obs["robot0_base_quat"]),
        ]
    ).astype(np.float32)
    assert s.shape == (14,), s.shape
    return s


def robocasa_state_quat(obs) -> np.ndarray:
    """16-D policy state (quaternion form) from robosuite's raw observation dict."""
    s = np.concatenate(
        [
            np.asarray(obs[k], np.float32).reshape(-1)
            for k in (
                "robot0_base_to_eef_pos",
                "robot0_base_to_eef_quat",
                "robot0_gripper_qpos",
                "robot0_base_pos",
                "robot0_base_quat",
            )
        ]
    )
    assert s.shape == (16,), s.shape
    return s


def robocasa_unmap_action(a: np.ndarray) -> dict:
    """12-D policy action -> per-part simulator action."""
    a = np.asarray(a, np.float32).reshape(-1)
    assert a.shape == (12,), a.shape
    return {
        "right": a[0:6],
        "right_gripper": [-1.0 if a[6] < 0.5 else 1.0],
        "base": a[7:10],
        "torso": a[10:11],
        "base_mode": -1.0 if a[11] < 0.5 else 1.0,
    }


def sample_history(items, length):
    """Last `length` items, padded with the first one when fewer exist."""
    items = list(items)
    idx = [max(0, len(items) - 1 - (length - 1 - i)) for i in range(length)]
    return np.ascontiguousarray(np.stack([items[i] for i in idx], axis=0))
