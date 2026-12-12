"""Inference server for GR00T N1.5 on RoboCasa365, behind the socket protocol of policy/client.py."""

import argparse, socket, threading, time

import numpy as np
import torch

from plami.policy.xr1_server import handle

CAMERA_KEYS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
STATE_KEYS = (
    ("end_effector_position_relative", 3),
    ("end_effector_rotation_relative", 4),
    ("gripper_qpos", 2),
    ("base_position", 3),
    ("base_rotation", 4),
)
ACTION_KEYS = (
    ("end_effector_position", 3),
    ("end_effector_rotation", 3),
    ("gripper_close", 1),
    ("base_motion", 4),
    ("control_mode", 1),
)
LANG_KEY = "annotation.human.task_description"


class GR00T:
    def __init__(self, model_path, seed):
        import sys

        sys.modules.setdefault("deepspeed", None)
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy

        t0 = time.time()
        torch.manual_seed(seed)
        dc = DATA_CONFIG_MAP["panda_omron"]
        self.policy = Gr00tPolicy(
            model_path=model_path,
            modality_config=dc.modality_config(),
            modality_transform=dc.transform(),
            embodiment_tag="new_embodiment",
            denoising_steps=4,
        )
        self.lock = threading.Lock()
        print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

    def infer(self, images, state, instruction, crop_ratio=None, num_steps=None):
        obs = {k: np.ascontiguousarray(np.asarray(images[k], np.uint8)[None, -1:]) for k in CAMERA_KEYS}
        s = np.asarray(state, np.float64)[None, -1:]
        i = 0
        for key, d in STATE_KEYS:
            obs["state." + key] = np.ascontiguousarray(s[..., i : i + d])
            i += d
        assert i == s.shape[-1], f"state has {s.shape[-1]} values, the policy reads {i}"
        obs[LANG_KEY] = (str(instruction),)
        with self.lock, torch.no_grad():
            act = self.policy.get_action(obs)
        return np.concatenate(
            [np.asarray(act["action." + k], np.float32)[0].reshape(-1, d) for k, d in ACTION_KEYS], axis=-1
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=10086)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    policy = GR00T(a.model, a.seed)
    quat = np.array([0, 0, 0, 1], np.float32)
    blank_state = np.concatenate([np.zeros(3), quat, np.zeros(2), np.zeros(3), quat]).astype(np.float32)[None]
    blank = {k: np.zeros((1, 256, 256, 3), np.uint8) for k in CAMERA_KEYS}
    t0 = time.time()
    out = policy.infer(blank, blank_state, "Open the drawer.")
    print(f"warm-up inference {time.time() - t0:.2f} s, actions {out.shape}", flush=True)
    t0 = time.time()
    policy.infer(blank, blank_state, "Open the drawer.")
    print(f"second inference {time.time() - t0:.2f} s", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((a.host, a.port))
        s.listen(16)
        print(f"GR00T server ready on {a.host}:{a.port}", flush=True)
        while True:
            conn, addr = s.accept()
            threading.Thread(target=handle, args=(conn, addr, policy), daemon=True).start()


if __name__ == "__main__":
    main()
