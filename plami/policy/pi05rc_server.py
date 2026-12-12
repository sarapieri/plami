"""Inference server for pi0.5 on RoboCasa365, behind the socket protocol of policy/client.py."""

import argparse, collections, socket, sys, threading, time, types

import numpy as np

from plami.policy.xr1_server import handle

CAMERA_KEYS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
THEIR_STATE = np.r_[0:3, 3:7, 9:12, 12:16, 7:9]
RESIZE = 224


def _stub_robocasa():
    """Stand-ins for the robocasa names the training config imports; not used to serve."""

    class _Any:
        def __init__(self, *a, **k):
            pass

    def module(name, **attrs):
        def getattr_(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return _Any

        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        m.__getattr__ = getattr_
        sys.modules[name] = m
        return m

    module("robocasa")
    module("robocasa.utils")
    module("robocasa.utils.groot_utils")
    module("robocasa.macros", DATASET_BASE_PATH="")
    module(
        "robocasa.utils.dataset_registry",
        DATASET_SOUP_REGISTRY=collections.defaultdict(list),
        get_ds_meta=lambda **k: None,
    )
    module("robocasa.utils.groot_utils.groot_dataset", LE_ROBOT_MODALITY_FILE="")
    module("robocasa.utils.groot_utils.embodiment_tags")
    import openpi.groot_utils

    openpi.groot_utils.groot_openpi_dataset = module("openpi.groot_utils.groot_openpi_dataset")


class PI05:
    def __init__(self, model_path):
        _stub_robocasa()
        from openpi.policies import policy_config
        from openpi.training import config as _config
        from openpi_client import image_tools

        t0 = time.time()
        self.image_tools = image_tools
        self.policy = policy_config.create_trained_policy(_config.get_config("pi05_pretrain_human300"), model_path)
        self.lock = threading.Lock()
        print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

    def _img(self, frames):
        return self.image_tools.convert_to_uint8(
            self.image_tools.resize_with_pad(np.asarray(frames, np.uint8)[-1], RESIZE, RESIZE)
        )

    def infer(self, images, state, instruction, crop_ratio=None, num_steps=None):
        s = np.asarray(state, np.float64)[-1]
        assert s.shape == (16,), s.shape
        element = {
            "observation/image": self._img(images["video.robot0_agentview_left"]),
            "observation/wrist_image": self._img(images["video.robot0_eye_in_hand"]),
            "observation/right_image": self._img(images["video.robot0_agentview_right"]),
            "observation/state": s[THEIR_STATE],
            "prompt": str(instruction),
        }
        with self.lock:
            out = self.policy.infer(element)
        return np.asarray(out["actions"], np.float32)


def main():
    import logging

    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=10086)
    a = p.parse_args()
    policy = PI05(a.model)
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
        print(f"pi0.5 server ready on {a.host}:{a.port}", flush=True)
        while True:
            conn, addr = s.accept()
            threading.Thread(target=handle, args=(conn, addr, policy), daemon=True).start()


if __name__ == "__main__":
    main()
