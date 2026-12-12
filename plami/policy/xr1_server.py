"""Inference server for Xiaomi-Robotics-1 (RoboCasa365 checkpoint), one process on one GPU."""

import argparse, pickle, socket, struct, threading, time, traceback

import numpy as np
import torch
from PIL import Image

CAMERA_KEYS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
STATE_DIM, ACTION_DIM, ROBOT_TYPE = 60, 12, "robocasa365"


def center_crop(image: np.ndarray, crop_ratio: float) -> Image.Image:
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if crop_ratio >= 1.0:
        return pil_image
    width, height = pil_image.size
    crop_width = max(1, int(width * crop_ratio))
    crop_height = max(1, int(height * crop_ratio))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    cropped = pil_image.crop((left, top, left + crop_width, top + crop_height))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    return cropped.resize((width, height), resampling)


def build_messages(videos, instruction):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Left camera: "},
                {"type": "video", "video": videos[CAMERA_KEYS[0]]},
                {"type": "text", "text": "\nRight camera: "},
                {"type": "video", "video": videos[CAMERA_KEYS[1]]},
                {"type": "text", "text": "\nWrist camera: "},
                {"type": "video", "video": videos[CAMERA_KEYS[2]]},
                {"type": "text", "text": f"\n\nGenerate robot actions for the task:\n{instruction} /no_cot"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
    ]


class XR1:
    def __init__(self, model_path, attn, seed):
        from transformers import AutoModel, AutoProcessor

        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.model = (
            AutoModel.from_pretrained(
                model_path, trust_remote_code=True, attn_implementation=attn, dtype=torch.bfloat16
            )
            .cuda()
            .to(torch.bfloat16)
        )  # needs a GPU build of PyTorch (CUDA or ROCm)
        self.model.eval()
        torch.manual_seed(seed)
        self.lock = threading.Lock()
        assert ROBOT_TYPE in self.processor.list_robot_types(), self.processor.list_robot_types()
        print(f"model loaded in {time.time() - t0:.0f} s, attn={attn}, device={self.model.device}", flush=True)

    def infer(self, images, state, instruction, crop_ratio=0.95, num_steps=5):
        state = np.asarray(state, dtype=np.float32)
        padded = np.zeros((1, state.shape[0], STATE_DIM), dtype=np.float32)
        padded[0, :, : state.shape[-1]] = state
        videos = {k: [center_crop(f, crop_ratio) for f in images[k]] for k in CAMERA_KEYS}
        inputs = self.processor.apply_chat_template(
            build_messages(videos, instruction),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            do_resize=False,
            state=padded,
            robot_type=ROBOT_TYPE,
        )
        data = {}
        for k, v in dict(inputs).items():
            if isinstance(v, torch.Tensor):
                data[k] = (
                    v.to(device=self.model.device, dtype=self.model.dtype)
                    if v.is_floating_point()
                    else v.to(device=self.model.device)
                )
        with self.lock, torch.no_grad():
            out = self.model(**data, num_steps=num_steps)
        actions = self.processor.decode_action(out.actions.cpu(), robot_type=ROBOT_TYPE)
        return actions[0, :, :ACTION_DIM].float().numpy().astype(np.float32)


def recv_all(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send_msg(conn, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack(">I", len(payload)) + payload)


def handle(conn, addr, policy):
    try:
        while True:
            head = recv_all(conn, 4)
            if not head:
                break
            req = pickle.loads(recv_all(conn, struct.unpack(">I", head)[0]))
            t0 = time.time()
            try:
                acts = policy.infer(
                    req["images"],
                    req["state"],
                    req["instruction"],
                    req.get("crop_ratio", 0.95),
                    req.get("num_steps", 5),
                )
                send_msg(conn, {"actions": acts, "infer_s": round(time.time() - t0, 3)})
            except Exception as e:
                traceback.print_exc()
                send_msg(conn, {"error": f"{type(e).__name__}: {e}"})
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=10086)
    # FlashAttention 2 requires an NVIDIA Ampere or newer GPU, or a ROCm build.
    p.add_argument("--attn", default="flash_attention_2")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    try:
        policy = XR1(a.model, a.attn, a.seed)
    except Exception:
        if a.attn == "flash_attention_2":
            traceback.print_exc()
            print("flash_attention_2 failed, falling back to sdpa", flush=True)
            policy = XR1(a.model, "sdpa", a.seed)
        else:
            raise
    blank = {k: np.zeros((4, 256, 256, 3), np.uint8) for k in CAMERA_KEYS}
    t0 = time.time()
    try:
        policy.infer(blank, np.zeros((4, 14), np.float32), "warm up")
    except RuntimeError as e:
        # Some container images (e.g. NVIDIA NGC PyTorch) lack the cuDNN kernels for 3D convolutions.
        if "unable to find an engine" not in str(e):
            raise
        torch.backends.cudnn.enabled = False
        print("no cuDNN kernel for a 3D convolution: running without cuDNN", flush=True)
        policy.infer(blank, np.zeros((4, 14), np.float32), "warm up")
    print(f"warm-up inference {time.time() - t0:.2f} s", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((a.host, a.port))
        s.listen(16)
        print(f"XR1 server ready on {a.host}:{a.port}", flush=True)
        while True:
            conn, addr = s.accept()
            threading.Thread(target=handle, args=(conn, addr, policy), daemon=True).start()


if __name__ == "__main__":
    main()
