"""Client for the policy servers (length-prefixed pickle over TCP)."""

import pickle, socket, struct, time

import numpy as np


class PolicyClient:
    def __init__(self, host="localhost", port=10086, timeout=60, retries=600):
        for i in range(retries):
            try:
                self.sock = socket.create_connection((host, port), timeout=timeout)
                break
            except OSError:
                if i == retries - 1:
                    raise
                time.sleep(2)

    def _recv(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("policy server closed the connection")
            buf += chunk
        return buf

    def infer(self, images: dict, state: np.ndarray, instruction: str, crop_ratio=0.95, num_steps=5) -> np.ndarray:
        payload = pickle.dumps(
            {
                "images": images,
                "state": np.asarray(state, np.float32),
                "instruction": instruction,
                "crop_ratio": crop_ratio,
                "num_steps": num_steps,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        self.sock.sendall(struct.pack(">I", len(payload)) + payload)
        resp = pickle.loads(self._recv(struct.unpack(">I", self._recv(4))[0]))
        if "error" in resp:
            raise RuntimeError("policy server: " + resp["error"])
        return resp["actions"]

    def close(self):
        self.sock.close()
