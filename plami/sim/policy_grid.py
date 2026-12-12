"""The check_policy image: a grid of labelled moments of the last policy call, one row per camera."""

import re
import zipfile

import cv2
import numpy as np

COLUMNS = 8
MIN_COLUMNS, MAX_COLUMNS = 6, 12
ROWS = ("agentview_left", "agentview_right", "eye_in_hand")
BAND = 24
_NAME = re.compile(r"step(\d+)_(?:robot0_)?(\w+)\.jpg$")


def pick_steps(recorded, events, n=COLUMNS):
    """[(step, label)] in time order."""
    rec = sorted(set(recorded))
    if not rec:
        return []
    near = lambda s: min(rec, key=lambda r: (abs(r - s), r))
    labels = {rec[0]: "", rec[-1]: ""}
    for e in sorted(events, key=lambda e: e["step"])[-(n - 2) :] if n > 2 else []:
        s = near(e["step"])
        labels[s] = "/".join(x for x in (labels.get(s), e["event"]) if x)
    free = n - len(labels)
    chosen = sorted(labels)
    gaps = list(zip(chosen, chosen[1:]))
    total = rec[-1] - rec[0]
    if free > 0 and total > 0:
        share = [free * (b - a) / total for a, b in gaps]
        k = [int(x) for x in share]
        for i in sorted(range(len(gaps)), key=lambda i: share[i] - k[i], reverse=True)[: free - sum(k)]:
            k[i] += 1
        for (a, b), m in zip(gaps, k):
            for j in range(1, m + 1):
                s = near(a + (b - a) * j / (m + 1))
                if s not in labels:
                    labels[s] = ""
    return sorted(labels.items())


def render(zip_path, events, n=COLUMNS, rows=None):
    """The grid as JPEG bytes, and its columns [(step, label)]."""
    with zipfile.ZipFile(zip_path) as zf:
        frames = {}
        for name in zf.namelist():
            m = _NAME.search(name)
            if m:
                frames[(int(m.group(1)), m.group(2))] = name
        cols = pick_steps([s for s, _ in frames], events, n)
        if rows is None:
            rows = (
                ROWS
                if all(any(c == r for _, c in frames) for r in ROWS)
                else list(dict.fromkeys(c for _, c in sorted(frames)))
            )
        if not cols:
            raise ValueError("the call recorded no frames")
        tiles = {}
        for (s, cam), name in frames.items():
            if any(s == c for c, _ in cols):
                tiles[(s, cam)] = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
    th, tw = next(iter(tiles.values())).shape[:2] if tiles else (256, 256)
    grid = np.full((BAND + th * len(rows), tw * len(cols), 3), 128, np.uint8)
    for j, (s, label) in enumerate(cols):
        x = j * tw
        grid[:BAND, x : x + tw] = 30
        cv2.putText(
            grid,
            f"step {s}" + (f"  {label}" if label else ""),
            (x + 6, BAND - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        for i, cam in enumerate(rows):
            t = tiles.get((s, cam))
            if t is not None:
                grid[BAND + i * th : BAND + (i + 1) * th, x : x + tw] = (
                    cv2.resize(t, (tw, th)) if t.shape[:2] != (th, tw) else t
                )
        if j:
            grid[:, x] = 255
    return cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), cols
