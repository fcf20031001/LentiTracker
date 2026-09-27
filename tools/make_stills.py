"""Extract stills from the two delivered overlays and build a side-by-side.

    python tools/make_stills.py

Writes out224_clip_frame30.png, out512_clip_frame30.png and
out224_vs_512_frame30.png (224 left, 512 right) next to the run outputs.
"""
from pathlib import Path

import cv2
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME = 30


def grab(video: Path, idx: int):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, max(0, n - 1)))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {video} (n={n})")
    return fr, n


a, na = grab(ROOT / "out224_clip" / "overlay.mp4", FRAME)
b, nb = grab(ROOT / "out512_clip" / "overlay.mp4", FRAME)
cv2.imwrite(str(ROOT / "out224_clip_frame30.png"), a)
cv2.imwrite(str(ROOT / "out512_clip_frame30.png"), b)

h = min(a.shape[0], b.shape[0])
w = min(a.shape[1], b.shape[1])
a, b = a[:h, :w], b[:h, :w]
bar = np.full((34, w * 2 + 8, 3), 255, np.uint8)
labels = []
for res in (224, 512):
    s = json.loads((ROOT / f"out{res}_clip" / "summary.json").read_text())
    labels.append(f"res={res}  end2end {s['end2end_ms']}  = {s['fps_end2end_P50']} FPS")
for txt, x in ((labels[0], 8), (labels[1], w + 16)):
    cv2.putText(bar, txt, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
side = np.vstack([bar, np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b])])
cv2.imwrite(str(ROOT / "out224_vs_512_frame30.png"), side)

print(f"out224_clip/overlay.mp4 frames={na}")
print(f"out512_clip/overlay.mp4 frames={nb}")
print(f"wrote out224_clip_frame30.png, out512_clip_frame30.png, "
      f"out224_vs_512_frame30.png  (side-by-side {side.shape[1]}x{side.shape[0]})")
