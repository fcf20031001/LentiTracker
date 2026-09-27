"""Pick the bb_scale that reproduces the teacher's crop.

Why this exists
---------------
The student was trained on crops the teacher produced with
`get_bbox(landmarks, bb_scale=2.5)` (metrical-tracker).  On this laptop, feeding
the same raw frames through the same code gave crops whose *face* was
0.960x the teacher's (tools/check_crop_parity.py), i.e. our box came out
1.042x larger.  Box side is proportional to bb_scale, so the compensating value
is ~2.5 * 0.96 = 2.40.

Metric
------
The teacher froze the box on frame 0 and reused it for the whole sequence, so
we do the same (`--bbox first`).  For each candidate bb_scale we build the crop
and score NCC against demo/teacher_input_000NN.png (the exact PNG the student
was trained on).  NCC is insensitive to brightness/contrast and peaks exactly
when scale+position match, which is what the network sees.

    python tools/sweep_bbox_scale.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import FanDetector, crop_image, get_bbox, squarefiy   # noqa: E402

DEMO = ROOT / "demo"
CANDIDATES = [2.20, 2.25, 2.30, 2.35, 2.40, 2.45, 2.50, 2.55, 2.60]


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


det = FanDetector("cuda:0")

# landmarks are detected once per frame at the reference scale; only the box
# arithmetic depends on bb_scale, so this is cheap.
frames, lms, refs = [], [], []
for i in range(5):
    f = cv2.imread(str(DEMO / "tracked" / f"{i:05d}.png"))
    t = cv2.imread(str(DEMO / f"teacher_input_{i:05d}.png"))
    if f is None or t is None:
        continue
    frames.append(f)
    lms.append(det.landmarks(f))
    refs.append(t)
print(f"frames={len(frames)}")

lm0 = lms[0]
print(f"{'bb_scale':>9s}  {'mean NCC':>9s}  {'worst':>7s}  {'mean|diff|':>11s}")
best = None
for bb in CANDIDATES:
    box = get_bbox(frames[0], lm0, bb)          # frozen on frame 0, like the teacher
    nc, dfs = [], []
    for f, r in zip(frames, refs):
        mine = squarefiy(crop_image(f, box[0], box[2], box[1], box[3]), 512)
        nc.append(ncc(gray(mine), gray(r)))
        dfs.append(np.abs(mine.astype(np.int32) - r.astype(np.int32)).mean())
    m = float(np.mean(nc))
    print(f"{bb:9.2f}  {m:9.4f}  {min(nc):7.4f}  {np.mean(dfs):11.2f}")
    if best is None or m > best[1]:
        best = (bb, m)
print(f"\nbest bb_scale = {best[0]:.2f}   mean NCC = {best[1]:.4f}")
print(f"box at 2.50: {get_bbox(frames[0], lm0, 2.50).tolist()}")
print(f"box at {best[0]:.2f}: {get_bbox(frames[0], lm0, best[0]).tolist()}")
