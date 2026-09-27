"""Can a fast (downscaled) detector be re-calibrated to the teacher's crop?

tools/detect_cost.py showed that detecting on a 0.5x copy (194 ms) instead of the
native 2200x3208 frame (958 ms) inflates the crop side by ~18% -- far outside the
0.90-1.00 box jitter the student was trained with.  get_bbox takes
max(half_width, half_height) over the 68 landmarks, so a single sloppy landmark
moves the whole box.

This script asks the only question that matters: is there a bb_scale that makes
the downscaled-detector crop match the teacher's own delivered crop again?
The metric is NCC against demo/teacher_input_000NN.png, the exact PNGs the
student trained on.

    python tools/detect_scale_calib.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import FanDetector, crop_image, get_bbox, squarefiy   # noqa: E402

DEMO = ROOT / "demo"
DET_SCALES = [1.0, 0.5]
BB = [2.40, 2.20, 2.00, 1.90, 1.80, 1.70, 1.60]

det = FanDetector("cuda:0")
frames, refs = [], []
for i in range(5):
    f = cv2.imread(str(DEMO / "tracked" / f"{i:05d}.png"))
    t = cv2.imread(str(DEMO / f"teacher_input_{i:05d}.png"))
    if f is not None and t is not None:
        frames.append(f)
        refs.append(t)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


for s in DET_SCALES:
    # landmarks once per frame at this detect scale, mapped back to source pixels
    lms = []
    for f in frames:
        img = f if s == 1.0 else cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)),
                                            interpolation=cv2.INTER_AREA)
        lm = det.landmarks(img)
        lms.append(lm / s)
    box0 = get_bbox(frames[0], lms[0], 2.40)
    hx = (lms[0][:, 0].max() - lms[0][:, 0].min()) / 2.0
    hy = (lms[0][:, 1].max() - lms[0][:, 1].min()) / 2.0
    print(f"\n=== detect scale {s:.2f}   half-spans (x={hx:.0f}, y={hy:.0f})  "
          f"box side@2.40 = {box0[3] - box0[2]}")
    print(f"{'bb_scale':>9s} {'mean NCC':>9s} {'worst':>8s}")
    best = None
    for bb in BB:
        box = get_bbox(frames[0], lms[0], bb)     # frozen on frame 0, like the teacher
        nc = []
        for f, r in zip(frames, refs):
            mine = squarefiy(crop_image(f, box[0], box[2], box[1], box[3]), 512)
            nc.append(ncc(gray(mine), gray(r)))
        m = float(np.mean(nc))
        flag = ""
        if best is None or m > best[1]:
            best = (bb, m)
            flag = ""
        print(f"{bb:9.2f} {m:9.4f} {min(nc):8.4f}{flag}")
    print(f"--> best: bb_scale={best[0]:.2f}  mean NCC={best[1]:.4f}")

print("\nNCC 1.000 = pixel-identical to what the student trained on.")
