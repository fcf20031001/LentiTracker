"""Why is one detection ~1 s, and what is the cheapest path to the same landmarks?

face_alignment returns an (N,68,2) array when SFD finds more than one candidate
face; FanDetector takes index 0, which is what the teacher's pipeline did too.
On a 2200x3208 NeRSemble frame SFD finds **7** candidates, so the 68-landmark net
runs 7 times per frame.  This script times the two stages separately and then
checks the cheap path.

    python tools/fan_stages.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import FanDetector, crop_image, get_bbox, squarefiy   # noqa: E402

DEMO = ROOT / "demo"
det = FanDetector("cuda:0")
fa = det.fa

frames, refs = [], []
for i in range(5):
    f = cv2.imread(str(DEMO / "tracked" / f"{i:05d}.png"))
    t = cv2.imread(str(DEMO / f"teacher_input_{i:05d}.png"))
    if f is not None and t is not None:
        frames.append(f)
        refs.append(t)

f0 = frames[0]
rgb0 = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)


def t_of(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - s) * 1e3)
    return float(np.median(ts))


# ---- stage 1: SFD box detection -------------------------------------------
def sfd():
    return fa.face_detector.detect_from_image(rgb0)


boxes = sfd()
ms_sfd = t_of(sfd)
print(f"SFD detect_from_image : {ms_sfd:7.1f} ms   ({len(boxes)} candidates)")

# ---- stage 2: 68-landmark net, N faces vs 1 face ---------------------------
out_auto = fa.get_landmarks_from_image(rgb0, return_bboxes=True)
lm_auto = np.asarray(out_auto[0], dtype=np.float64)
ms_auto = t_of(lambda: fa.get_landmarks_from_image(rgb0, return_bboxes=True))
print(f"full auto path        : {ms_auto:7.1f} ms   preds={lm_auto.shape}  "
      f"=> {lm_auto.shape[0]} x landmark net")

one = [boxes[0]]
out_one = fa.get_landmarks_from_image(rgb0, detected_faces=one)
lm_one = np.asarray(out_one[0] if not isinstance(out_one, tuple) else out_one[0], dtype=np.float64)
ms_one = t_of(lambda: fa.get_landmarks_from_image(rgb0, detected_faces=one))
print(f"1-box path (skip SFD) : {ms_one:7.1f} ms   preds={lm_one.shape}  "
      f"lm diff vs auto = {np.linalg.norm(lm_one[0] - lm_auto[0], axis=1).mean():.3f} px")

# proposal box = previous frame's get_bbox(2.40)
cb = get_bbox(f0, lm_auto[0], 2.40)
prop = [np.array([cb[0], cb[2], cb[1], cb[3]], dtype=np.float64)]
out_p = fa.get_landmarks_from_image(rgb0, detected_faces=prop)
lm_p = np.asarray(out_p[0] if not isinstance(out_p, tuple) else out_p[0], dtype=np.float64)
ms_p = t_of(lambda: fa.get_landmarks_from_image(rgb0, detected_faces=prop))
print(f"proposal-box path     : {ms_p:7.1f} ms   lm diff vs auto = "
      f"{np.linalg.norm(lm_p[0] - lm_auto[0], axis=1).mean():.3f} px")


# ---- does the cheap path still reproduce the teacher's crop? ---------------
def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


print("\n--- resulting crop vs the teacher's PNG (frame 0) ---")
for tag, lm in (("auto      ", lm_auto[0]), ("1-box     ", lm_one[0]), ("proposal  ", lm_p[0])):
    b = get_bbox(f0, lm, 2.40)
    mine = squarefiy(crop_image(f0, b[0], b[2], b[1], b[3]), 512)
    print(f"{tag} box side={b[3] - b[2]:5d}  NCC={ncc(gray(mine), gray(refs[0])):.4f}")

print("\n--- which candidate is index 0? ---")
for i, bx in enumerate(np.asarray(boxes)):
    x1, y1, x2, y2 = bx[:4]
    print(f"  [{i}] box=({x1:7.1f},{y1:7.1f},{x2:7.1f},{y2:7.1f}) "
          f"w={x2 - x1:6.1f} h={y2 - y1:6.1f} area={((x2 - x1) * (y2 - y1)) / 1e3:9.0f}k "
          f"score={bx[4] if len(bx) > 4 else float('nan'):.3f}")
