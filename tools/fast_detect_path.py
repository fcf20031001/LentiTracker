"""Can we skip SFD (the slow part) and still get the teacher's landmarks?

tools/detect_cost.py measured ~0.96 s per detection on a 2200x3208 frame.  face_alignment
exposes `get_landmarks_from_image(image, detected_faces=[box])`, which skips the
detector and runs only the 68-landmark network on a crop around a box you supply.

This compares three ways of getting landmarks on the same frame:
  auto      -- the full SFD + FAN path (what the teacher did)     [reference]
  sfd-box   -- feed SFD's own box back in (sanity: must be identical)
  crop-box  -- feed the *previous* frame's get_bbox(2.40) box, i.e. the
               self-sustaining loop a live tracker would use

Acceptance: landmarks must match `auto` closely enough that the resulting crop
still matches the teacher's PNG (NCC >= ~0.95).

    python tools/fast_detect_path.py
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


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d)


def run(rgb, boxes=None):
    t = time.perf_counter()
    if boxes is None:
        out = fa.get_landmarks_from_image(rgb, return_bboxes=True)
        lm, bx = out[0], out[1]
    else:
        out = fa.get_landmarks_from_image(rgb, detected_faces=boxes)
        lm = out[0] if not isinstance(out, tuple) else out[0]
        bx = boxes
    ms = (time.perf_counter() - t) * 1e3
    return (np.asarray(lm, dtype=np.float64) if lm is not None else None), bx, ms


frames, refs = [], []
for i in range(5):
    f = cv2.imread(str(DEMO / "tracked" / f"{i:05d}.png"))
    t = cv2.imread(str(DEMO / f"teacher_input_{i:05d}.png"))
    if f is not None and t is not None:
        frames.append(f)
        refs.append(t)

f0 = frames[0]
rgb0 = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)

lm_auto, bx_auto, ms_auto = run(rgb0)
run(rgb0)                                       # warm
lm_auto, bx_auto, ms_auto = run(rgb0)
print(f"auto          : {ms_auto:7.1f} ms   sfd box = {np.round(bx_auto[0], 1).tolist()}")
print(f"  landmarks {lm_auto.shape}")

lm_sfd, _, ms_sfd = run(rgb0, [bx_auto[0]])
print(f"sfd-box       : {ms_sfd:7.1f} ms   speedup {ms_auto / ms_sfd:5.1f}x   "
      f"lm diff vs auto = {np.linalg.norm(lm_sfd - lm_auto, axis=1).mean():.3f} px")

# box derived from the previous frame's landmarks, as a live tracker would
crop_box = get_bbox(f0, lm_auto, 2.40)
prop = np.array([[crop_box[0], crop_box[2], crop_box[1], crop_box[3]]], dtype=np.float64)
lm_prop, _, ms_prop = run(rgb0, [prop])
print(f"crop-box      : {ms_prop:7.1f} ms   speedup {ms_auto / ms_prop:5.1f}x   "
      f"lm diff vs auto = {np.linalg.norm(lm_prop - lm_auto, axis=1).mean():.3f} px")
print(f"  prop box = {prop[0].tolist()}")

print("\n--- effect on the delivered crop (teacher PNG as reference, box frozen@2.40) ---")
ref_crop = refs[0]
for tag, lm in (("auto", lm_auto), ("sfd-box", lm_sfd), ("crop-box", lm_prop)):
    b = get_bbox(f0, lm, 2.40)
    mine = squarefiy(crop_image(f0, b[0], b[2], b[1], b[3]), 512)
    print(f"{tag:10s} box side={b[3] - b[2]:5d}  NCC={ncc(gray(mine), gray(ref_crop)):.4f}  "
          f"mean|diff|={np.abs(mine.astype(int) - ref_crop.astype(int)).mean():6.2f}")
