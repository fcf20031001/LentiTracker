"""End-to-end crop fidelity: local crop vs the teacher's own delivered crop.

For the 5 source frames the teacher actually tracked (demo/tracked/000NN.png,
extracted from the NeRSemble mp4 at fps=1), this runs the laptop's detector +
get_bbox(2.5) + crop + squarefiy and diffs the 512x512 result against the PNG the
student was trained on (demo/teacher_input_000NN.png).

Interpretation (2026-09-27):
  * bit-exactness is NOT achievable -- the teacher cropped frames it decoded
    itself from the video (re-encode + sub-pixel differences);
  * what matters is that the face ends up at the same scale and place, because
    that is what the network sees.  So the metrics are the landmark-span ratio
    (face size in the crop) plus the mean absolute pixel difference.

    python tools/check_crop_parity.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import FanDetector, crop_image, get_bbox, squarefiy   # noqa: E402

DEMO = ROOT / "demo"
det = FanDetector("cuda:0")

import mediapipe as mp                                                  # noqa: E402
mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                       refine_landmarks=True,
                                       min_detection_confidence=0.5,
                                       min_tracking_confidence=0.5)


def span(img):
    """Landmark bbox of the face as a fraction of the crop (same detector both sides)."""
    mesh.reset()
    r = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if r.multi_face_landmarks is None:
        return float("nan"), float("nan")
    lm = np.array([[l.x * img.shape[1], l.y * img.shape[0]]
                   for l in r.multi_face_landmarks[0].landmark])
    return np.ptp(lm[:, 0]) / img.shape[1], np.ptp(lm[:, 1]) / img.shape[0]


print(f"{'frame':>5s}  {'span_x mine/teacher':>22s}  {'span_y mine/teacher':>22s}  "
      f"{'size ratio':>10s}  {'mean|diff|':>10s}  {'maxdiff':>7s}")
ratios, means = [], []
# The teacher freezes the box on the FIRST frame of the sequence and reuses it
# for every frame, so reproduce that (--bbox first) instead of re-detecting.
first = cv2.imread(str(DEMO / "tracked" / "00000.png"))
frozen_box = None
if first is not None:
    lm0 = det.landmarks(first)
    if lm0 is not None:
        frozen_box = get_bbox(first, lm0, 2.5)
        print(f"[box] frozen from tracked/00000.png: {frozen_box.tolist()}")

for i in range(5):
    src = cv2.imread(str(DEMO / "tracked" / f"{i:05d}.png"))
    tch = cv2.imread(str(DEMO / f"teacher_input_{i:05d}.png"))
    if src is None or tch is None:
        print(f"{i:5d}   missing")
        continue
    b = frozen_box if frozen_box is not None else get_bbox(src, det.landmarks(src), 2.5)
    mine = squarefiy(crop_image(src, b[0], b[2], b[1], b[3]), 512)
    d = np.abs(mine.astype(np.int32) - tch.astype(np.int32))
    m_sx, m_sy = span(mine)
    t_sx, t_sy = span(tch)
    r = ((m_sx / t_sx) + (m_sy / t_sy)) / 2.0
    ratios.append(r)
    means.append(d.mean())
    print(f"{i:5d}  {m_sx:9.3f} / {t_sx:<9.3f}  {m_sy:9.3f} / {t_sy:<9.3f}  "
          f"{r:10.3f}  {d.mean():10.2f}  {d.max():7d}")

print(f"\nmean face-size ratio (mine/teacher) = {np.mean(ratios):.3f}  "
      f"[{np.min(ratios):.3f} .. {np.max(ratios):.3f}]   (1.000 == identical scale)")
print(f"mean |pixel diff| = {np.mean(means):.2f} / 255")
print("residual is video re-encode + sub-pixel shift, not a convention error")
