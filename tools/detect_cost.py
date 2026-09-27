"""How long does one FAN detection really take, and does downscaling hurt?

Why this matters
----------------
`--bbox first` (the teacher's protocol) freezes the box after the first frame,
so the per-frame cost it reports is crop+resize+network only.  A *live* tracker
has to re-run the detector on every frame, and on a 2200x3208 NeRSemble frame
that is far more expensive than the network.  This script measures it, and
measures what happens if you detect on a downscaled copy instead (landmarks are
mapped back to original pixel coordinates before the box is built, so the crop
convention is unchanged -- only the detector's own precision changes).

    python tools/detect_cost.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import FanDetector, get_bbox   # noqa: E402

SCALES = [1.0, 0.75, 0.5, 0.35, 0.25]
REPEATS = 3

det = FanDetector("cuda:0")
frame = cv2.imread(str(ROOT / "demo" / "tracked" / "00000.png"))
H, W = frame.shape[:2]
print(f"source frame {W}x{H}")


def detect(img):
    t = time.perf_counter()
    lm = det.landmarks(img)
    return lm, (time.perf_counter() - t) * 1e3


ref, _ = detect(frame)                      # reference = full resolution
assert ref is not None
box_ref = get_bbox(frame, ref, 2.40)
# NOTE: on this sequence the box is clipped by the left image border, so only the
# *y* extent (box[3]-box[2]) reports the nominal square side.  Track both.
side_ref = float(box_ref[3] - box_ref[2])

print(f"\n{'scale':>6s} {'detect ms':>10s} {'speedup':>8s} {'box size':>9s} "
      f"{'sizeratio':>10s} {'lm err px':>10s} {'mean|dx|':>9s} {'mean|dy|':>9s}")
t_full = None
for s in SCALES:
    img = frame if s == 1.0 else cv2.resize(frame, (int(W * s), int(H * s)),
                                            interpolation=cv2.INTER_AREA)
    det.landmarks(img)                      # warm
    ts = []
    for _ in range(REPEATS):
        lm, ms = detect(img)
        ts.append(ms)
    ms = float(np.median(ts))
    if s == 1.0:
        t_full = ms
    lm_o = lm / s                           # back to original pixels
    box = get_bbox(frame, lm_o, 2.40)
    side = float(box[3] - box[2])
    d = np.abs(lm_o - ref)
    print(f"{s:6.2f} {ms:10.1f} {t_full / ms:7.1f}x {side:9.0f} "
          f"{side / side_ref:10.4f} {np.linalg.norm(lm_o - ref, axis=1).mean():10.2f} "
          f"{d[:, 0].mean():9.1f} {d[:, 1].mean():9.1f}")

print("\nlm err px  = mean distance to the full-resolution landmarks, source pixels;")
print("box size   = nominal crop side 2*bb_scale*max(half_w, half_h), in source pixels;")
print("mean|dx|/|dy| separate a pure shift from a scale error.")
