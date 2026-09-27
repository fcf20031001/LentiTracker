"""Server probe #3 -- reverse-engineer the teacher's crop box.

Facts so far (2026-09-27):
  * teacher inputs (input/*.png, 512x512) have the MediaPipe-478 landmark span
    at 0.529-0.540 of the image;
  * a naive "bbox_scale=2.5 on the same 478 landmarks" crop of the candidate
    source frames gives 0.392.
  => the teacher's box is ~0.74x of that, i.e. it was NOT computed from the
     478-landmark extent. metrical-tracker's generate_dataset.py calls
     get_bbox(image, lmk, ...) with `lmk` = the *face_alignment* (FAN) 68-point
     landmarks, not the dense mediapipe ones.

This script recovers the teacher's actual box by multi-scale template matching
(the crop is a square window of the source resized to 512), then measures which
MediaPipe landmark subset reproduces it.
"""
import json
import sys

import numpy as np
import cv2
import mediapipe as mp

SRC_TRACKER = "/mnt/sdb6/metrical-tracker"
S = ("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw/"
     "nersemble_v2_front/017/EMO-1-shout_laugh")

print("== generate_dataset.py: which detector supplies the bbox landmarks? ==", flush=True)
for i, line in enumerate(open(f"{SRC_TRACKER}/datasets/generate_dataset.py")):
    if i > 60:
        break
    if any(k in line for k in ("import", "face_detector", "FaceAlignment", "def __init__",
                               "self.face_detector", "landmarks_type", "device")):
        print("   ", line.rstrip()[:150], flush=True)

face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)


def mediapipe_lm(bgr):
    h, w = bgr.shape[:2]
    res = face_mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    lm = np.array([[l.x * w, l.y * h] for l in res.multi_face_landmarks[0].landmark])
    return lm


def box_from(lm, scale=2.5):
    """Exact copy of metrical-tracker image.get_bbox semantics, given nm-friendly input."""
    img_h = img_w = 10 ** 9  # clipping irrelevant for our measure; see below
    x = lm.astype(np.int32)
    x0, x1, y0, y1 = np.min(x[:, 0]), np.max(x[:, 0]), np.min(x[:, 1]), np.max(x[:, 1])
    cx, cy = int((x1 + x0) / 2.0), int((y1 + y0) / 2.0)
    size = int(scale * 2 * max(cx - x0, cy - y0))
    return np.array([cx - size // 2, cx + size // 2, cy - size // 2, cy + size // 2]), size


def recover_teacher_box(src_bgr, teacher_crop_bgr, scales):
    """Multi-scale template matching: find the square source window that the
    teacher's 512x512 crop came from. Returns (cx, cy, side, score)."""
    tmpl0 = cv2.resize(teacher_crop_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    tmpl = cv2.cvtColor(tmpl0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tmpl = (tmpl - tmpl.mean()) / (tmpl.std() + 1e-6)
    sh, sw = src_bgr.shape[:2]
    best = (-2.0, None, None)
    for s in scales:
        nw, nh = max(int(round(sw / s)), 8), max(int(round(sh / s)), 8)
        small = cv2.resize(src_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if g.shape[0] < 64 or g.shape[1] < 64:
            continue
        r = cv2.matchTemplate(g, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, ml = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (float(mx), s, (ml, nw, nh))
    score, s, (ml, nw, nh) = best
    x = ml[0] * s
    y = ml[1] * s
    side = 64 * s
    return {"score": round(score, 4), "scale": s,
            "box_src": [round(x, 1), round(y, 1), round(x + side, 1), round(y + side, 1)],
            "side_src": round(side, 2),
            "center_src": [round(x + side / 2, 1), round(y + side / 2, 1)]}


SCALES = np.arange(1.0, 6.01, 0.02)
out = []
for i in range(5):
    inp = cv2.imread(f"{S}/input/{i:05d}.png")
    for src in [f"video/{i:05d}.jpg", f"camera/{i + 1:03d}01.jpg"]:
        img = cv2.imread(f"{S}/{src}")
        if img is None:
            continue
        rec = recover_teacher_box(img, inp, SCALES)
        lm = mediapipe_lm(img)
        full, size_full = box_from(lm, 2.5)
        # candidate FAN-68-equivalent subsets of the 478 mediapipe landmarks
        subsets = {
            "full478": lm,
            "oval_no_forehead": lm[[152, 234, 454, 105, 334, 33, 263]],
            "jaw_brow": lm[[152, 172, 397, 136, 365, 234, 454, 105, 334]],
            "tight": lm[[152, 234, 454, 105, 334]],
        }
        print(f"-- input/{i:05d}.png  <- {src}  {img.shape[1]}x{img.shape[0]}  "
              f"match score={rec['score']} scale={rec['scale']:.2f} "
              f"side_src={rec['side_src']} center={rec['center_src']}", flush=True)
        for name, sub in subsets.items():
            _, size = box_from(sub, 2.5)
            print(f"      {name:18s} mediapipe size@2.5={size:5d}  ratio={size / rec['side_src']:.3f}",
                  flush=True)
        out.append({"input": i, "src": src, "recovered": rec,
                    "mediapipe_box_full": {"box": full.tolist(), "size": int(size_full)},
                    "img_shape": list(img.shape)})
        face_mesh.reset()

json.dump(out, open("/mnt/sdb6/pzy/lentitracker/tmp/probe3_boxes.json", "w"), indent=1)
print("[wrote] /mnt/sdb6/pzy/lentitracker/tmp/probe3_boxes.json", flush=True)
