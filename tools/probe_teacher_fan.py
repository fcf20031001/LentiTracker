"""Server probe #4 -- ground-truth the teacher's crop convention.

Findings so far (2026-09-27):
  * raw/<ds>/<pid>/<seq>/video/*.jpg and camera/*.jpg are 2-/3-panel DEBUG
    MONTAGES (original | landmark overlay | mesh), not the crop source;
  * the real source is the NeRSemble front mp4 recorded in
    <seq>/lentitracker_teacher_metadata.json;
  * metrical-tracker's generate_dataset.py computes the box with
    get_bbox(image, lmk, bb_scale=2.5) where `lmk` comes from
    face_alignment.FaceAlignment (FAN-68), NOT from the mediapipe 478.

This script:
  1. extracts video frame 0 and runs the EXACT teacher recipe
     (FAN -> get_bbox(2.5) -> crop_image -> squarefiy(512));
  2. diffs the result against the delivered student input input/00000.png
     (maxdiff 0 == bit-exact reproduction);
  3. calibrates a mediapipe-only proxy (subset + scale) against the FAN box on
     many frames/identities, so the laptop runner does not need face_alignment.
"""
import json
import importlib.util
from pathlib import Path

import numpy as np
import cv2
import mediapipe as mp

_spec = importlib.util.spec_from_file_location("t_image", "/mnt/sdb6/metrical-tracker/image.py")
t_image = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t_image)

import face_alignment  # noqa: E402

ROOT = Path("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw")
OUT = Path("/mnt/sdb6/pzy/lentitracker/tmp/probe4")
OUT.mkdir(parents=True, exist_ok=True)

fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda:0")
mp_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                          refine_landmarks=True,
                                          min_detection_confidence=0.5,
                                          min_tracking_confidence=0.5)

# mediapipe subsets that approximate the FAN-68 extent.  FAN-68 = jawline 0..16
# (ear to ear through the chin) + brows 17..26 + eyes/nose/mouth.  Its bbox is
# therefore chin -> brow-top, ear -> ear.  Indices below are the usual
# mediapipe->68-ish correspondences.
SUBSETS = {
    "all478": None,
    "chin_brow_ears": [152, 172, 397, 136, 365, 234, 454, 105, 334],
    "chin_brow": [152, 172, 397, 136, 365, 105, 334],
    "chin_brow_ear_in": [152, 136, 365, 234, 454, 105, 334],
    "faceoval_no_forehead": [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
                             162, 21, 54, 103, 67, 109, 10 * 0 + 152, 105, 334, 365, 397],
}


def fan_lmks(bgr):
    l = fa.get_landmarks_from_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return None if l is None else np.asarray(l[0], dtype=np.float64)


def mp_lmks(bgr):
    h, w = bgr.shape[:2]
    r = mp_mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if r.multi_face_landmarks is None:
        return None
    return np.array([[l.x * w, l.y * h] for l in r.multi_face_landmarks[0].landmark])


def teacher_box(bgr, lm, scale=2.5):
    return t_image.get_bbox(bgr, lm, bb_scale=scale)


def run_teacher(bgr, lm, scale=2.5):
    b = teacher_box(bgr, lm, scale)
    crop = t_image.crop_image(bgr, b[0], b[2], b[1], b[3])
    return b, crop, t_image.squarefiy(crop, size=512)


def frame0(mp4):
    cap = cv2.VideoCapture(str(mp4))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


# ---------------------------------------------------------------- 1+2: exact ?
seq_dir = ROOT / "nersemble_v2_front/017/EMO-1-shout_laugh"
meta = json.loads((seq_dir / "lentitracker_teacher_metadata.json").read_text())
mp4 = Path(meta["source"])
print("[src]", mp4, "exists", mp4.exists(), flush=True)
fr = frame0(mp4)
print("[src] frame0 shape", None if fr is None else fr.shape, flush=True)

if fr is not None:
    lm = fan_lmks(fr)
    print("[fan] landmarks", None if lm is None else lm.shape, flush=True)
    if lm is not None:
        b, crop, sq = run_teacher(fr, lm, 2.5)
        ref = cv2.imread(str(seq_dir / "input/00000.png"))
        d = np.abs(sq.astype(np.int32) - ref.astype(np.int32))
        print(f"[exact] bbox={b.tolist()} crop={crop.shape} sq={sq.shape}", flush=True)
        print(f"[exact] vs input/00000.png maxdiff={d.max()} mean={d.mean():.4f} "
              f"frac_nonzero={(d.max(axis=2) > 0).mean():.5f}", flush=True)
        cv2.imwrite(str(OUT / "teacher_recipe_00000.png"), sq)

# ------------------------------------------------------------- 3: calibration
print("\n== calibration: FAN box vs mediapipe proxies ==", flush=True)
CAL = []
seq_dirs = sorted(p for p in (ROOT / "nersemble_v2_front").glob("*/*")
                  if (p / "lentitracker_teacher_metadata.json").exists())
for sd in seq_dirs[:12]:
    try:
        m = json.loads((sd / "lentitracker_teacher_metadata.json").read_text())
        f = frame0(Path(m["source"]))
        if f is None:
            continue
        fl = fan_lmks(f)
        if fl is None:
            continue
        fb = teacher_box(f, fl, 2.5)                      # (x0,x1,y0,y1)
        fsize = float(fb[1] - fb[0])
        fcx, fcy = (fb[0] + fb[1]) / 2.0, (fb[2] + fb[3]) / 2.0
        ml = mp_lmks(f)
        if ml is None:
            continue
        row = {"pid": sd.parent.name, "seq": sd.name, "fan_size": fsize,
               "fan_center": [float(fcx), float(fcy)], "img": list(f.shape[:2])}
        for name, idx in SUBSETS.items():
            sub = ml if idx is None else ml[idx]
            sz = 2.5 * 2 * max(np.ptp(sub[:, 0]), np.ptp(sub[:, 1])) / 2.0
            # mediapipe bbox centre, same convention as get_bbox
            cx = (sub[:, 0].min() + sub[:, 0].max()) / 2.0
            cy = (sub[:, 1].min() + sub[:, 1].max()) / 2.0
            row[name] = {"size": float(sz), "ratio": float(sz / fsize),
                         "center": [float(cx), float(cy)],
                         "center_err": float(np.hypot(cx - fcx, cy - fcy) / fsize)}
        CAL.append(row)
        print(f"  {row['pid']}/{row['seq'][:26]:26s} fan_size={fsize:6.1f} " +
              " ".join(f"{k}={row[k]['ratio']:.3f}" for k in SUBSETS), flush=True)
    except Exception as e:  # noqa: BLE001
        print("  skip", sd, type(e).__name__, e, flush=True)

if CAL:
    print("\n== ratio summary (mp_size / fan_size; 1.000 == exact match) ==", flush=True)
    for k in SUBSETS:
        r = np.array([c[k]["ratio"] for c in CAL])
        e = np.array([c[k]["center_err"] for c in CAL])
        print(f"  {k:22s} ratio mean={r.mean():.3f} std={r.std():.3f} "
              f"min={r.min():.3f} max={r.max():.3f} | centre err (frac of box) "
              f"mean={e.mean():.3f} p95={np.percentile(e, 95):.3f}", flush=True)
    json.dump(CAL, open(OUT / "calibration.json", "w"), indent=1)
    print("[wrote]", OUT / "calibration.json", flush=True)
