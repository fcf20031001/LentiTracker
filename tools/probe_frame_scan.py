"""Server probe #5 -- which mp4 frame did the teacher crop?

probe #4 showed that the exact recipe (FAN -> get_bbox(2.5) -> crop_image ->
squarefiy) on video frame 0 produces a box with the same clipping signature as
the delivered input (black side bars), but maxdiff=181/255 against
input/00000.png.  So the recipe is right and the *frame* is wrong.

Scan the first N frames (and a couple of resize hypotheses) and report which one
reproduces input/00000.png (target: maxdiff == 0).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import cv2
import face_alignment

_spec = importlib.util.spec_from_file_location("t_image", "/mnt/sdb6/metrical-tracker/image.py")
t_image = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t_image)

SEQS = [
    Path("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw/nersemble_v2_front/017/EMO-1-shout_laugh"),
    Path("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw/nersemble_v2_front/017/EXP-4-lips"),
]
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cuda:0")

for seq_dir in SEQS:
    meta = json.loads((seq_dir / "lentitracker_teacher_metadata.json").read_text())
    mp4 = Path(meta["source"])
    ref = cv2.imread(str(seq_dir / "input/00000.png"))
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"\n=== {seq_dir.name}  mp4 frames={n} fps={fps} ===", flush=True)
    best = None
    for fi in list(range(0, 12)) + [25, 50, 100]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        for tag, img in [("raw", fr),
                         ("w1024", cv2.resize(fr, (1024, int(round(h * 1024 / w)))))]:
            lm = fa.get_landmarks_from_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if lm is None:
                continue
            b = t_image.get_bbox(img, np.asarray(lm[0], dtype=np.float64), bb_scale=2.5)
            crop = t_image.crop_image(img, b[0], b[2], b[1], b[3])
            sq = t_image.squarefiy(crop, size=512)
            d = np.abs(sq.astype(np.int32) - ref.astype(np.int32))
            md, mn = int(d.max()), float(d.mean())
            print(f"  frame {fi:4d} {tag:6s} src={w}x{h} bbox={b.tolist()} "
                  f"maxdiff={md} mean={mn:.3f}", flush=True)
            if best is None or md < best[0]:
                best = (md, mn, fi, tag, b.tolist())
    cap.release()
    print(f"  BEST: frame={best[2]} tag={best[3]} maxdiff={best[0]} mean={best[1]:.3f} "
          f"bbox={best[4]}", flush=True)
