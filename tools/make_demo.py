"""Server: export demo material for the local laptop runner.

  * demo_clip.mp4        -- 60 consecutive native frames of the NeRSemble front
                            video (for the local end-to-end video demo)
  * tracked/000NN.png    -- the exact source frames the teacher actually tracked
                            (fps=1 over a 73 fps video -> frames 0, 73, 146, ...),
                            so the laptop crop can be diffed against the
                            delivered student inputs input/000NN.png
"""
from pathlib import Path
import numpy as np
import cv2

SRC = ("/mnt/sdb6/pzy/lentitracker/raw_datasets/nersemble_v2_front_222200037/017/"
       "sequences/EMO-1-shout+laugh/images/cam_222200037.mp4")
OUT = Path("/mnt/sdb6/pzy/lentitracker/tmp/demo")
(OUT / "tracked").mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(SRC)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"source {w}x{h} fps={fps} frames={n_tot}", flush=True)

# 1) the 5 tracked frames (teacher fps=1 on a 73 fps video)
step = int(round(fps))
for i in range(5):
    fi = i * step
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, fr = cap.read()
    if not ok:
        print("  miss", fi, flush=True)
        continue
    cv2.imwrite(str(OUT / "tracked" / f"{i:05d}.png"), fr)
    print(f"  tracked {i}: video frame {fi}", flush=True)

# 2) a 60-frame clip for the video demo
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
vw = cv2.VideoWriter(str(OUT / "demo_clip.mp4"),
                     cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
k = 0
while k < 60:
    ok, fr = cap.read()
    if not ok:
        break
    vw.write(fr)
    k += 1
cap.release()
vw.release()
print(f"wrote demo_clip.mp4 {k} frames at {w}x{h}", flush=True)
