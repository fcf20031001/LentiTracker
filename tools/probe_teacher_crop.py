"""Server-side probe: reproduce the teacher's crop recipe and compare with the
student input PNG that was actually used for training.

If maxdiff == 0 the recipe in student_tracker/run_tracker.py is bit-exact.
"""
import sys
import numpy as np
import cv2
import mediapipe as mp

sys.path.insert(0, "/mnt/sdb6/metrical-tracker")
from image import get_bbox, crop_image, squarefiy  # noqa: E402

mp_face_mesh = mp.solutions.face_mesh

S = ("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw/"
     "nersemble_v2_front/017/EMO-1-shout_laugh")
OUT = "/mnt/sdb6/pzy/lentitracker/tmp"

det = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                            refine_landmarks=True,
                            min_detection_confidence=0.5,
                            min_tracking_confidence=0.5)

ref = cv2.imread(f"{S}/input/00000.png")
print("ref input/00000.png", None if ref is None else ref.shape, flush=True)

for src, ref_for in [("video/00000.jpg", 0), ("camera/00101.jpg", 0)]:
    img = cv2.imread(f"{S}/{src}")
    h, w, c = img.shape
    res = det.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks is None:
        print(src, "NO FACE", flush=True)
        continue
    lmks = np.array([[l.x, l.y] for l in res.multi_face_landmarks[0].landmark], dtype=np.float64)
    lmks[:, 0] *= w
    lmks[:, 1] *= h
    bbox = get_bbox(img, lmks, bb_scale=2.5)
    crop = crop_image(img, bbox[0], bbox[2], bbox[1], bbox[3])
    sq = squarefiy(crop, size=512)
    print(f"{src}: img={img.shape} nlmk={len(lmks)} bbox={bbox.tolist()} crop={crop.shape} sq={sq.shape}",
          flush=True)
    if ref is not None and sq.shape == ref.shape:
        d = np.abs(sq.astype(np.int32) - ref.astype(np.int32))
        print(f"    vs input/00000.png -> maxdiff={d.max()} meandiff={d.mean():.4f} "
              f"frac_nonzero={float((d.max(axis=2) > 0).mean()):.5f}", flush=True)
    np.save(f"{OUT}/{src.replace('/', '_')}_bbox.npy", bbox)
    cv2.imwrite(f"{OUT}/{src.replace('/', '_')}_crop512.png", sq)
    det.reset()

# also dump the 224-resized version exactly as dataset.py would (PIL BILINEAR /255)
from PIL import Image  # noqa: E402
for name in ["video_00000.jpg_crop512.png"]:
    im = Image.open(f"{OUT}/{name}").convert("RGB")
    a224 = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    print(name, "-> 224 float32", a224.shape, "mean", float(a224.mean()), flush=True)
    np.save(f"{OUT}/video_00000_224.npy", a224)
print("done", flush=True)
