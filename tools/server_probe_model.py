"""Server probe #2.

(1) In-distribution check for the crop convention:
    measure the MediaPipe landmark bbox fraction on the teacher's own student
    inputs (input/*.png, 512x512) and on a crop made locally by run_tracker.py.
    The teacher used bbox_scale=2.5, so the landmark span should be ~1/2.5 = 0.40
    of the image in both cases.

(2) Numerical anchor: run the delivered checkpoints on the teacher's own
    input/00000.png at 224 and 512 and dump every output the local runner will
    produce, so the laptop can be diffed against it tensor by tensor.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import cv2
import mediapipe as mp

import importlib.util

# NOTE: do NOT put /mnt/sdb6/metrical-tracker on sys.path -- it ships a `flame`
# package that shadows the student tracker's flame.py (hit 2026-09-27).
_spec = importlib.util.spec_from_file_location("t_image", "/mnt/sdb6/metrical-tracker/image.py")
teacher_image = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(teacher_image)
get_bbox, crop_image, squarefiy = (teacher_image.get_bbox, teacher_image.crop_image,
                                   teacher_image.squarefiy)

sys.path.insert(0, "/mnt/sdb6/pzy/lentitracker/model")
from PIL import Image  # noqa: E402

from config import Config, FLAME_MODEL  # noqa: E402
from net import StudentTracker  # noqa: E402
from flame import FlameModel, rotation_6d_to_matrix  # noqa: E402

S = Path("/mnt/sdb6/pzy/lentitracker/teacher_data/flame2020/metrical/raw/"
         "nersemble_v2_front/017/EMO-1-shout_laugh")
OUT = Path("/mnt/sdb6/pzy/lentitracker/tmp/probe2")
OUT.mkdir(parents=True, exist_ok=True)
STATS = "/mnt/sdb6/pzy/lentitracker/model/ckpt/target_stats.json"

face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)


def lm_fraction(bgr):
    res = face_mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks is None:
        return None
    h, w = bgr.shape[:2]
    lm = np.array([[l.x * w, l.y * h] for l in res.multi_face_landmarks[0].landmark])
    span_x = (lm[:, 0].max() - lm[:, 0].min()) / w
    span_y = (lm[:, 1].max() - lm[:, 1].min()) / h
    return float(span_x), float(span_y), float(max(span_x, span_y))


print("== (1) landmark-bbox fraction of the image (teacher convention ~0.40) ==", flush=True)
for p in sorted(S.glob("input/*.png")):
    f = lm_fraction(cv2.imread(str(p)))
    print(f"  teacher {p.name}: span_x={f[0]:.3f} span_y={f[1]:.3f} max={f[2]:.3f}", flush=True)

for src in ["video/00000.jpg", "camera/00101.jpg"]:
    img = cv2.imread(str(S / src))
    h, w = img.shape[:2]
    res = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    lm = np.array([[l.x * w, l.y * h] for l in res.multi_face_landmarks[0].landmark])
    bbox = get_bbox(img, lm, bb_scale=2.5)
    crop = squarefiy(crop_image(img, bbox[0], bbox[2], bbox[1], bbox[3]), size=512)
    cv2.imwrite(str(OUT / f"mycrop_{src.replace('/', '_')}.png"), crop)
    f = lm_fraction(crop)
    print(f"  mine    {src}: bbox={bbox.tolist()} -> span_x={f[0]:.3f} span_y={f[1]:.3f} max={f[2]:.3f}",
          flush=True)

print("== (2) checkpoint outputs on the teacher's own input/00000.png ==", flush=True)
dev = torch.device("cuda")
flame = FlameModel(FLAME_MODEL).to(dev).eval()
stats_obj = json.loads(Path(STATS).read_text(encoding="utf-8"))
shapes = np.load("/mnt/sdb6/pzy/lentitracker/model/ckpt/sequence_shapes.npy")  # (9242, 300)
shape = torch.from_numpy(shapes[0][None].astype(np.float32)).to(dev)

png = Image.open(S / "input/00000.png").convert("RGB")
result = {"shape_row0_sha": None, "runs": {}}
result["shape_row0"] = shapes[0].tolist()[:5]

for res, ckpt in [(224, "ckpt/res224_seqmean_e12/epoch_05.pt"),
                  (512, "ckpt/res512_bf16_seqmean_e12/epoch_08.pt")]:
    ck = torch.load(f"/mnt/sdb6/pzy/lentitracker/model/{ckpt}", map_location=dev, weights_only=False)
    model = StudentTracker(Config(resolution=res)).to(dev).eval()
    model.load_state_dict(ck["model"], strict=True)
    s = ck.get("stats") or stats_obj
    model.set_stats(torch.tensor(s["mean"]), torch.tensor(s["std"]), torch.tensor(s["R_base"]))
    im = png.resize((res, res), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.inference_mode():
        out = model(x)
        jaw = rotation_6d_to_matrix(out["jaw6"])
        eyes = rotation_6d_to_matrix(out["eyes6"])
        head = model.head_rotation(out)
        v = flame.canonical(out["exp"], shape, jaw, eyes, out["eyelids"])
    rec = {
        "epoch": ck.get("epoch"),
        "exp": out["exp"][0].cpu().numpy().tolist(),
        "jaw6": out["jaw6"][0].cpu().numpy().tolist(),
        "eyes6": out["eyes6"][0].cpu().numpy().tolist(),
        "eyelids": out["eyelids"][0].cpu().numpy().tolist(),
        "head_rot": out["head_rot"][0].cpu().numpy().tolist(),
        "head_R": head[0].cpu().numpy().tolist(),
        "head_trans": out["head_trans"][0].cpu().numpy().tolist(),
        "verts_sum": float(v.sum().cpu()),
        "verts_absmax": float(v.abs().max().cpu()),
        "verts_first5": v[0, :5].cpu().numpy().tolist(),
    }
    np.save(OUT / f"server_verts_{res}.npy", v[0].cpu().numpy())
    result["runs"][str(res)] = rec
    print(f"  {res}: epoch={rec['epoch']} trans={[round(t, 6) for t in rec['head_trans']]} "
          f"verts_sum={rec['verts_sum']:.6f} absmax={rec['verts_absmax']:.6f}", flush=True)

(OUT / "server_outputs.json").write_text(json.dumps(result), encoding="utf-8")
print("[wrote]", OUT / "server_outputs.json", flush=True)
