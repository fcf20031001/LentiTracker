#!/usr/bin/env python
"""LentiTracker FLAME2020 student tracker -- local (laptop) inference runner.

Two interfaces, one implementation::

    # 224 interface (delivered model, val canonical/all 0.5324 mm, 83 FPS e2e)
    python run_tracker.py --res 224 --input demo/demo_clip.mp4 --out out224

    # 512 interface (A/B arm, val canonical/all 0.5518 mm, 60 FPS e2e)
    python run_tracker.py --res 512 --input demo/demo_clip.mp4 --out out512

    # webcam
    python run_tracker.py --res 224 --input 0 --out outcam

    # pure network speed benchmark (same protocol as the server bench)
    python run_tracker.py --res 224 --bench

Both `--res` values load a *different checkpoint* (see CKPT); everything else in
the pipeline is identical, so accuracy/speed comparisons between them are
apples-to-apples.  On this laptop "python" must be the conda env that has
torch+cu121+face_alignment+mediapipe (see README.md in this folder):

    D:/Users/22675/miniconda3/envs/RGBAvatar_py310/python.exe

Python API::

    from run_tracker import Tracker
    tk = Tracker(224)                       # or Tracker(512)
    out = tk.track_bgr(frame_bgr)           # numpy HxWx3 uint8, BGR
    out["head_trans"]                       # (3,) metres, camera frame
    out["verts"]                            # (5023, 3) canonical FLAME verts, m

--------------------------------------------------------------------------
The input convention is inherited from the teacher, because the student was
trained on the teacher's crops (verified on the server 2026-09-27):

  1. detect 68 landmarks with FAN (face_alignment -- the same detector
     metrical-tracker uses, NOT mediapipe);
  2. box = get_bbox(landmarks, bb_scale): a square of side
     2 * bb_scale * max(half_width, half_height), clipped to the image.
     The teacher's code says 2.5; on this laptop the *effective* value that
     reproduces the teacher's own crops is 2.40 (see LOCAL_BBOX_SCALE);
  3. crop, pad to square with zeros, resize to 512 with cv2.INTER_CUBIC
     [metrical-tracker's crop_image + squarefiy];
  4. resize 512 -> {224,512} with PIL BILINEAR, divide by 255 only
     (no ImageNet normalisation -- SMIRK's own convention).

Steps 1-3 are line-for-line copies of metrical-tracker/image.py and step 4
matches data/dataset.py.  Do not "improve" them: the reported accuracy is only
valid inside this convention.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
PYLIBS = HERE / "pylibs"

# The student code reads its paths from the environment (see code/config.py), so
# point them at this folder *before* importing anything from it.
os.environ.setdefault("LENTITRACKER_BASE", str(HERE))
os.environ.setdefault("LENTITRACKER_MODEL_ROOT", str(HERE))
os.environ.setdefault("LENTITRACKER_ASSET_ROOT", str(HERE / "assets"))
os.environ.setdefault("LENTITRACKER_THIRD_PARTY", str(HERE / "third_party"))
os.environ.setdefault("TORCH_HOME", str(HERE / "torch_home"))   # FAN/SFD weights
for _p in (str(PYLIBS), str(CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2                                    # noqa: E402
import torch                                  # noqa: E402
from PIL import Image                         # noqa: E402


def set_reproducible(on: bool = True) -> None:
    """Pin the kernels so the same input gives the same numbers in every process.

    timm sets torch.backends.cudnn.benchmark = True at import time (verified:
    `print(..., benchmark)` says True before this call).  With autotuning on, the
    convolution algorithm is picked per process from timing heuristics, so two
    runs of the *same* weights on the *same* tensor can differ in the last bits:
    measured spread across three processes on one 224 crop was 1.4e-5 m on the
    canonical vertices and 1.6e-3 on the raw expression vector.  That is 2.6% of
    the 0.53 mm accuracy metric and it is what made the server/local parity check
    flap between PASS and FAIL.  Within one process it was already bit-exact
    (tools/determinism_probe.py), which is why the flapping looked mysterious.

    Call with on=False (--fast) to give the ~autotuned speed back.
    """
    global _REPRODUCIBLE
    _REPRODUCIBLE = bool(on)
    torch.backends.cudnn.benchmark = not on
    torch.backends.cudnn.deterministic = on
    torch.backends.cudnn.allow_tf32 = not on
    torch.backends.cuda.matmul.allow_tf32 = not on


_REPRODUCIBLE = True
set_reproducible(True)   # default: reproducible across processes

from config import ASSET_ROOT, Config, FLAME_MODEL   # noqa: E402
from flame import FlameModel, rotation_6d_to_matrix  # noqa: E402
from net import StudentTracker                       # noqa: E402

CKPT = {
    224: HERE / "ckpt/res224_seqmean_e12/epoch_05.pt",       # delivered
    512: HERE / "ckpt/res512_bf16_seqmean_e12/epoch_08.pt",  # A/B arm
}
SHAPES_NPY = HERE / "ckpt/sequence_shapes.npy"
TEACHER_BBOX_SCALE = 2.5      # what the teacher's code literally says (reference only)
# Calibrated locally on 2026-09-27: feeding the same frames through the same
# code path with bb_scale=2.5 yields crops whose face is 0.960x the teacher's
# (i.e. our box is 1.042x larger), because FAN's 68 landmarks span ~4% more on
# this machine than they did during dataset generation.  Sweeping the scale and
# scoring NCC against the teacher's own delivered 512x512 crops
# (tools/sweep_bbox_scale.py) peaks sharply at 2.40:
#     bb=2.30 NCC 0.850 | bb=2.35 NCC 0.933 | bb=2.40 NCC 0.975 | bb=2.45 NCC 0.905 | bb=2.50 NCC 0.829
# Training used box jitter 0.90-1.00x, so both 2.40 and 2.50 stay inside the
# tolerance band - 2.40 simply matches the training distribution best.
LOCAL_BBOX_SCALE = 2.40
TEACHER_CROP_SIZE = 512
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


# --------------------------------------------------------------------------- #
# teacher geometry, copied verbatim from third_party/metrical-tracker/image.py
# --------------------------------------------------------------------------- #
def get_bbox(image: np.ndarray, lmks: np.ndarray, bb_scale: float = TEACHER_BBOX_SCALE):
    """metrical-tracker image.get_bbox -- keep the integer arithmetic as is."""
    h, w, _ = image.shape
    lmks = lmks.astype(np.int32)
    x_min, x_max = np.min(lmks[:, 0]), np.max(lmks[:, 0])
    y_min, y_max = np.min(lmks[:, 1]), np.max(lmks[:, 1])
    x_center, y_center = int((x_max + x_min) / 2.0), int((y_max + y_min) / 2.0)
    size = int(bb_scale * 2 * max(x_center - x_min, y_center - y_min))
    xb_min = max(x_center - size // 2, 0)
    xb_max = min(x_center + size // 2, w - 1)
    yb_min = max(y_center - size // 2, 0)
    yb_max = min(y_center + size // 2, h - 1)
    if (xb_max - xb_min) % 2 != 0:
        xb_min += 1
    if (yb_max - yb_min) % 2 != 0:
        yb_min += 1
    return np.array([xb_min, xb_max, yb_min, yb_max])


def crop_image(image: np.ndarray, x_min, y_min, x_max, y_max) -> np.ndarray:
    return image[max(y_min, 0):min(y_max, image.shape[0] - 1),
                 max(x_min, 0):min(x_max, image.shape[1] - 1), :]


def squarefiy(image: np.ndarray, size: int = TEACHER_CROP_SIZE) -> np.ndarray:
    h, w, _ = image.shape
    if w != h:
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        image = np.pad(image, [(vp, vp), (hp, hp), (0, 0)], mode="constant")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)


def teacher_box_and_crop(frame_bgr: np.ndarray, lmks: np.ndarray, bb_scale=LOCAL_BBOX_SCALE):
    """-> (bbox, 512x512 uint8 BGR crop) exactly as the teacher produced it."""
    b = get_bbox(frame_bgr, lmks, bb_scale)
    crop = crop_image(frame_bgr, b[0], b[2], b[1], b[3])
    return b, squarefiy(crop, TEACHER_CROP_SIZE)


# --------------------------------------------------------------------------- #
# landmark detectors
# --------------------------------------------------------------------------- #
class FanDetector:
    """face_alignment FAN-68 -- the teacher's detector (exact parity)."""

    name = "fan"

    def __init__(self, device: str = "cuda:0"):
        import face_alignment
        self.fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, device=device,
            face_detector="sfd",
            compile=False)      # compile=True needs triton, which does not exist on Windows
        self.n_calls = 0

    def landmarks(self, frame_bgr: np.ndarray):
        self.n_calls += 1
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # what metrical-tracker passes
        l = self.fa.get_landmarks_from_image(rgb)
        if not l or l[0] is None:                          # no face
            return None
        return np.asarray(l[0], dtype=np.float64)


class MediaPipeDetector:
    """478-point fallback.  Its box is 1.35-1.88x larger than FAN's (pose
    dependent, measured over 12 sequences on 2026-09-27), so the face lands
    smaller in the crop than during training.  Use it only for a quick look."""

    name = "mediapipe"

    def __init__(self, device: str = "cpu"):
        import mediapipe as mp
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.n_calls = 0

    def landmarks(self, frame_bgr: np.ndarray):
        self.n_calls += 1
        h, w = frame_bgr.shape[:2]
        r = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if r.multi_face_landmarks is None:
            return None
        return np.array([[l.x * w, l.y * h] for l in r.multi_face_landmarks[0].landmark])


def make_detector(kind: str, device: str):
    return FanDetector(device) if kind == "fan" else MediaPipeDetector(device)


# --------------------------------------------------------------------------- #
# tracker
# --------------------------------------------------------------------------- #
class Tracker:
    def __init__(self, res: int, *, ckpt: str | Path | None = None, device: str | None = None,
                 detector: str = "fan", bb_scale: float = LOCAL_BBOX_SCALE,
                 shape: str = "mean", compile_model: bool = False, verbose: bool = True):
        if res not in (224, 512):
            raise ValueError("res must be 224 or 512")
        self.res = res
        self.bb_scale = float(bb_scale)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ckpt_path = Path(ckpt) if ckpt else CKPT[res]
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint missing: {self.ckpt_path}")

        self.detector = make_detector(detector, "cuda:0" if self.device.type == "cuda" else "cpu")

        obj = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.epoch = obj.get("epoch")
        self.model = StudentTracker(Config(resolution=res)).to(self.device).eval()
        self.model.load_state_dict(obj["model"], strict=True)
        stats = obj.get("stats") or json.loads(
            (HERE / "ckpt/target_stats.json").read_text(encoding="utf-8"))
        self.model.set_stats(torch.tensor(stats["mean"]), torch.tensor(stats["std"]),
                             torch.tensor(stats["R_base"]))
        self.R_base = torch.tensor(stats["R_base"], dtype=torch.float32,
                                   device=self.device).reshape(3, 3)
        if compile_model:
            self.model = torch.compile(self.model)

        self.flame = FlameModel(FLAME_MODEL).to(self.device).eval()
        self.shape = self._load_shape(shape)

        # timm / face_alignment flip cudnn.benchmark back on as a side effect of
        # being imported and instantiated, so re-assert the setting last.
        set_reproducible(_REPRODUCIBLE)

        if verbose:
            n = sum(p.numel() for p in self.model.parameters())
            print(f"[tracker] res={res} ckpt={self.ckpt_path.name} epoch={self.epoch} "
                  f"params={n:,} device={self.device} detector={self.detector.name} "
                  f"bb_scale={self.bb_scale} shape={shape}", flush=True)

    # ---------------------------------------------------------------- shape --
    def _load_shape(self, spec: str) -> torch.Tensor:
        """The identity shape is NOT predicted -- it comes from a registration
        step.  `mean` = mean over the 9242 training identities."""
        if spec.startswith("npy:"):
            arr = np.load(spec[4:]).astype(np.float32).reshape(-1)[:300]
        else:
            if not SHAPES_NPY.exists():
                raise FileNotFoundError(f"{SHAPES_NPY} missing -- pass --shape npy:<file>")
            if spec in ("mean", "avg"):
                arr = np.asarray(np.load(SHAPES_NPY, mmap_mode="r"), dtype=np.float32).mean(0)
            elif spec.startswith("row:"):
                arr = np.asarray(np.load(SHAPES_NPY, mmap_mode="r")[int(spec[4:])], dtype=np.float32)
            else:
                raise ValueError(f"bad --shape {spec!r}; use mean | row:N | npy:<path>")
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).reshape(1, -1).to(self.device)

    # ------------------------------------------------------------ preprocess --
    def tensor_from_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """512x512 uint8 BGR teacher crop -> (1,3,res,res) float32 tensor.

        This is the last two steps of data/dataset.py's pipeline and the only
        place the resolution difference between the two arms lives.
        """
        im = Image.fromarray(np.ascontiguousarray(crop_bgr[:, :, ::-1]))   # BGR -> RGB
        if self.res != TEACHER_CROP_SIZE:
            im = im.resize((self.res, self.res), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0                    # /255 only
        return torch.from_numpy(arr).permute(2, 0, 1)[None].to(self.device)

    def preprocess(self, frame_bgr: np.ndarray, lmks=None):
        """-> (x, crop512, bbox, lmks); x is (1,3,res,res) float32 on device."""
        if lmks is None:
            lmks = self.detector.landmarks(frame_bgr)
            if lmks is None:
                return None, None, None, None
        bbox, crop = teacher_box_and_crop(frame_bgr, lmks, self.bb_scale)
        return self.tensor_from_crop(crop), crop, bbox, lmks

    # --------------------------------------------------------------- forward --
    @torch.inference_mode()
    def forward(self, x: torch.Tensor, with_verts: bool = True):
        """-> (out_dict, net_ms, flame_ms)."""
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model(x)
        jaw_r = rotation_6d_to_matrix(out["jaw6"]).float()
        eyes_r = rotation_6d_to_matrix(out["eyes6"]).float()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        res = {
            "exp": out["exp"], "jaw6": out["jaw6"], "eyes6": out["eyes6"],
            "eyelids": out["eyelids"], "head_rot": out["head_rot"],
            "head_R": self.model.head_rotation(out).float(), "head_trans": out["head_trans"],
            "jaw_R": jaw_r, "eyes_R": eyes_r,
        }
        if with_verts:
            res["verts"] = self.flame.canonical(out["exp"].float(), self.shape,
                                                jaw_r, eyes_r, out["eyelids"].float())
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        t2 = time.perf_counter()
        return res, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    # ------------------------------------------------------------------- API --
    def track_bgr(self, frame_bgr: np.ndarray, lmks=None, with_verts: bool = True):
        """One frame -> raw FLAME parameters + head pose + timings.

        Keys (batch dim removed): exp (100,) jaw6 (6,) jaw_R (3,3) eyes6 (2,6)
        eyes_R (2,3,3) eyelids (2,) head_rot (3,) axis-angle delta in radians
        head_R (3,3) rotation in the camera frame, head_trans (3,) metres,
        verts (5023,3) canonical FLAME vertices in metres, yaw/pitch/roll_deg
        relative to R_base, bbox, crop512, lmks, timings.
        """
        t0 = time.perf_counter()
        x, crop, bbox, lmks_used = self.preprocess(frame_bgr, lmks)
        t1 = time.perf_counter()
        if x is None:
            return {"detected": False, "lmks": None, "bbox": None,
                    "timings": {"detect_ms": (t1 - t0) * 1e3, "net_ms": 0.0, "flame_ms": 0.0,
                                "forward_ms": 0.0, "total_ms": (t1 - t0) * 1e3}}
        o, net_ms, flame_ms = self.forward(x, with_verts)
        t2 = time.perf_counter()
        r = {"detected": True, "bbox": bbox, "crop512": crop, "lmks": lmks_used,
             "timings": {"detect_ms": (t1 - t0) * 1e3, "net_ms": net_ms, "flame_ms": flame_ms,
                         "forward_ms": net_ms + flame_ms, "total_ms": (t2 - t0) * 1e3}}
        for k, v in o.items():
            r[k] = v[0]
        r["yaw_deg"], r["pitch_deg"] = self._yaw_pitch(o["head_R"])
        r["roll_deg"] = self._roll(o["head_R"])
        return r

    def _yaw_pitch(self, head_R):
        dev = self.R_base.transpose(0, 1)[None] @ head_R
        fwd = dev[:, :, 2]
        yaw = torch.rad2deg(torch.atan2(fwd[:, 0], fwd[:, 2]))[0].item()
        pitch = torch.rad2deg(-torch.asin(fwd[:, 1].clamp(-1.0, 1.0)))[0].item()
        return yaw, pitch

    def _roll(self, head_R):
        dev = self.R_base.transpose(0, 1)[None] @ head_R
        return torch.rad2deg(torch.atan2(dev[0, 1, 0], dev[0, 0, 0])).item()

    def to_jsonable(self, r: dict) -> dict:
        keys = ("exp", "jaw6", "eyes6", "eyelids", "head_rot", "head_R", "head_trans",
                "jaw_R", "eyes_R")
        d = {"detected": bool(r["detected"]), "res": self.res}
        for k in keys:
            if k in r:
                d[k] = np.round(np.asarray(r[k].detach().cpu().numpy()), 6).tolist()
        for k in ("yaw_deg", "pitch_deg", "roll_deg"):
            if k in r:
                d[k] = round(float(r[k]), 3)
        if r.get("bbox") is not None:
            d["bbox"] = [int(v) for v in r["bbox"]]
        d["timings_ms"] = {k: round(float(v), 2) for k, v in r["timings"].items()}
        return d


# --------------------------------------------------------------------------- #
# visualisation
# --------------------------------------------------------------------------- #
_WIRE: list | None = None


def wireframe_edges(n: int = 220):
    """Sparse edges of the FLAME triangulation (lazy -- needs the 53 MB pkl)."""
    global _WIRE
    if _WIRE is None:
        import pickle
        with open(ASSET_ROOT / "flame2020/generic_model.pkl", "rb") as f:
            m = pickle.load(f, encoding="latin1")
        if not isinstance(m, dict):
            m = getattr(m, "__dict__", m)
        faces = np.asarray(m.get("f", m.get("faces", np.zeros((0, 3)))), dtype=np.int64).reshape(-1, 3)
        edges = set()
        for a, b, c in faces:
            for u, v in ((a, b), (b, c), (c, a)):
                edges.add((int(min(u, v)), int(max(u, v))))
        e = sorted(edges)
        _WIRE = e[:: max(1, len(e) // n)]
    return _WIRE


def draw_overlay(frame_bgr, r, panel_frac=0.34):
    """Crop box + landmarks on the frame; a frontal FLAME wireframe in a panel."""
    vis = frame_bgr.copy()
    if r.get("bbox") is not None:
        x0, x1, y0, y1 = [int(v) for v in r["bbox"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 4)
    if r.get("lmks") is not None:
        for x, y in np.asarray(r["lmks"]).astype(int):
            cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
    if r.get("verts") is not None:
        v = np.asarray(r["verts"].detach().cpu().numpy())
        # canonical FLAME is ~0.38 m tall x 0.18 m wide -> fill a 420x280 panel
        s = 905.0
        pts = np.stack([v[:, 0] * s + 140, -v[:, 1] * s + 212], 1).astype(np.int32)
        panel = np.zeros((420, 280, 3), np.uint8)
        for a, b in wireframe_edges():
            cv2.line(panel, tuple(pts[a]), tuple(pts[b]), (255, 190, 60), 1)
        h, w = vis.shape[:2]
        sc = max(1, int(round(h * panel_frac / panel.shape[0])))
        panel = cv2.resize(panel, (panel.shape[1] * sc, panel.shape[0] * sc),
                           interpolation=cv2.INTER_NEAREST)
        ph, pw = panel.shape[:2]
        vis[h - ph:, 0:pw] = panel
    if r.get("detected"):
        cv2.putText(vis, f"yaw {r['yaw_deg']:+.1f}  pitch {r['pitch_deg']:+.1f}  "
                         f"roll {r['roll_deg']:+.1f}  z {float(r['head_trans'][2]):.2f} m  "
                         f"{r['timings']['total_ms']:.1f} ms",
                    (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    return vis


def fmt_stats(v):
    v = np.asarray(v, dtype=np.float64)
    return f"mean={v.mean():.2f} P50={np.percentile(v, 50):.2f} P95={np.percentile(v, 95):.2f}"


# --------------------------------------------------------------------------- #
# input sources
# --------------------------------------------------------------------------- #
def frames_from(src: str):
    """-> (kind, list of (name, frame_bgr)).  Kept eager: the demo clips are small."""
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
        out, i = [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append((f"webcam{i:05d}", fr))
            i += 1
            if i >= 300:
                break
        cap.release()
        return "webcam", out
    p = Path(src)
    if p.is_dir():
        files = sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT)
        return "folder", [(q.stem, cv2.imread(str(q))) for q in files]
    if p.suffix.lower() in IMG_EXT:
        return "image", [(p.stem, cv2.imread(str(p)))]
    cap = cv2.VideoCapture(str(p))
    out, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append((f"{i:05d}", fr))
        i += 1
    cap.release()
    return "video", out


# --------------------------------------------------------------------------- #
# bench: same protocol as the server bench (network forward only)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def bench_forward(tk: Tracker, batches=(1,), iters=200, warmup=50, with_flame=False):
    rows = []
    for b in batches:
        x = torch.rand(b, 3, tk.res, tk.res, device=tk.device)
        for _ in range(warmup):
            tk.model(x)
        if tk.device.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if with_flame:
                tk.forward(x)
            else:
                tk.model(x)
            if tk.device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.asarray(ts)
        rows.append({"batch": b, "ms_per_batch_P50": float(np.percentile(ts, 50)),
                     "ms_per_batch_P95": float(np.percentile(ts, 95)),
                     "ms_per_sample": float(ts.mean() / b),
                     "throughput_img_s": float(b * 1000.0 / ts.mean()),
                     "latency_FPS_b1_equiv": float(1000.0 / np.percentile(ts, 50)
                                                   * (1.0 if b == 1 else 1.0))})
        r = rows[-1]
        print(f"[bench] res={tk.res} batch={b:4d}  {r['ms_per_sample']:.3f} ms/sample  "
              f"P50={r['ms_per_batch_P50']:.3f} ms  P95={r['ms_per_batch_P95']:.3f} ms  "
              f"throughput={r['throughput_img_s']:.1f} img/s")
    return rows


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="LentiTracker FLAME2020 student tracker (local)")
    ap.add_argument("--res", type=int, choices=[224, 512], default=224,
                    help="224 = delivered model, 512 = A/B arm")
    ap.add_argument("--input", default=None, help="image | folder | video | webcam index")
    ap.add_argument("--out", default=None, help="output folder (jsonl + overlay.mp4)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--detector", choices=["fan", "mediapipe"], default="fan")
    ap.add_argument("--bbox-scale", type=float, default=LOCAL_BBOX_SCALE,
                    help=f"{LOCAL_BBOX_SCALE} = locally calibrated (default); "
                         f"{TEACHER_BBOX_SCALE} = the teacher's literal value")
    ap.add_argument("--bbox", choices=["first", "per-frame"], default="first",
                    help="first = freeze the box on the first frame (what the teacher did)")
    ap.add_argument("--shape", default="mean", help="mean | row:N | npy:<file>")
    ap.add_argument("--compile", action="store_true", help="torch.compile the backbone")
    ap.add_argument("--bench", action="store_true", help="network-forward benchmark only")
    ap.add_argument("--bench-batches", type=int, nargs="*", default=None)
    ap.add_argument("--bench-flame", action="store_true", help="include FLAME decode in --bench")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--warmup", type=int, default=5,
                    help="warm-up iterations before timing (cuDNN autotune, lazy allocs)")
    ap.add_argument("--no-verts", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="re-enable cuDNN autotuning + TF32 (faster, but the last "
                         "bits then change from process to process)")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    if args.fast:
        set_reproducible(False)

    tk = Tracker(args.res, ckpt=args.ckpt, device=args.device, detector=args.detector,
                 bb_scale=args.bbox_scale, shape=args.shape, compile_model=args.compile)

    if args.bench:
        bs = args.bench_batches or ([1, 128] if args.res == 224 else [1, 64])
        if tk.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows = bench_forward(tk, bs, with_flame=args.bench_flame)
        if tk.device.type == "cuda":
            print(f"[bench] peak GPU mem = {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            f = Path(args.out) / f"bench_res{args.res}.json"
            f.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"[bench] wrote {f}")
        return

    if not args.input:
        ap.error("--input is required unless --bench")

    kind, frames = frames_from(args.input)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Warm up cuDNN autotuning / lazy allocations so the first real frame is not
    # charged 12 s of setup (it otherwise dominates P95).  The detector is run
    # ONCE: on a 2200x3208 frame SFD costs ~0.7 s (it returns 7 candidate faces
    # on this footage and the 68-landmark net then runs on all of them, ~0.95 s
    # total), so re-detecting on every warm-up iteration would waste ~4 s.
    frames0 = [f for _, f in frames if f is not None][:1]
    if frames0:
        lm0 = tk.detector.landmarks(frames0[0])
        for _ in range(args.warmup):
            tk.track_bgr(frames0[0], lmks=lm0, with_verts=not args.no_verts)
        if args.warmup:
            print(f"[warmup] {args.warmup} iterations done", flush=True)

    jsonl = open(out_dir / "tracks.jsonl", "w", encoding="utf-8") if out_dir else None
    writer = None
    timings = defaultdict(list)
    frozen, n_ok, n_all = None, 0, 0
    t_start = time.perf_counter()

    for name, frame in frames:
        if frame is None:
            continue
        if args.max_frames and n_all >= args.max_frames:
            break
        n_all += 1
        r = tk.track_bgr(frame, lmks=frozen if args.bbox == "first" else None,
                         with_verts=not args.no_verts)
        if not r["detected"]:
            print(f"[warn] {name}: no face detected", flush=True)
            continue
        if args.bbox == "first" and frozen is None:
            frozen = r["lmks"]
        n_ok += 1
        for k in ("total_ms", "detect_ms", "net_ms", "flame_ms", "forward_ms"):
            timings[k].append(r["timings"][k])
        if jsonl:
            jsonl.write(json.dumps({"frame": name, **tk.to_jsonable(r)}, ensure_ascii=False) + "\n")
        if out_dir:
            vis = draw_overlay(frame, r)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            writer.write(vis)

    if writer:
        writer.release()
    if jsonl:
        jsonl.close()
    wall = time.perf_counter() - t_start

    if timings["total_ms"]:
        det = np.asarray(timings["detect_ms"])
        net = np.asarray(timings["net_ms"])
        flm = np.asarray(timings["flame_ms"])
        fwd = np.asarray(timings["forward_ms"])
        tot = np.asarray(timings["total_ms"])
        print(f"\n[run] kind={kind} frames={n_ok}/{n_all} wall={wall:.2f}s "
              f"detector_calls={tk.detector.n_calls} (mode={args.bbox})")
        print(f"[run] detect+crop+resize : {fmt_stats(det)} ms")
        print(f"[run]   net forward only  : {fmt_stats(net)} ms  "
              f"-> {1000.0 / np.percentile(net, 50):.1f} FPS (P50, network only)")
        print(f"[run]   FLAME decode      : {fmt_stats(flm)} ms")
        print(f"[run] forward(+FLAME)     : {fmt_stats(fwd)} ms  "
              f"-> {1000.0 / np.percentile(fwd, 50):.1f} FPS (P50)")
        print(f"[run] end to end          : {fmt_stats(tot)} ms  "
              f"-> {1000.0 / np.percentile(tot, 50):.1f} FPS (P50)")
        if args.bbox == "first":
            print("[run] NOTE bbox=first: the detector ran once and the box is frozen, so the "
                  "numbers above\n"
                  "      describe crop+network only.  Re-detecting every frame costs ~0.95 s "
                  "on a\n"
                  "      2200x3208 frame (tools/fan_stages.py); pass --bbox per-frame to "
                  "measure it.")
        if out_dir:
            (out_dir / "summary.json").write_text(json.dumps({
                "res": args.res, "input": args.input, "kind": kind, "frames": n_ok,
                "detector": args.detector, "bbox_mode": args.bbox,
                "bbox_scale": tk.bb_scale, "wall_s": round(wall, 3),
                "detect_ms": fmt_stats(det), "net_ms": fmt_stats(net),
                "flame_ms": fmt_stats(flm), "forward_ms": fmt_stats(fwd),
                "end2end_ms": fmt_stats(tot),
                "fps_net_P50": round(1000.0 / float(np.percentile(net, 50)), 2),
                "fps_forward_P50": round(1000.0 / float(np.percentile(fwd, 50)), 2),
                "fps_end2end_P50": round(1000.0 / float(np.percentile(tot, 50)), 2),
                "note": ("bbox=first freezes the box after one detection, so end-to-end "
                         "excludes per-frame detection (~0.95 s/frame at 2200x3208)"
                         if args.bbox == "first" else
                         "bbox=per-frame includes one full detection per frame"),
            }, indent=2), encoding="utf-8")
            print(f"[run] wrote {out_dir}/tracks.jsonl, overlay.mp4, summary.json")


if __name__ == "__main__":
    main()
