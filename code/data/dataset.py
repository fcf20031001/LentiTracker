"""Frame index, label decoding, image loading, identity-balanced sampling, stats.

Labels come from the flat memmap built by `data/pack_labels.py`
(`ckpt/labels.npy`), NOT from the compact npz files: the sampler jumps between
~9.2k npz files and an npz member is not seekable, so reading labels straight
from npz re-reads a whole file (up to 8 MB, including the unused tex/sh fields)
per sample.

Images are read from the pre-decoded uint8 cache built by `data/cache_images.py`
(`RawImageCache`) when one is present, and fall back to opening the PNG
otherwise.

Storage note, measured 2026-09-25 and *not* what the earlier comments claimed:
/mnt/sdb6 is /dev/sdb, a Seagate ST2000VX000 with `lsblk ROTA=1` -- a spinning
disk. The 62,420 crops are spread over 9,242 directories, so a cold read of one
318 KiB PNG costs ~200 ms (1.7 MB/s, i.e. a seek), while a page-cache hit costs
0.27 ms: a 700x gap. It is NOT FUSE bandwidth -- the volume is ntfs-3g, but a
tmpfs control on the same file set ran at the same speed, and adding workers
makes things *worse* (12 workers: 59 img/s; one sequential thread: 126-180
files/s). Hence `warm_cache.py`: touch every file once in path order before
training. The pre-decoded cache is optional and only buys a cheap first epoch.
"""
from __future__ import annotations

import io
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import (DATA_ROOT, LABELS_INDEX, LABELS_PATH, LABEL_OFFSET, LAYOUTS, PARAM_DIMS,
                    SEQUENCE_SHAPES_PATH, SHAPE_DIM, Config, check_shape_source)
from .split import load_or_create_split

EPS = 1e-8


# --------------------------------------------------------------------------- #
# rotation helpers (numpy, used for label decoding only)
# --------------------------------------------------------------------------- #
def rotation_6d_to_matrix(x: np.ndarray) -> np.ndarray:
    """Gram-Schmidt decode of an unnormalised 6D rotation (torch3d convention)."""
    x = np.asarray(x, dtype=np.float64)
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), EPS)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), EPS)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-1)


def matrix_to_rotation_6d(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    return r[..., :, :2].reshape(*r.shape[:-2], 6)


def matrix_to_axis_angle(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    cos = np.clip((np.trace(r, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos)
    vec = np.stack([r[..., 2, 1] - r[..., 1, 2],
                    r[..., 0, 2] - r[..., 2, 0],
                    r[..., 1, 0] - r[..., 0, 1]], axis=-1)
    sin = np.sin(theta)
    scale = np.where(theta < 1e-5, 0.5 + theta * theta / 12.0,
                     theta / np.maximum(2.0 * np.abs(sin), 1e-12))
    return vec * scale[..., None]


def project_rotation(m: np.ndarray) -> np.ndarray:
    """Closest rotation matrix to m (chordal mean / orthonormalisation)."""
    u, _, vt = np.linalg.svd(np.asarray(m, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def project(verts: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """OpenCV pinhole projection of (V,3) world points -> (V,2) pixels."""
    cam = np.asarray(verts, dtype=np.float64) @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)[None, :]
    uv = cam[:, :2] / np.maximum(cam[:, 2:3], 1e-6)
    K = np.asarray(K, dtype=np.float64)
    return uv @ K[:2, :2].T + K[:2, 2][None, :]


# --------------------------------------------------------------------------- #
# label decoding
# --------------------------------------------------------------------------- #
def _sl(row: np.ndarray, name: str) -> np.ndarray:
    a, b = LABEL_OFFSET[name]
    return np.asarray(row[a:b], dtype=np.float32)


def decode_labels(row: np.ndarray) -> dict[str, Any]:
    """Decode one packed label row into training targets + diagnostic extras.

    Convention (verified against third_party/metrical-tracker/flame/FLAME.py):
      * the FLAME mesh lives in canonical space with the head at the origin;
      * `camera_R` (unnormalised 6D) is the world->camera rotation, so
        `camera_R.T` is the head orientation expressed in the camera frame;
      * `camera_t` is the head position in the camera frame, in metres.
    """
    exp = _sl(row, "exp")
    shape = _sl(row, "shape")
    jaw_r = rotation_6d_to_matrix(_sl(row, "jaw6")).astype(np.float32)
    eyes_r = rotation_6d_to_matrix(_sl(row, "eyes12").reshape(2, 6)).astype(np.float32)
    cam_r = rotation_6d_to_matrix(_sl(row, "camera_R6"))
    head_r = cam_r.T.astype(np.float32)
    t = _sl(row, "camera_t")
    eyelids = _sl(row, "eyelids")
    # The standardised regression target is the 120-d *face* part only: the head
    # rotation is regressed as a delta from a fixed base rotation and the
    # translation is separately weighted (see losses.py).
    params = np.concatenate([
        exp, matrix_to_rotation_6d(jaw_r), matrix_to_rotation_6d(eyes_r).reshape(-1), eyelids,
    ]).astype(np.float32)
    return {
        "exp": exp, "shape": shape,
        "jaw_r": jaw_r, "eyes_r": eyes_r, "eyelids": eyelids,
        "head_r": head_r, "translation": t, "params": params,
        "opencv_K": _sl(row, "opencv_K").reshape(3, 3).astype(np.float64),
        "opencv_R": _sl(row, "opencv_R").reshape(3, 3).astype(np.float64),
        "opencv_t": _sl(row, "opencv_t").astype(np.float64),
        "camera_R": cam_r.astype(np.float64),
        "camera_t": t.astype(np.float64),
        "frame_id": int(round(float(row[LABEL_OFFSET["frame_id"][0]]))),
    }


class LabelStore:
    """Flat label table (ckpt/labels.npy) + labels_index.json.

    Loaded fully into RAM by default. The table is only 112 MB, and it lives on
    the same *spinning* disk as the crops (see the note in config.py), so an
    mmap would cost 1-2 cold page faults per sample -- one 4 KiB page read per
    frame, scattered across the file, which shows up as ~30% iowait in `top`
    even when every crop is already in page cache. 112 MB resident is free.

    Set LENTITRACKER_LABELS_MMAP=1 to go back to a memmap (e.g. for one-off
    scripts that only touch a few thousand rows).
    """

    def __init__(self, path: Path = LABELS_PATH, index_path: Path = LABELS_INDEX,
                 shapes_path: Path = SEQUENCE_SHAPES_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found -- run `PYTHONPATH=. python data/pack_labels.py` first")
        self.path = Path(path)
        if os.environ.get("LENTITRACKER_LABELS_MMAP") == "1":
            self.arr = np.load(self.path, mmap_mode="r")
        else:
            self.arr = np.load(self.path)          # 112 MB, keep it resident
        self.index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        self.sequences = self.index["sequences"]
        # Per-sequence identity shapes (ckpt/sequence_shapes.npy, N_seq x 300).
        # Optional on disk -- a v1 pack has no such file -- but any *use* of
        # sequence_mean/sequence_first without it raises rather than degrading.
        self.shapes_path = Path(shapes_path)
        self.sequence_shapes = np.load(self.shapes_path) if self.shapes_path.exists() else None
        if self.sequence_shapes is not None:
            if self.sequence_shapes.shape != (len(self.sequences), SHAPE_DIM):
                raise ValueError(
                    f"{self.shapes_path} has shape {self.sequence_shapes.shape}, expected "
                    f"{(len(self.sequences), SHAPE_DIM)} -- re-run data/pack_labels.py")

    def __len__(self) -> int:
        return int(self.arr.shape[0])

    def row(self, i: int) -> np.ndarray:
        return np.asarray(self.arr[i], dtype=np.float32)

    def decode(self, i: int) -> dict[str, Any]:
        return decode_labels(self.row(i))

    def shape_for_index(self, shape_index: int) -> np.ndarray:
        if self.sequence_shapes is None:
            raise FileNotFoundError(
                f"{self.shapes_path} not found -- sequence shape sources need the v2 label "
                f"pack; re-run `PYTHONPATH=. python data/pack_labels.py`")
        if not 0 <= shape_index < len(self.sequence_shapes):
            raise IndexError(f"shape_index {shape_index} out of range "
                             f"(0..{len(self.sequence_shapes) - 1})")
        return np.asarray(self.sequence_shapes[shape_index], dtype=np.float32)


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FrameRecord:
    dataset: str
    pid: str
    seq: str
    label_index: int
    frame_id: int
    image_path: str
    mesh_path: str | None
    mica_shape_path: str | None
    split: str
    shape_index: int = -1     # index into ckpt/sequence_shapes.npy (sequence_mean source)
    seq_offset: int = -1      # global label row of this sequence's frame 0 (sequence_first)


def _sequences_of(dataset: str, pid: str) -> list[Path]:
    """compact npz paths for one identity, honouring nested vs flat layouts."""
    base = DATA_ROOT / "compact" / dataset
    if LAYOUTS.get(dataset) == "flat":
        p = base / f"{pid}.npz"
        return [p] if p.exists() else []
    return sorted((base / pid).glob("*.npz"))


def _seq_dir(dataset: str, pid: str, seq: str) -> Path:
    """raw output directory for one sequence."""
    base = DATA_ROOT / "raw" / dataset
    if LAYOUTS.get(dataset) == "flat":
        return base / pid
    return base / pid / seq


def build_records(split: str, *, split_json: Path | None = None,
                  store: LabelStore | None = None,
                  datasets: list[str] | None = None) -> list[FrameRecord]:
    splits = load_or_create_split(out_path=split_json)
    if split not in splits:
        raise KeyError(f"split '{split}' not in {sorted(splits)}")
    store = store or LabelStore()
    wanted: dict[str, list[str]] = splits[split]
    records: list[FrameRecord] = []
    missing_images = 0
    fids = np.asarray(store.arr[:, LABEL_OFFSET["frame_id"][0]])
    for meta in store.sequences:
        dataset, pid = meta["dataset"], meta["pid"]
        if pid not in wanted.get(dataset, []):
            continue
        if datasets and dataset not in datasets:
            continue
        input_dir = Path(meta["input_dir"])
        for i in range(meta["count"]):
            gidx = meta["offset"] + i
            fid = int(round(float(fids[gidx])))
            image = input_dir / f"{fid:05d}.png"
            if not image.exists():
                image = input_dir / f"{i:05d}.png"
            if not image.exists():
                missing_images += 1
                continue
            mesh = Path(meta["mesh_dir"]) / f"{fid:05d}.ply"
            records.append(FrameRecord(
                dataset=dataset, pid=pid, seq=meta["seq"], label_index=gidx, frame_id=fid,
                image_path=str(image), mesh_path=str(mesh) if mesh.exists() else None,
                mica_shape_path=meta.get("mica"), split=split,
                shape_index=int(meta.get("shape_index", -1)),
                seq_offset=int(meta["offset"]),
            ))
    if missing_images:
        print(f"[build_records:{split}] skipped {missing_images} frames without an image", flush=True)
    return records


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def _augment_to_tensor(im: "Image.Image", resolution: int, augment: bool) -> torch.Tensor:
    """Crop-jitter / resize / photometric tail, shared by the PNG and cache paths."""
    if augment:
        # Mild box jitter in original crop space: this is what deployment
        # detection jitter looks like, and it keeps the face inside the box.
        w, h = im.size
        scale = random.uniform(0.90, 1.0)
        cw, ch = int(w * scale), int(h * scale)
        x, y = random.randint(0, max(0, w - cw)), random.randint(0, max(0, h - ch))
        im = im.crop((x, y, x + cw, y + ch))
    if im.size != (resolution, resolution):
        im = im.resize((resolution, resolution), Image.Resampling.BILINEAR)
    if augment:
        # Photometric / compression transforms only. No horizontal flip:
        # it would swap the left/right eye and eye-lid semantics.
        if random.random() < 0.7:
            im = ImageEnhance.Brightness(im).enhance(random.uniform(0.88, 1.12))
        if random.random() < 0.7:
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.88, 1.12))
        if random.random() < 0.5:
            im = ImageEnhance.Color(im).enhance(random.uniform(0.9, 1.1))
        if random.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.15, 0.55)))
        if random.random() < 0.20:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=random.randint(65, 95))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        if random.random() < 0.12:
            w, h = im.size
            cw, ch = int(w * random.uniform(0.04, 0.12)), int(h * random.uniform(0.04, 0.12))
            x, y = random.randint(0, max(0, w - cw)), random.randint(0, max(0, h - ch))
            fill = tuple(int(v) for v in np.asarray(im, dtype=np.float64).reshape(-1, 3).mean(axis=0))
            ImageDraw.Draw(im).rectangle((x, y, x + cw, y + ch), fill=fill)
    arr = np.asarray(im, dtype=np.float32) / 255.0   # /255 only, no ImageNet stats
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _read_image(path: str, resolution: int, augment: bool) -> torch.Tensor:
    with Image.open(path) as raw:
        return _augment_to_tensor(raw.convert("RGB"), resolution, augment)


class RawImageCache:
    """Read-only uint8 memmap of pre-decoded frames, indexed by label_index.

    Built by data/cache_images.py. `valid.npy` marks the rows that were actually
    written, so a missing row can fall back to reading the PNG.
    """

    def __init__(self, path: Path | str, resolution: int):
        self.path = Path(path)
        self.resolution = resolution
        self.ok = self.path.exists()
        self._m = None
        self._valid = None
        if self.ok:
            vpath = Path(str(self.path) + ".valid.npy")
            if vpath.exists():
                self._valid = np.load(vpath, mmap_mode="r")
                self.ok = True
            else:
                self.ok = False

    def get(self, index: int):
        if not self.ok:
            return None
        if self._m is None:
            self._m = np.load(self.path, mmap_mode="r")
        return np.asarray(self._m[index]) if bool(self._valid[index]) else None



class FlameFrameDataset(Dataset):
    def __init__(self, records: list[FrameRecord], cfg, *, augment: bool = False,
                 shape_source: str | None = None, store: LabelStore | None = None,
                 image_cache: Path | str | None = None):
        self.records = records
        self.cfg = cfg
        self.augment = augment
        self.shape_source = check_shape_source(
            shape_source if shape_source is not None
            else getattr(cfg, "shape_source", Config.shape_source))
        self.store = store or LabelStore()
        self._mica_cache: dict[str, np.ndarray] = {}
        cache_path = image_cache if image_cache is not None else getattr(cfg, "image_cache", None)
        self.cache = RawImageCache(cache_path, cfg.resolution) if cache_path else None
        self._cache_hits = 0
        self._validate_shape_source()

    def _validate_shape_source(self) -> None:
        """Fail before the first epoch, not in the middle of one."""
        src = self.shape_source
        if src == "mica":
            missing = [r for r in self.records if not r.mica_shape_path]
            if missing:
                raise ValueError(
                    f"shape_source='mica' but {len(missing)}/{len(self.records)} frames have no "
                    f"MICA registration (e.g. {missing[0].dataset}/{missing[0].pid}/"
                    f"{missing[0].seq}). Refusing to silently substitute another shape.")
        elif src == "sequence_mean":
            if self.store.sequence_shapes is None:
                self.store.shape_for_index(0)      # raises with the actionable message
            bad = [r for r in self.records if r.shape_index < 0]
            if bad:
                raise ValueError(
                    f"shape_source='sequence_mean' but {len(bad)}/{len(self.records)} frames carry "
                    f"no shape_index (labels_index.json predates pack v2). "
                    f"Re-run `PYTHONPATH=. python data/pack_labels.py`.")
        elif src == "sequence_first":
            bad = [r for r in self.records if r.seq_offset < 0]
            if bad:
                raise ValueError(f"shape_source='sequence_first' but {len(bad)} frames have no "
                                 f"seq_offset; re-run data/pack_labels.py.")

    def __len__(self) -> int:
        return len(self.records)

    def shape_for(self, rec: FrameRecord, dec: dict[str, Any]) -> np.ndarray:
        """The 300-d identity shape for this frame, per ``self.shape_source``.

        There is deliberately no fallback branch: a missing artifact raises, so an
        eval can never be mislabelled as "sequence_mean" while actually scoring
        the per-frame column (which is what v1 did).
        """
        src = self.shape_source
        if src == "sequence_mean":
            return self.store.shape_for_index(rec.shape_index)
        if src == "sequence_first":
            return _sl(self.store.row(rec.seq_offset), "shape")
        if src == "mica":
            path = rec.mica_shape_path
            if not path:
                raise ValueError(f"no MICA shape for {rec.dataset}/{rec.pid}/{rec.seq}")
            s = self._mica_cache.get(path)
            if s is None:
                s = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32).reshape(-1)
                if s.shape != (SHAPE_DIM,):
                    raise ValueError(f"{path} has shape {s.shape}, expected ({SHAPE_DIM},)")
                if len(self._mica_cache) >= 512:
                    self._mica_cache.pop(next(iter(self._mica_cache)))
                self._mica_cache[path] = s
            return s
        if src == "frame":
            return dec["shape"]
        raise ValueError(f"unhandled shape_source {src!r}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        dec = self.store.decode(rec.label_index)
        image = None
        if self.cache is not None:
            buf = self.cache.get(rec.label_index)
            if buf is not None:
                image = _augment_to_tensor(Image.fromarray(buf), self.cfg.resolution,
                                           self.augment)
        if image is None:
            image = _read_image(rec.image_path, self.cfg.resolution, self.augment)
        return {
            "image": image,
            "params": torch.from_numpy(dec["params"]),
            "exp": torch.from_numpy(dec["exp"]),
            "shape": torch.from_numpy(self.shape_for(rec, dec)),
            "jaw_r": torch.from_numpy(dec["jaw_r"]),
            "eyes_r": torch.from_numpy(dec["eyes_r"]),
            "eyelids": torch.from_numpy(dec["eyelids"]),
            "head_r": torch.from_numpy(dec["head_r"]),
            "translation": torch.from_numpy(dec["translation"]),
            "record_index": index,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in batch[0]:
        if k == "record_index":
            out[k] = [x[k] for x in batch]
        else:
            out[k] = torch.stack([x[k] for x in batch])
    return out


def identity_balanced_sampler(records: list[FrameRecord], *, seed: int = 20260925) -> WeightedRandomSampler:
    counts: dict[tuple[str, str], int] = {}
    for r in records:
        counts[(r.dataset, r.pid)] = counts.get((r.dataset, r.pid), 0) + 1
    weights = torch.tensor([1.0 / counts[(r.dataset, r.pid)] for r in records], dtype=torch.double)
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True, generator=g)


def make_loader(dataset: FlameFrameDataset, cfg, *, train: bool) -> DataLoader:
    sampler = identity_balanced_sampler(dataset.records, seed=cfg.seed) if train else None
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size if train else max(1, min(cfg.batch_size, 64)),
        sampler=sampler, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
        drop_last=train,
        collate_fn=collate_batch,
    )


# --------------------------------------------------------------------------- #
# target statistics (single pass over the memmap)
# --------------------------------------------------------------------------- #
def compute_stats(records: list[FrameRecord], store: LabelStore | None = None,
                  *, shape_source: str = "sequence_mean") -> dict[str, Any]:
    """Target normalisation stats.

    These are computed from `params` (exp/jaw/eyes/eyelids), `head_r` and
    `translation` only -- none of which depend on the identity shape. The
    `shape_aggregation` field is still recorded so that `train.py` refuses to
    reuse a stats file produced under a different shape protocol (the geometry
    loss that consumes these numbers does depend on shape through the mesh).
    """
    store = store or LabelStore()
    n = len(records)
    s = np.zeros(PARAM_DIMS, dtype=np.float64)
    ss = np.zeros(PARAM_DIMS, dtype=np.float64)
    r_sum = np.zeros((3, 3), dtype=np.float64)
    t_sum = np.zeros(3, dtype=np.float64)
    t_ss = np.zeros(3, dtype=np.float64)
    for k, rec in enumerate(records):
        if k % 10000 == 0:
            print(f"[stats] {k}/{n}", flush=True)
        dec = store.decode(rec.label_index)
        p = dec["params"].astype(np.float64)
        s += p
        ss += p * p
        r_sum += dec["head_r"].astype(np.float64)
        tv = dec["translation"].astype(np.float64)
        t_sum += tv
        t_ss += tv * tv
    mean = s / max(n, 1)
    var = np.maximum(ss / max(n, 1) - mean * mean, 1e-12)
    std = np.sqrt(var)
    t_mean = t_sum / max(n, 1)
    t_std = np.sqrt(np.maximum(t_ss / max(n, 1) - t_mean * t_mean, 1e-12))
    r_base = project_rotation(r_sum / max(n, 1))
    return {
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
        "R_base": r_base.astype(np.float32).reshape(-1).tolist(),
        "trans_mean": t_mean.astype(np.float32).tolist(),
        "trans_std": t_std.astype(np.float32).tolist(),
        "count": int(n),
        "shape_aggregation": check_shape_source(shape_source),
    }


def stats_to_tensors(obj: dict[str, Any], device, dtype=torch.float32) -> dict[str, torch.Tensor]:
    out = {
        "mean": torch.tensor(obj["mean"], device=device, dtype=dtype),
        "std": torch.tensor(obj["std"], device=device, dtype=dtype),
    }
    if "R_base" in obj:
        out["R_base"] = torch.tensor(obj["R_base"], device=device, dtype=dtype).reshape(3, 3)
    if "trans_mean" in obj:
        out["trans_mean"] = torch.tensor(obj["trans_mean"], device=device, dtype=dtype)
        out["trans_std"] = torch.tensor(obj["trans_std"], device=device, dtype=dtype).clamp_min(1e-4)
    return out
