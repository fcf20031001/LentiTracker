"""Configuration for the FLAME2020 student tracker (A/B: 224 vs 512).

Self contained. Every mutable artifact goes below ROOT (which lives on the data
disk /mnt/sdb6) -- never to /home or / because the system disk only has ~9 GB.

Key facts baked in here (all verified on the server 2026-09-25):
  * FLAME2020 pkl has NO eyelid blendshapes; the real ones live in
    third_party/metrical-tracker/flame/blendshapes/{l,r}_eyelid.npy.
  * compact/nersemble_v2_front/<pid>/<seq>.npz   (nested, 417 identities)
    compact/insta/<name>.npz                    (FLAT, 3 identities)
    raw/<ds>/<pid>/<seq>/input/*.png            (nested)
    raw/<ds>/<name>/input/*.png                 (flat: pid == seq == name)
  * Teacher cfg was bbox_scale 2.5 / image_size 512 / fps 1.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE = Path(os.environ.get("LENTITRACKER_BASE", "/mnt/sdb6/pzy/lentitracker"))
ROOT = Path(os.environ.get("LENTITRACKER_MODEL_ROOT", str(BASE / "model")))
DATA_ROOT = Path(os.environ.get("LENTITRACKER_DATA_ROOT", str(BASE / "teacher_data/flame2020/metrical")))
ASSET_ROOT = Path(os.environ.get("LENTITRACKER_ASSET_ROOT", str(BASE / "assets")))
THIRD_PARTY = Path(os.environ.get("LENTITRACKER_THIRD_PARTY", str(BASE / "third_party")))

FLAME_MODEL = ASSET_ROOT / "flame2020" / "generic_model.pkl"
FLAME_MASKS = ASSET_ROOT / "flame2020" / "FLAME_masks.pkl"
SMIRK_WEIGHTS = ASSET_ROOT / "smirk" / "SMIRK_em1.pt"
METRICAL_TRACKER = THIRD_PARTY / "metrical-tracker"


def _eyelid_path(name: str) -> Path:
    """Resolve an eyelid blendshape.

    Canonically these live inside a metrical-tracker clone
    (`third_party/metrical-tracker/flame/blendshapes/`).  For a self-contained
    deployment we also accept them next to the FLAME model
    (`assets/flame2020/`), which is what `assets/README.md` and
    `scripts/download_assets.py` set up and what `.gitignore` excludes.

    The clone wins when both are present, so the numbers are bit-identical on
    the machine the model was trained on.
    """
    in_clone = METRICAL_TRACKER / "flame" / "blendshapes" / name
    if in_clone.exists():
        return in_clone
    return ASSET_ROOT / "flame2020" / name


FLAME_EYELID_L = _eyelid_path("l_eyelid.npy")
FLAME_EYELID_R = _eyelid_path("r_eyelid.npy")

# compact/<dataset> layout: "nested" == <pid>/<seq>.npz, "flat" == <name>.npz
LAYOUTS = {"nersemble_v2_front": "nested", "insta": "flat"}

SPLIT_VERSION = 2

# --------------------------------------------------------------------------- #
# Flat label cache (ckpt/labels.npy)
#
# Why this exists: the sampler jumps between ~9.2k npz files, and an npz member
# is not seekable, so reading labels straight from npz re-reads a whole file
# (up to 8 MB with the unused tex/sh fields). The pack is a single float32
# memmap of the fields we actually use -- but note it lives on the same spinning
# disk, so a miss still costs a seek. Warm it early; it is only 112 MB.
# --------------------------------------------------------------------------- #
LABEL_COLS = [
    ("exp", 100),        # 0
    ("jaw6", 6),         # 100   raw 6D
    ("eyes12", 12),      # 106   two raw 6D
    ("eyelids", 2),      # 118
    ("camera_R6", 6),    # 120   raw 6D (world->camera)
    ("camera_t", 3),     # 126   metres
    ("shape", 300),      # 129
    ("opencv_K", 9),     # 429
    ("opencv_R", 9),     # 438
    ("opencv_t", 3),     # 447
    ("frame_id", 1),     # 450
]
LABEL_WIDTH = sum(n for _, n in LABEL_COLS)
LABEL_OFFSET = {}
_o = 0
for _n, _w in LABEL_COLS:
    LABEL_OFFSET[_n] = (_o, _o + _w)
    _o += _w

LABELS_PATH = ROOT / "ckpt" / "labels.npy"
LABELS_INDEX = ROOT / "ckpt" / "labels_index.json"
# v2 adds `shape_index` per sequence + ckpt/sequence_shapes.npy (see pack_labels.py)
LABEL_PACK_VERSION = 2

# --------------------------------------------------------------------------- #
# Identity shape: how the 300-d shape vector is supplied for a frame
#
# Why this exists: v1 quietly returned the *per-frame* `shape` column for every
# frame, so the "each sequence gets one identity shape" protocol was never
# actually in force. The compact teacher labels carry a shape per frame, and
# per-frame shape is (a) not what a deployment registration produces and
# (b) noise the student should not be asked to predict. So:
#   sequence_mean  -- mean of the sequence's per-frame shapes. Training default.
#   sequence_first -- the sequence's frame-0 shape (cheap ablation).
#   mica           -- MICA registration output; deployment-shaped, eval only.
#   frame          -- the raw per-frame column. Legacy / diagnostics only.
# There is NO silent fallback: asking for a source that is unavailable raises.
# --------------------------------------------------------------------------- #
SEQUENCE_SHAPES_PATH = ROOT / "ckpt" / "sequence_shapes.npy"
SHAPE_SOURCES = ("sequence_mean", "sequence_first", "mica", "frame")

# The pretraining image normalisation is deliberately NOT ImageNet: SMIRK's own
# loader only divides by 255, and the teacher labels were produced with that
# convention (see README "Deliberate deviations"), so we do the same.

# --------------------------------------------------------------------------- #
# Pre-decoded image cache (see data/cache_images.py)
#
# Root cause of the data-supply problem (measured 2026-09-25, do not re-derive):
# /mnt/sdb6 sits on /dev/sdb, a Seagate ST2000VX000 (lsblk ROTA=1, spinning).
# A cold read of one 338 KiB crop costs ~200 ms (~1.7 MB/s) because the 62,420
# crops are scattered over 9,242 directories, so every file pays a seek. Warm
# reads out of page cache cost 0.27 ms -- a 700x gap. It is NOT FUSE bandwidth
# and NOT lack of parallelism: the 12-worker build ran at 59 img/s while a
# single warm worker does 3720 img/s. So the fix is to touch every file once and
# keep the pixels in a contiguous, sequentially-readable array.
#
# Caveat that shapes what this is worth: decoding a 512 PNG crop down to 224 is
# ~5-6.7 ms of CPU per frame, which is the same with or without the cache. The
# cache therefore buys (a) a cheap epoch 1 instead of a ~17 min cold crawl and
# (b) immunity to page-cache eviction. It does NOT raise the steady-state
# ceiling; that ceiling is the 8 loader workers, ~450-600 img/s at 224.
#   224: 8.75 GiB
#   512: 49.1 GiB  -> only worth it if 512 turns out data bound (GPU wants 93
#                     img/s there, which cold HDD reads roughly miss)
#
# Keep it on the data disk, NOT in /dev/shm: a /dev/shm copy built at 13:29 was
# gone by 22:31 on a box that had not rebooted.
# --------------------------------------------------------------------------- #
IMG_CACHE = {
    224: Path(os.environ.get("LENTITRACKER_IMG_CACHE_224",
                             str(BASE / "cache" / "img224_u8.npy"))),
    512: Path(os.environ.get("LENTITRACKER_IMG_CACHE_512",
                             str(BASE / "cache" / "img512_u8.npy"))),
}


def image_cache_for(resolution: int) -> Path:
    return IMG_CACHE[resolution]

# Reported output vector layout (126 dims):
#   exp 100 | jaw 6 | eyes 12 | eyelids 2 | head_delta_aa 3 | head_trans 3
OUT_DIMS = {"exp": 100, "jaw": 6, "eyes": 12, "eyelids": 2, "head_rot": 3, "head_trans": 3}
# The subset that is standardised and regressed as a single Huber term.
PARAM_DIMS = 120  # exp + jaw + eyes + eyelids
# FLAME2020 identity shape dimension (shapedirs[:, :, :300])
SHAPE_DIM = 300


@dataclass
class Config:
    resolution: int = 224
    batch_size: int = 128
    epochs: int = 4
    num_workers: int = 8
    seed: int = 20260925
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.10
    grad_clip: float = 5.0
    amp: bool = False
    # loss weights
    param_weight: float = 1.0
    rot_weight: float = 0.5
    geom_weight: float = 0.2
    eyelid_weight: float = 0.2
    trans_weight: float = 0.2    # camera_t is observable (see README: the teacher
                                 # crops the whole sequence with the FIRST frame's box)
    # Region-weighted canonical geometry (supervisor round-2, stage B).
    # Off by default so that every number produced before 2026-09-26 keeps its
    # meaning: with region_geometry=False the geometry term is the original
    # expression, unchanged and bitwise identical.
    region_geometry: bool = False
    lip_region_weight: float = 3.0      # FLAME_masks["lips"]
    eye_region_weight: float = 1.5      # FLAME_masks["eye_region"]
    # diagnostics
    log_every: int = 50
    max_steps: int = 0           # >0 only for smoke tests
    tag: str = ""
    # identity shape protocol -- must match between train and eval (see SHAPE_SOURCES)
    shape_source: str = "sequence_mean"
    image_cache: Path | None = None   # filled by config_for_resolution()

    @property
    def run_name(self) -> str:
        name = f"res{self.resolution}" + ("_bf16" if self.amp else "")
        return f"{name}_{self.tag}" if self.tag else name

    @property
    def run_dir(self) -> Path:
        return ROOT / "ckpt" / self.run_name

    def ensure_dirs(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "vis").mkdir(parents=True, exist_ok=True)


def check_shape_source(shape_source: str) -> str:
    """Fail loud on an unknown shape source instead of silently degrading."""
    if shape_source not in SHAPE_SOURCES:
        raise ValueError(f"shape_source must be one of {SHAPE_SOURCES}, got {shape_source!r}")
    return shape_source


def config_for_resolution(resolution: int, *, amp: bool | None = None,
                          shape_source: str | None = None) -> Config:
    if resolution not in (224, 512):
        raise ValueError(f"resolution must be 224 or 512, got {resolution}")
    cfg = Config(
        resolution=resolution,
        batch_size=128 if resolution == 224 else 64,
        # bf16 is required at 512: fp32 batch=64 needs 13.2 of 16 GB.
        amp=(resolution == 512) if amp is None else amp,
        shape_source=check_shape_source(shape_source) if shape_source else Config.shape_source,
        image_cache=image_cache_for(resolution),
    )
    cfg.ensure_dirs()
    return cfg
