"""Build the flat label cache (ckpt/labels.npy + labels_index.json).

Reads every compact npz exactly once and stores only the fields the training
loop and the diagnostics need, as one float32 memmap with a sequence index.
Costs one pass over 62,420 frames and ~113 MB on disk.

Also writes ckpt/sequence_shapes.npy -- one 300-d *mean* shape per sequence
(float64 accumulation), plus a `shape_index` in each sequence's metadata.
That is the ``sequence_mean`` identity shape used by training and by the
default evaluation; the per-frame `shape` column stays in labels.npy for
diagnostics and for the legacy ``frame`` shape source.

Run:  python data/pack_labels.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (DATA_ROOT, LABEL_COLS, LABEL_OFFSET, LABEL_PACK_VERSION, LABELS_INDEX,
                    LABELS_PATH, LAYOUTS, SEQUENCE_SHAPES_PATH, SHAPE_DIM)
from data.dataset import _sequences_of, _seq_dir

# the compact npz fields we copy, in LABEL_COLS order (frame_id handled separately)
SOURCE_FIELDS = {
    "exp": "exp", "jaw6": "jaw", "eyes12": "eyes", "eyelids": "eyelids",
    "camera_R6": "camera_R", "camera_t": "camera_t", "shape": "shape",
    "opencv_K": "opencv_K", "opencv_R": "opencv_R", "opencv_t": "opencv_t",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=LABELS_PATH)
    ap.add_argument("--index", type=Path, default=LABELS_INDEX)
    ap.add_argument("--shapes", type=Path, default=SEQUENCE_SHAPES_PATH)
    args = ap.parse_args()

    # enumerate every (dataset, pid) that has compact labels
    sequences: list[dict] = []
    for dataset in LAYOUTS:
        base = DATA_ROOT / "compact" / dataset
        if not base.exists():
            continue
        if LAYOUTS[dataset] == "flat":
            pids = sorted(p.stem for p in base.glob("*.npz"))
        else:
            pids = sorted(p.name for p in base.iterdir() if p.is_dir())
        for pid in pids:
            for npz_path in _sequences_of(dataset, pid):
                seq = npz_path.stem
                seq_dir = _seq_dir(dataset, pid, seq)
                mica = DATA_ROOT / "identities" / dataset / pid / "identity.npy"
                sequences.append({
                    "dataset": dataset, "pid": pid, "seq": seq, "npz": str(npz_path),
                    "input_dir": str(seq_dir / "input"), "mesh_dir": str(seq_dir / "mesh"),
                    "mica": str(mica) if mica.exists() else None,
                })
    print(f"[pack] {len(sequences)} sequences", flush=True)

    total = 0
    for s in sequences:
        with np.load(s["npz"], allow_pickle=False) as z:
            s["count"] = int(z["exp"].shape[0])
        s["offset"] = total
        total += s["count"]
    print(f"[pack] {total} frames, width {sum(n for _, n in LABEL_COLS)} -> {args.out}", flush=True)

    width = sum(n for _, n in LABEL_COLS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".npy.tmp")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(total, width))
    # One 300-d identity shape per sequence. float64 accumulation is deliberate:
    # a float32 running sum over a few thousand terms is fine, but the rule in
    # this project is that anything that feeds a reported number is accumulated
    # in float64 (see the 8K-image mean bug in the user notes).
    shapes_tmp = args.shapes.with_suffix(".npy.tmp")
    shapes_tmp.parent.mkdir(parents=True, exist_ok=True)
    shapes = np.lib.format.open_memmap(shapes_tmp, mode="w+", dtype=np.float32,
                                       shape=(len(sequences), SHAPE_DIM))
    t0 = time.time()
    done = 0
    for si, s in enumerate(sequences):
        with np.load(s["npz"], allow_pickle=False) as z:
            n = s["count"]
            row = np.empty((n, width), dtype=np.float32)
            for name, src in SOURCE_FIELDS.items():
                a, b = LABEL_OFFSET[name]
                v = np.asarray(z[src], dtype=np.float32).reshape(n, b - a)
                row[:, a:b] = v
            a, b = LABEL_OFFSET["frame_id"]
            fid = np.asarray(z["frame_id"], dtype=np.float32).reshape(n, b - a) if "frame_id" in z \
                else np.arange(n, dtype=np.float32).reshape(n, b - a)
            row[:, a:b] = fid
            shapes[si] = np.asarray(z["shape"], dtype=np.float64).mean(axis=0).astype(np.float32)
        s["shape_index"] = si
        arr[s["offset"]:s["offset"] + n] = row
        done += n
        if si % 1000 == 0:
            print(f"[pack] {si}/{len(sequences)} seq, {done}/{total} frames, "
                  f"{time.time() - t0:.0f}s", flush=True)
    arr.flush()
    del arr
    tmp.replace(args.out)
    shapes.flush()
    del shapes
    shapes_tmp.replace(args.shapes)
    args.index.write_text(json.dumps({
        "version": LABEL_PACK_VERSION, "n": total, "width": width,
        "n_sequences": len(sequences), "shape_dim": SHAPE_DIM,
        "shape_aggregation": "sequence_mean",
        "cols": {k: list(v) for k, v in LABEL_OFFSET.items()},
        "sequences": sequences,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"[pack] done in {time.time() - t0:.0f}s -> {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB), shapes {args.shapes} "
          f"({args.shapes.stat().st_size / 1e6:.1f} MB), index {args.index}", flush=True)


if __name__ == "__main__":
    main()
