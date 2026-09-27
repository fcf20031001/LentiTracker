"""Pre-decode every frame once into a flat uint8 memmap, and time the read.

Why: training reads 512^2 PNGs off a FUSE-mounted NTFS volume. Measured on a
random 4096-frame sample the loader sustains ~510 img/s, but walking the full
train list in `records` order sometimes collapses to ~55 img/s, and the collapse
is not explained by worker count, sampler, augmentation or OMP threads -- it
tracks *which files* happen to be touched. This script removes the variable
entirely: decode once, sequentially, into one contiguous array.

It also records per-frame read/decode time, which is the only reliable way to
point at the offending identities/directories rather than guessing.

Usage:
    python data/cache_images.py --resolution 224 --dest /dev/shm/lt_img/img224_u8.npy
    python data/cache_images.py --resolution 512 --dest /mnt/sdb6/pzy/lentitracker/cache/img512_u8.npy
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from config import ROOT
from data.dataset import LabelStore, build_records
from data.split import load_or_create_split

SPLIT_PATH = ROOT / "ckpt" / "split.json"
_G: dict = {}


def _init(path: str, res: int):
    _G["path"] = path
    _G["res"] = res
    _G["arr"] = np.load(path, mmap_mode="r+")


def _work(item):
    i, image_path, res = item
    t0 = time.perf_counter()
    try:
        with open(image_path, "rb") as f:
            b = f.read()
    except OSError:
        return i, 0.0, 0.0, False
    t1 = time.perf_counter()
    try:
        with Image.open(io.BytesIO(b)) as raw:
            im = raw.convert("RGB")
            if im.size != (res, res):
                im = im.resize((res, res), Image.Resampling.BILINEAR)
            _G["arr"][i] = np.asarray(im, dtype=np.uint8)
    except Exception:
        return i, t1 - t0, 0.0, False
    t2 = time.perf_counter()
    return i, (t1 - t0) * 1e3, (t2 - t1) * 1e3, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", type=int, choices=[224, 512], required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="cache only the first N frames")
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    res = args.resolution
    store = LabelStore()
    n_total = len(store)

    print(f"[cache] building the record set for every split", flush=True)
    records = []
    for split in ("train", "val", "test_cross"):
        try:
            records += build_records(split, split_json=SPLIT_PATH, store=store)
        except KeyError as e:
            print(f"  [warn] {e}", flush=True)
    if args.limit:
        records = records[:args.limit]
    print(f"[cache] {len(records)} frames with an image, n_total_labels={n_total}", flush=True)

    if dest.exists():
        dest.unlink()
    arr = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8,
                                    shape=(n_total, res, res, 3))
    arr.flush()
    del arr

    work = [(r.label_index, r.image_path, res) for r in records]
    by_index = {r.label_index: r for r in records}
    # ntfs-3g (fuseblk) serves reads from a single userspace daemon, so extra
    # workers do not add throughput -- what they do add is seek spread. Sorting
    # the work list by path keeps each chunk inside one directory, which is the
    # only thing that measurably helps on this volume.
    work.sort(key=lambda w: w[1])

    t0 = time.perf_counter()
    read_ms, dec_ms, bad = {}, {}, []
    done = 0
    with mp.Pool(args.workers, initializer=_init, initargs=(str(dest), res)) as pool:
        for i, rms, dms, ok in pool.imap(_work, work, chunksize=8):
            done += 1
            if not ok:
                bad.append(i)
            read_ms[i] = rms
            dec_ms[i] = dms
            if done % 5000 == 0:
                el = time.perf_counter() - t0
                print(f"  {done}/{len(work)}  {el:.0f}s  {done/el:.0f} img/s  "
                      f"({done*res*res*3/el/2**20:.0f} MiB/s)", flush=True)
    dt = time.perf_counter() - t0

    valid = np.zeros(n_total, dtype=np.uint8)
    for i in read_ms:
        if i not in bad:
            valid[i] = 1
    np.save(str(dest) + ".valid.npy", valid)
    sizes = dest.stat().st_size

    # ---- where did the time go ---------------------------------------------
    idx = sorted(read_ms)
    r = np.array([read_ms[i] for i in idx])
    d = np.array([dec_ms[i] for i in idx])
    per_pid: dict[str, list] = defaultdict(list)
    per_dir: dict[str, list] = defaultdict(list)
    for i in idx:
        rec = by_index.get(i)
        if rec is None:
            continue
        per_pid[rec.pid].append(read_ms[i] + dec_ms[i])
    slow_pid = sorted(((np.mean(v), k, len(v)) for k, v in per_pid.items()), reverse=True)[:15]

    # directories of the worst 200 frames
    worst = sorted(idx, key=lambda i: read_ms[i] + dec_ms[i], reverse=True)[:200]
    worst_dirs: dict[str, int] = defaultdict(int)
    for i in worst:
        rec = by_index.get(i)
        if rec:
            worst_dirs[str(Path(rec.image_path).parent)] += 1
            per_dir[str(Path(rec.image_path).parent)].append(read_ms[i] + dec_ms[i])

    report = {
        "resolution": res, "dest": str(dest), "bytes": sizes,
        "frames_cached": int(valid.sum()), "frames_requested": len(work),
        "read_failed": len(bad), "seconds": round(dt, 1),
        "img_per_s": round(len(work) / dt, 1),
        "read_ms": {"mean": float(r.mean()), "P50": float(np.percentile(r, 50)),
                    "P90": float(np.percentile(r, 90)), "P99": float(np.percentile(r, 99)),
                    "max": float(r.max())},
        "decode_ms": {"mean": float(d.mean()), "P50": float(np.percentile(d, 50)),
                      "P90": float(np.percentile(d, 90)), "P99": float(np.percentile(d, 99)),
                      "max": float(d.max())},
        "total_ms": {"mean": float((r + d).mean()), "P50": float(np.percentile(r + d, 50)),
                     "P90": float(np.percentile(r + d, 90)), "P99": float(np.percentile(r + d, 99))},
        "slowest_identities": [{"pid": k, "mean_ms": round(m, 2), "n": n} for m, k, n in slow_pid],
        "worst200_dirs": sorted(({"dir": k, "n": v, "mean_ms": round(float(np.mean(per_dir[k])), 2)}
                                 for k, v in worst_dirs.items()),
                                key=lambda x: -x["n"])[:15],
        "read_share": round(float(r.sum() / (r.sum() + d.sum())), 3),
    }
    tag = args.tag or f"res{res}"
    out = ROOT / "ckpt" / f"cache_report_{tag}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[cache] {report['frames_cached']} frames, {sizes/2**30:.2f} GiB in {dt:.0f}s "
          f"({report['img_per_s']:.0f} img/s, {(r+d).mean():.1f} ms/frame)", flush=True)
    print(f"[cache] read share of the cost: {report['read_share']*100:.0f}%  "
          f"(read P50 {report['read_ms']['P50']:.1f} / P99 {report['read_ms']['P99']:.1f} ms, "
          f"decode P50 {report['decode_ms']['P50']:.1f} ms)", flush=True)
    print("[cache] slowest identities:", json.dumps(report["slowest_identities"][:8]), flush=True)
    print("[cache] worst-200 frame directories:", flush=True)
    for w in report["worst200_dirs"][:8]:
        print(f"    {w['n']:4d} frames  mean {w['mean_ms']:7.1f} ms  {w['dir']}", flush=True)
    print(f"[wrote] {out}", flush=True)


if __name__ == "__main__":
    main()
