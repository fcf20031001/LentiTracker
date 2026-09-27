"""Training loop for the A/B resolutions (224 vs 512)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import (FLAME_MODEL, ROOT, SHAPE_SOURCES, SMIRK_WEIGHTS, Config,
                    config_for_resolution)
from data.dataset import (FlameFrameDataset, build_records, compute_stats,
                          make_loader, stats_to_tensors)
from data.split import load_or_create_split, summarize
from flame import FlameModel
from init_smirk import load_smirk_backbone
from losses import build_region_weights, compute_loss
from net import StudentTracker, parameter_count

SPLIT_PATH = ROOT / "ckpt" / "split.json"
STATS_PATH = ROOT / "ckpt" / "target_stats.json"


def seed_all(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_or_compute_stats(records, path: Path, *, shape_source: str) -> dict:
    """Reuse ckpt/target_stats.json only if it matches the current protocol.

    The count and R_base checks are not enough on their own: a stats file written
    under a different shape protocol would be silently reused, so the
    `shape_aggregation` tag has to match too.
    """
    if path.exists():
        obj = json.loads(path.read_text(encoding="utf-8"))
        same_shape = obj.get("shape_aggregation") == shape_source
        same_count = obj.get("count", 0) >= len(records) * 0.99
        if same_count and same_shape and "R_base" in obj:
            print(f"[stats] reusing {path} (count={obj['count']}, "
                  f"shape_aggregation={obj.get('shape_aggregation')})", flush=True)
            return obj
        print(f"[stats] {path} stale (count={obj.get('count')} vs {len(records)}, "
              f"shape_aggregation={obj.get('shape_aggregation')!r} vs {shape_source!r}) "
              f"-> recompute", flush=True)
    obj = compute_stats(records, shape_source=shape_source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    print(f"[stats] wrote {path} (count={obj['count']}, "
          f"shape_aggregation={obj['shape_aggregation']})", flush=True)
    return obj


def set_backbone_trainable(model: StudentTracker, trainable: bool) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def run_epoch(model, flame, loader, optimizer, scaler, stats, cfg, device, *,
              train: bool, epoch: int, warm_steps: int, global_step0: int = 0,
              region_weights=None):
    model.train(train)
    tot = {k: 0.0 for k in ("total", "param", "rotation", "geometry", "eyelid", "trans")}
    seen = 0
    n_bad = 0
    t_wait = 0.0      # blocked on the DataLoader iterator (worker starvation)
    t_comp = 0.0      # forward + loss + backward + step
    t_window = time.perf_counter()
    t_done = time.perf_counter()
    n_window = 0
    for step, batch in enumerate(loader):
        if train and cfg.max_steps and step >= cfg.max_steps:
            break
        t_iter = time.perf_counter()
        t_wait += t_iter - t_done
        gstep = global_step0 + step
        image = batch["image"].to(device, non_blocking=True)
        if train:
            set_backbone_trainable(model, gstep >= warm_steps)
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=bool(cfg.amp and device.type == "cuda")):
            out = model(image)
            lo = compute_loss(out, batch, stats, flame, model,
                              param_weight=cfg.param_weight, rot_weight=cfg.rot_weight,
                              geom_weight=cfg.geom_weight, eyelid_weight=cfg.eyelid_weight,
                              trans_weight=cfg.trans_weight,
                              region_geometry=cfg.region_geometry,
                              region_weights=region_weights)
        if not torch.isfinite(lo.total):
            n_bad += 1
            if train:
                optimizer.zero_grad(set_to_none=True)
            t_done = time.perf_counter()
            continue
        if train:
            if scaler.is_enabled():
                scaler.scale(lo.total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                lo.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
        n = image.shape[0]
        seen += n
        # one sync for all six scalars instead of six
        vals = torch.stack([getattr(lo, k).detach().float().reshape(())
                            for k in tot]).tolist()
        for k, v in zip(tot, vals):
            tot[k] += v * n
        t_done = time.perf_counter()
        t_comp += t_done - t_iter
        n_window += 1
        if train and cfg.log_every and step % cfg.log_every == 0:
            lr = optimizer.param_groups[0]["lr"]
            dt = t_done - t_window
            k = max(n_window, 1)
            print(f"  e{epoch} step {step}/{len(loader)} "
                  f"loss={vals[0]:.4f} param={vals[1]:.4f} "
                  f"rot={vals[2]:.4f} geom={vals[3]:.2f}mm "
                  f"lr={lr:.2e} {n*k / max(dt, 1e-9):.1f} img/s "
                  f"[wait {t_wait/k*1000:.0f}ms/step, comp {t_comp/k*1000:.0f}ms/step]",
                  flush=True)
            t_window = time.perf_counter()
            t_wait = 0.0
            t_comp = 0.0
            n_window = 0
    if n_bad:
        print(f"  [warn] {n_bad} non-finite batches skipped", flush=True)
    frames = max(seen, 1)
    return {k: v / frames for k, v in tot.items()} | {"frames": seen}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", type=int, choices=[224, 512], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--amp", action="store_true", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="per epoch; smoke tests only")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--tag", type=str, default=None, help="suffix for the output directory")
    ap.add_argument("--shape-source", type=str, default=Config.shape_source,
                    choices=list(SHAPE_SOURCES),
                    help="identity shape protocol; must match between train and eval")
    ap.add_argument("--region-geometry", action="store_true", default=None,
                    help="weight the canonical geometry term by FLAME region (lips/eyes)")
    ap.add_argument("--lip-region-weight", type=float, default=None)
    ap.add_argument("--eye-region-weight", type=float, default=None)
    args = ap.parse_args()

    cfg = config_for_resolution(args.resolution, amp=args.amp, shape_source=args.shape_source)
    for k, v in [("epochs", args.epochs), ("batch_size", args.batch_size),
                 ("num_workers", args.workers), ("max_steps", args.max_steps),
                 ("log_every", args.log_every), ("lr", args.lr),
                 ("region_geometry", args.region_geometry),
                 ("lip_region_weight", args.lip_region_weight),
                 ("eye_region_weight", args.eye_region_weight)]:
        if v is not None:
            setattr(cfg, k, v)
    if args.tag:
        cfg.tag = args.tag
    cfg.ensure_dirs()
    seed_all(cfg.seed)
    print(f"[cfg] {json.dumps(vars(cfg), default=str)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_or_create_split(cfg.seed, out_path=SPLIT_PATH)
    print(f"[split] {json.dumps(summarize(split), ensure_ascii=False)}", flush=True)

    train_records = build_records("train", split_json=SPLIT_PATH)
    val_records = build_records("val", split_json=SPLIT_PATH)
    print(f"[data] train={len(train_records)} val={len(val_records)}", flush=True)

    stats_obj = load_or_compute_stats(train_records, STATS_PATH, shape_source=cfg.shape_source)
    stats = stats_to_tensors(stats_obj, device)

    flame = FlameModel(FLAME_MODEL).to(device).eval()
    for p in flame.parameters():
        p.requires_grad = False
    print(f"[flame] verts={flame.n_verts} joints={flame.n_joints} eyelids_loaded={flame.has_eyelids}", flush=True)

    model = StudentTracker(cfg).to(device)
    model.set_stats(stats["mean"], stats["std"], stats.get("R_base"))
    transfer = load_smirk_backbone(model.backbone, SMIRK_WEIGHTS)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] params={parameter_count(model)} smirk_transfer={transfer}", flush=True)

    region_weights = None
    if cfg.region_geometry:
        region_weights = build_region_weights(
            flame.n_verts, lip_weight=cfg.lip_region_weight,
            eye_weight=cfg.eye_region_weight).to(device)
        if region_weights.numel() != flame.n_verts:
            raise ValueError(f"region weights has {region_weights.numel()} entries but FLAME has "
                             f"{flame.n_verts} vertices")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=False)   # bf16 needs no scaling
    start_epoch, global_step = 0, 0
    epochs_to_run = cfg.epochs
    if args.resume:
        obj = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(obj["model"], strict=True)
        if "optimizer" in obj:
            optimizer.load_state_dict(obj["optimizer"])
            # load_state_dict restores param_groups verbatim, lr included, which
            # would silently undo `--lr 5e-5` on a fine-tune. Re-apply it.
            for g in optimizer.param_groups:
                g["lr"] = cfg.lr
        start_epoch = int(obj.get("epoch", -1)) + 1
        # `--epochs` counts epochs run AFTER the resumed one. Using it as an
        # absolute bound would make `--resume epoch_11 --epochs 3` iterate over
        # range(12, 3) -- an empty loop that trains nothing and exits 0.
        print(f"[resume] {args.resume} (epoch {obj.get('epoch')}) -> "
              f"{epochs_to_run} more epochs from epoch {start_epoch} at lr={cfg.lr}",
              flush=True)

    # train and val MUST share the shape protocol, otherwise the val geometry
    # number silently measures a different task than the one being optimised.
    train_ds = FlameFrameDataset(train_records, cfg, augment=True, shape_source=cfg.shape_source)
    val_ds = FlameFrameDataset(val_records, cfg, augment=False, shape_source=cfg.shape_source)
    train_loader = make_loader(train_ds, cfg, train=True)
    val_loader = make_loader(val_ds, cfg, train=False)
    print(f"[data] shape_source={cfg.shape_source} "
          f"(sequence_mean available={train_ds.store.sequence_shapes is not None})", flush=True)

    steps_per_epoch = (min(len(train_loader), cfg.max_steps) if cfg.max_steps else len(train_loader))
    warm_steps = max(1, int(cfg.warmup_fraction * steps_per_epoch * epochs_to_run))
    print(f"[sched] {steps_per_epoch} steps/epoch x {epochs_to_run} epoch, "
          f"warmup(frozen backbone)={warm_steps} steps, region_geometry={cfg.region_geometry}",
          flush=True)

    report = {"resolution": cfg.resolution, "params": parameter_count(model),
              "shape_source": cfg.shape_source,
              "region_geometry": cfg.region_geometry,
              "lip_region_weight": cfg.lip_region_weight if cfg.region_geometry else None,
              "eye_region_weight": cfg.eye_region_weight if cfg.region_geometry else None,
              "resumed_from": str(args.resume) if args.resume else None,
              "lr": cfg.lr, "epochs_requested": epochs_to_run, "start_epoch": start_epoch,
              "trainable_at_init": n_trainable, "smirk_transfer": transfer,
              "train_frames": len(train_records), "val_frames": len(val_records),
              "steps_per_epoch": steps_per_epoch, "warm_steps": warm_steps, "history": []}
    (cfg.run_dir / "config.json").write_text(json.dumps(vars(cfg), default=str, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, start_epoch + epochs_to_run):
        t0 = time.perf_counter()
        tr = run_epoch(model, flame, train_loader, optimizer, scaler, stats, cfg, device,
                       train=True, epoch=epoch, warm_steps=warm_steps, global_step0=global_step,
                       region_weights=region_weights)
        global_step += steps_per_epoch
        va = run_epoch(model, flame, val_loader, optimizer, scaler, stats, cfg, device,
                       train=False, epoch=epoch, warm_steps=warm_steps,
                       region_weights=region_weights)
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - t0, 1), "train": tr, "val": va}
        report["history"].append(row)
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cfg).items()},
                "stats": {k: (v if isinstance(v, (list, int, float, bool, str))
                              else v.tolist()) for k, v in stats_obj.items()}}
        torch.save(ckpt, cfg.run_dir / f"epoch_{epoch:02d}.pt")
        torch.save(ckpt, cfg.run_dir / "last.pt")
        (cfg.run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("[epoch] " + json.dumps(row, ensure_ascii=False), flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
