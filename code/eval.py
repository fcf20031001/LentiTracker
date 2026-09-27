"""Evaluation: region-wise canonical geometry error + rotation/parameter errors.

Main metric is the canonical (head-pose-free) vertex error in mm, matching the
SVFR convention where the evaluated mesh is aligned before scoring. Regions come
from FLAME_masks.pkl so mouth/eye numbers mean something.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from config import (FLAME_MASKS, FLAME_MODEL, ROOT, SHAPE_SOURCES, Config,
                    config_for_resolution)
from data.dataset import (FlameFrameDataset, LabelStore, build_records,
                          make_loader, project, stats_to_tensors)
from data.split import load_or_create_split
from flame import FlameModel, axis_angle_to_matrix, rotation_6d_to_matrix
from losses import geodesic_angle
from net import StudentTracker, load_checkpoint

SPLIT_PATH = ROOT / "ckpt" / "split.json"
REGIONS = ["face", "lips", "eye_region", "left_eye_region", "right_eye_region"]

# Head-pose strata, in degrees of deviation from the training-set mean head
# orientation (R_base). |yaw| and |pitch| are each compared against the same
# thresholds and a frame is placed by max(|yaw|, |pitch|), so the three buckets
# are a partition: frontal < 15, medium 15-35, extreme > 35.
STRATA = [("frontal", 0.0, 15.0), ("medium", 15.0, 35.0), ("extreme", 35.0, 1e9)]


def head_yaw_pitch_deg(head_r: torch.Tensor, r_base: torch.Tensor):
    """Yaw / pitch of the head in degrees, measured *relative to R_base*.

    head_r is the head orientation in the camera frame (camera_R.T); R_base is
    the chordal mean over the training set. Because the deviation R_base^T @ R
    is small, the head's forward axis stays near canonical +Z and the usual
    forward-vector parametrisation (yaw about the vertical, pitch about the
    horizontal) is well behaved -- the ~178 deg camera-to-head flip is divided
    out by R_base instead of producing a singularity near +-180 deg.
    """
    dev = r_base.transpose(0, 1)[None] @ head_r                    # (B,3,3)
    fwd = dev[:, :, 2]                                             # (B,3) == dev @ z
    yaw = torch.rad2deg(torch.atan2(fwd[:, 0], fwd[:, 2]))
    pitch = torch.rad2deg(-torch.asin(fwd[:, 1].clamp(-1.0, 1.0)))
    return yaw, pitch


def load_masks() -> dict[str, np.ndarray]:
    with open(FLAME_MASKS, "rb") as f:
        mk = pickle.load(f, encoding="latin1")
    if not isinstance(mk, dict):
        mk = getattr(mk, "__dict__", mk)
    return {k: np.asarray(v).reshape(-1).astype(np.int64) for k, v in mk.items()}


def pct(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "P50": float(np.percentile(v, 50)),
            "P90": float(np.percentile(v, 90)), "P95": float(np.percentile(v, 95))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", type=int, choices=[224, 512], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test_cross"], default="val")
    ap.add_argument("--shape-source", choices=list(SHAPE_SOURCES), default=Config.shape_source)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--visuals", type=int, default=16)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    cfg = config_for_resolution(args.resolution, shape_source=args.shape_source)
    cfg.num_workers = args.workers
    if args.tag:
        cfg.tag = args.tag
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = StudentTracker(cfg).to(device).eval()
    model.load_state_dict(obj["model"], strict=True)
    stats_obj = obj.get("stats") or json.loads((ROOT / "ckpt" / "target_stats.json").read_text(encoding="utf-8"))
    stats = stats_to_tensors(stats_obj, device)
    model.set_stats(stats["mean"], stats["std"], stats.get("R_base"))
    print(f"[eval] ckpt epoch={obj.get('epoch')} res={args.resolution} split={args.split} "
          f"shape={args.shape_source}", flush=True)

    records = build_records(args.split, split_json=SPLIT_PATH, store=LabelStore())
    ds = FlameFrameDataset(records, cfg, augment=False, shape_source=args.shape_source)
    loader = make_loader(ds, cfg, train=False)
    flame = FlameModel(FLAME_MODEL).to(device).eval()
    masks = load_masks()

    acc: dict[str, list] = {f"canonical_mm/{r}": [] for r in REGIONS}
    acc.update({"canonical_mm/all": [], "exp_l1": [], "jaw_deg": [], "eyes_deg": [],
                "head_deg": [], "eyelids_l1": [], "trans_l2_m": [], "yaw_deg": [], "pitch_deg": []})
    vis_dir = cfg.run_dir / "vis" / f"{args.split}_{args.shape_source}"
    vis_dir.mkdir(parents=True, exist_ok=True)
    used = 0
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            out = model(image)
            pred_jaw = rotation_6d_to_matrix(out["jaw6"]).float()
            pred_eyes = rotation_6d_to_matrix(out["eyes6"]).float()
            pred_head = model.head_rotation(out).float()
            gt_jaw = batch["jaw_r"].to(device).float()
            gt_eyes = batch["eyes_r"].to(device).float()
            gt_head = batch["head_r"].to(device).float()
            shape = batch["shape"].to(device).float()
            gt_v = flame.canonical(batch["exp"].to(device).float(), shape, gt_jaw, gt_eyes,
                                   batch["eyelids"].to(device).float())
            pr_v = flame.canonical(out["exp"].float(), shape, pred_jaw, pred_eyes, out["eyelids"].float())
            d = (pr_v - gt_v).abs() * 1000.0                       # (B, V) mm
            acc["canonical_mm/all"] += d.mean(1).cpu().tolist()
            for reg in REGIONS:
                idx = torch.from_numpy(masks[reg]).to(device)
                acc[f"canonical_mm/{reg}"] += d[:, idx].mean(1).cpu().tolist()
            acc["exp_l1"] += (out["exp"] - batch["exp"].to(device)).abs().mean(1).cpu().tolist()
            acc["jaw_deg"] += torch.rad2deg(geodesic_angle(pred_jaw, gt_jaw)).cpu().tolist()
            acc["eyes_deg"] += torch.rad2deg(geodesic_angle(pred_eyes, gt_eyes)).mean(1).cpu().tolist()
            acc["head_deg"] += torch.rad2deg(geodesic_angle(pred_head, gt_head)).cpu().tolist()
            acc["eyelids_l1"] += (out["eyelids"] - batch["eyelids"].to(device)).abs().mean(1).cpu().tolist()
            acc["trans_l2_m"] += (out["head_trans"] - batch["translation"].to(device)).norm(dim=1).cpu().tolist()
            yaw, pitch = head_yaw_pitch_deg(gt_head, stats["R_base"].to(device).float())
            acc["yaw_deg"] += yaw.cpu().tolist()
            acc["pitch_deg"] += pitch.cpu().tolist()

            if used < args.visuals:
                for bi in range(min(image.shape[0], args.visuals - used)):
                    rec = records[batch["record_index"][bi]]
                    dec = ds.store.decode(rec.label_index)
                    K, R, t = dec["opencv_K"], dec["opencv_R"], dec["opencv_t"]
                    uv_gt = project(gt_v[bi].cpu().numpy().astype(np.float64), K, R, t)
                    uv_pr = project(pr_v[bi].cpu().numpy().astype(np.float64), K, R, t)
                    with Image.open(rec.image_path) as im:
                        im = im.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
                        draw = ImageDraw.Draw(im, "RGBA")
                        for x, y in uv_gt[::12]:
                            draw.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=(0, 255, 0, 150))
                        draw.point([tuple(p) for p in uv_pr[::12]], fill=(255, 40, 40, 255))
                        err = float(d[bi].mean())
                        draw.text((6, 6), f"{rec.pid}/{rec.seq} f{rec.frame_id} "
                                          f"canon={err:.2f}mm head={acc['head_deg'][-1]:.1f}deg",
                                  fill=(255, 255, 0, 255))
                        im.save(vis_dir / f"{used:03d}_{rec.dataset}_{rec.pid}_{rec.seq}_{rec.frame_id:05d}.png")
                    used += 1

    # ---- head-pose strata -------------------------------------------------- #
    # A single全脸 mean hides the fact that DAD-3DHeads-style evaluations degrade
    # sharply past ~35 deg. Bucket by max(|yaw|, |pitch|) so the three sets are a
    # partition rather than overlapping conditions.
    abs_yaw = np.abs(np.asarray(acc["yaw_deg"], dtype=np.float64))
    abs_pitch = np.abs(np.asarray(acc["pitch_deg"], dtype=np.float64))
    pose_mag = np.maximum(abs_yaw, abs_pitch)
    strata: dict[str, dict] = {}
    for name, lo, hi in STRATA:
        sel = (pose_mag >= lo) & (pose_mag < hi)
        k = int(sel.sum())
        entry: dict = {"count": k, "fraction": round(k / max(len(pose_mag), 1), 4)}
        if k:
            for key in ("canonical_mm/all", "canonical_mm/lips", "canonical_mm/eye_region",
                        "head_deg", "trans_l2_m"):
                v = np.asarray(acc[key], dtype=np.float64)[sel]
                entry[key] = pct(v)
        strata[name] = entry
    pose_diag = {"yaw_deg": pct(acc["yaw_deg"]), "pitch_deg": pct(acc["pitch_deg"]),
                 "pose_mag_deg": pct(pose_mag)}

    report = {"resolution": args.resolution, "split": args.split, "shape_source": args.shape_source,
              "checkpoint": str(args.checkpoint), "epoch": obj.get("epoch"),
              "count": len(acc["canonical_mm/all"]),
              "metrics": {k: pct(v) for k, v in acc.items()},
              "pose_diag": pose_diag,
              "strata": strata,
              "visual_dir": str(vis_dir)}
    out_json = cfg.run_dir / f"eval_{args.split}_{args.shape_source}.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in report["metrics"].items()},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"[pose] |yaw| mean={pose_diag['yaw_deg']['mean']:.2f} "
          f"P50={np.percentile(abs_yaw, 50):.1f} P95={np.percentile(abs_yaw, 95):.1f} | "
          f"|pitch| P50={np.percentile(abs_pitch, 50):.1f} P95={np.percentile(abs_pitch, 95):.1f} | "
          f"pose_mag P50={np.percentile(pose_mag, 50):.1f} P95={np.percentile(pose_mag, 95):.1f}",
          flush=True)
    print("[strata] " + json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                        for kk, vv in v.items()} for k, v in strata.items()},
                                   ensure_ascii=False), flush=True)
    print("[wrote]", out_json, flush=True)


if __name__ == "__main__":
    main()
