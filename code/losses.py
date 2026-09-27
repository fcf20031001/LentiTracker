"""Parameter / rotation / canonical-geometry / eyelid / translation losses.

Design notes (why this differs from a naive "regress all 126 numbers"):

  * The face parameters are regressed in standardised space, which is what the
    model emits, so the Huber term is scale-free.
  * The head rotation CANNOT be regressed as a raw axis-angle: the head-to-camera
    rotation is a ~178 deg flip, and axis-angle is singular at 180 deg. The model
    therefore emits a small delta on top of a fixed base rotation R_base
    (chordal mean of the training set), and the geodesic error is computed on the
    composed rotation matrix in fp32.
  * camera_t IS observable from the crop, and the earlier claim that the crop
    destroyed it was wrong. The teacher crops the *whole* sequence with the FIRST
    frame's 2.5x box (`keyframes: [0]`), so the face drifts inside the frame as
    the subject moves: measured on the val split, corr(projected centroid x, t_x)
    is -1.000 with a linear fit of R^2 = 1.000. Translation therefore gets its
    own head with a real weight (cfg.trans_weight = 0.2), normalised by the
    training-set trans_std, rather than being folded into the shared trunk.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import FLAME_MASKS
from flame import FlameModel, axis_angle_to_matrix, rotation_6d_to_matrix


def geodesic_angle(R1: torch.Tensor, R2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Rotation angle between two batches of rotation matrices (radians).

    Uses atan2(|skew|/2, (tr-1)/2) instead of acos(clamp(trace)): it is exact,
    smooth at zero (acos has an infinite derivative at 1, which poisons the
    gradient of an aligned pair) and needs no clamp.
    """
    rel = R1.float().transpose(-1, -2) @ R2.float()
    v = torch.stack((rel[..., 2, 1] - rel[..., 1, 2],
                     rel[..., 0, 2] - rel[..., 2, 0],
                     rel[..., 1, 0] - rel[..., 0, 1]), dim=-1) * 0.5
    s = v.norm(dim=-1)
    c = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5
    return torch.atan2(s, c)


def head_rotation(model, out: dict[str, torch.Tensor]) -> torch.Tensor:
    return model.head_rotation(out)


def load_region_masks(path: Path = FLAME_MASKS) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        mk = pickle.load(f, encoding="latin1")
    if not isinstance(mk, dict):
        mk = getattr(mk, "__dict__", mk)
    return {k: np.asarray(v).reshape(-1).astype(np.int64) for k, v in mk.items()}


def build_region_weights(n_verts: int, *, lip_weight: float = 3.0, eye_weight: float = 1.5,
                         masks_path: Path = FLAME_MASKS) -> torch.Tensor:
    """Per-vertex multipliers for the canonical geometry term, mean normalised.

    The whole point of the normalisation is that region weighting must not change
    the *scale* of the geometry term: with the weights averaging to 1, the
    region-weighted mean is directly comparable to the plain vertex mean, so
    geom_weight keeps its meaning and the two arms of the experiment differ only
    in where the error is measured.

    Rays: 1.0 everywhere, lips -> lip_weight, eye_region -> eye_weight. The eye
    regions are a subset of the face; lips and eyes are disjoint in FLAME_masks.
    """
    masks = load_region_masks(masks_path)
    w = np.ones(n_verts, dtype=np.float64)
    applied = []
    for name, value in (("lips", lip_weight), ("eye_region", eye_weight)):
        idx = masks.get(name)
        if idx is None:
            raise KeyError(f"FLAME_masks has no region {name!r}; available: {sorted(masks)}")
        idx = idx[idx < n_verts]
        w[idx] = value
        applied.append(f"{name}={value} ({idx.size} verts)")
    w = w / w.mean()
    print(f"[region] weights {', '.join(applied)}; mean-normalised to 1.0 "
          f"(range {w.min():.4f}..{w.max():.4f})", flush=True)
    return torch.tensor(w, dtype=torch.float32)


@dataclass
class LossOutput:
    total: torch.Tensor
    param: torch.Tensor
    rotation: torch.Tensor
    geometry: torch.Tensor
    eyelid: torch.Tensor
    trans: torch.Tensor


def compute_loss(out, batch, stats, flame: FlameModel, model, *,
                 param_weight=1.0, rot_weight=0.5, geom_weight=0.2,
                 eyelid_weight=0.2, trans_weight=0.2,
                 region_geometry: bool = False,
                 region_weights: torch.Tensor | None = None) -> LossOutput:
    device = out["exp"].device
    dtype = out["exp"].dtype

    mean = stats["mean"].to(device=device, dtype=dtype)
    std = stats["std"].to(device=device, dtype=dtype)
    gt_face = batch["params"].to(device=device, dtype=dtype)      # (B, 120) raw
    gt_z = (gt_face - mean) / std
    param = F.huber_loss(out["z"], gt_z, delta=1.0)

    gt_jaw = batch["jaw_r"].to(device=device, dtype=torch.float32)      # (B, 3, 3)
    gt_eyes = batch["eyes_r"].to(device=device, dtype=torch.float32)    # (B, 2, 3, 3)
    gt_head = batch["head_r"].to(device=device, dtype=torch.float32)    # (B, 3, 3)
    rot = torch.cat([
        geodesic_angle(rotation_6d_to_matrix(out["jaw6"]), gt_jaw),
        geodesic_angle(rotation_6d_to_matrix(out["eyes6"]), gt_eyes).mean(-1),
        geodesic_angle(head_rotation(model, out), gt_head),
    ]).mean()

    shape = batch["shape"].to(device=device, dtype=torch.float32)
    exp_gt = batch["exp"].to(device=device, dtype=torch.float32)
    eyel_gt = batch["eyelids"].to(device=device, dtype=torch.float32)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        gt_v = flame.canonical(exp_gt, shape, gt_jaw, gt_eyes, eyel_gt)
        pr_v = flame.canonical(out["exp"].float(), shape,
                               rotation_6d_to_matrix(out["jaw6"]).float(),
                               rotation_6d_to_matrix(out["eyes6"]).float(),
                               out["eyelids"].float())
    if region_geometry:
        if region_weights is None:
            raise ValueError("region_geometry=True needs region_weights")
        # flame.canonical returns (B, V, 3). Reduce xyz first so the per-vertex
        # error is (B, V) -- the same quantity the plain expression averages --
        # then take the weighted mean over vertices and the batch mean.
        # With w == 1 this reproduces `(pr_v - gt_v).abs().mean()` exactly, up to
        # floating-point association.
        dv = (pr_v - gt_v).abs().mean(dim=-1)
        w = region_weights.to(device=device, dtype=dv.dtype)[None, :]
        geometry = ((dv * w).sum(dim=1) / w.sum(dim=1)).mean() * 1000.0
    else:
        # The original expression, kept verbatim so that every number produced
        # before this feature existed stays reproducible bit for bit.
        geometry = (pr_v - gt_v).abs().mean() * 1000.0     # mm

    event_w = 1.0 + 2.0 * (eyel_gt.abs() > 0.02).float()
    eyelid = (F.smooth_l1_loss(out["eyelids"], eyel_gt, reduction="none") * event_w).mean()

    gt_t = batch["translation"].to(device=device, dtype=torch.float32)
    t_scale = stats.get("trans_std")
    if t_scale is not None:
        trans = F.smooth_l1_loss(out["head_trans"] / t_scale, gt_t / t_scale, beta=0.5)
    else:
        trans = F.smooth_l1_loss(out["head_trans"], gt_t, beta=0.05)

    total = (param_weight * param
             + rot_weight * rot
             + geom_weight * geometry / 10.0     # mm -> cm-ish so weights stay O(1)
             + eyelid_weight * eyelid
             + trans_weight * trans)
    return LossOutput(total, param, rot, geometry, eyelid, trans)
