"""Dependency-light FLAME2020 forward model (canonical space only).

Verified against third_party/metrical-tracker/flame/FLAME.py (2026-09-25):

  * joint order is 0 = global/root, 1 = neck, 2 = jaw, 3 = left eye, 4 = right eye
    (`full_pose = cat([rot, neck, jaw, eyes12])`, kintree_table[0] = [-1,0,1,1,1]);
  * shape uses shapedirs[:, :, :300] and expression shapedirs[:, :, 300:400],
    so `cat(shape, exp)` fed into the first 400 components is exact;
  * the eyelid blendshapes are NOT in the pkl -- they are the two .npy files
    shipped with metrical-tracker, and the teacher applies them as
    `verts + r_eyelid * eyelids[1] + l_eyelid * eyelids[0]`;
  * the teacher never rotates the head in world space (global/neck pose stay
    identity, translation is zero): the whole head pose lives in the camera.
    Therefore canonical vertices (head at the origin) are the right input for
    the geometry loss, and no global rotation must be applied to them.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import FLAME_EYELID_L, FLAME_EYELID_R


def _as_np(x):
    """numpy view of ndarray / scipy.sparse / chumpy.Ch."""
    if hasattr(x, "toarray"):          # scipy.sparse (J_regressor)
        x = x.toarray()
    if hasattr(x, "r") and not isinstance(x, np.ndarray):   # chumpy (shapedirs)
        x = x.r
    return np.asarray(x, dtype=np.float32)


def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(a2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula, stable at theta -> 0 (uses the series expansion)."""
    theta2 = (axis_angle * axis_angle).sum(-1, keepdim=True)      # (..., 1)
    theta = torch.sqrt(theta2.clamp_min(1e-20))
    k = axis_angle / theta
    x, y, z = k.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device).expand(*axis_angle.shape[:-1], 3, 3)
    R = (eye + torch.sin(theta)[..., None] * K
         + (1 - torch.cos(theta))[..., None] * (K @ K))
    # I + [w] + 1/2 [w]^2 is the zero-safe limit. Keep every operand (..., 3, 3):
    # an extra trailing None here broadcasts into a (B, B, 3, 3) tensor.
    small = theta2[..., None] < 1e-8                               # (..., 1, 1)
    R_small = eye + theta[..., None] * K + 0.5 * (K @ K) * theta2[..., None]
    return torch.where(small, R_small, R)


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos)
    v = torch.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                     R[..., 1, 0] - R[..., 0, 1]), -1)
    scale_lo = 0.5 + theta * theta / 12.0
    scale_hi = theta / (2.0 * torch.sin(theta).abs().clamp_min(1e-8))
    return v * torch.where(theta < 1e-5, scale_lo, scale_hi)[..., None]


def _batch_rigid_transform(rot_mats: torch.Tensor, joints: torch.Tensor, parents: torch.Tensor):
    B, J = rot_mats.shape[:2]

    def with_bottom(A: torch.Tensor) -> torch.Tensor:
        bottom = torch.zeros((B, 1, 4), dtype=A.dtype, device=A.device)
        bottom[:, 0, 3] = 1
        return torch.cat((A, bottom), dim=1)

    transforms = [with_bottom(torch.cat((rot_mats[:, 0], joints[:, 0, :, None]), dim=-1))]
    for j in range(1, J):
        rel = joints[:, j] - joints[:, parents[j]]
        transforms.append(transforms[parents[j]] @ with_bottom(torch.cat((rot_mats[:, j], rel[..., None]), dim=-1)))
    transforms = torch.stack(transforms, dim=1)
    joints_h = torch.cat((joints, torch.zeros((B, J, 1), dtype=joints.dtype, device=joints.device)), dim=-1).unsqueeze(-1)
    joint_trans = torch.matmul(transforms, joints_h)
    rel_transforms = transforms.clone()
    rel_transforms[:, :, :, 3:4] -= joint_trans
    return rel_transforms


class FlameModel(nn.Module):
    """Canonical-space FLAME2020 decoder (no global pose, no translation)."""

    JOINT = {"global": 0, "neck": 1, "jaw": 2, "eye_l": 3, "eye_r": 4}

    def __init__(self, model_path: str | Path, *, num_shape: int = 300, num_exp: int = 100,
                 eyelid_l: str | Path | None = None, eyelid_r: str | Path | None = None):
        super().__init__()
        with open(model_path, "rb") as f:
            model = pickle.load(f, encoding="latin1")
        if not isinstance(model, dict):
            model = getattr(model, "__dict__", model)

        v_template = _as_np(model["v_template"])                    # (5023, 3)
        shapedirs = _as_np(model["shapedirs"])                      # (5023, 3, 400)
        posedirs = _as_np(model["posedirs"])                        # (5023, 3, 36)
        J_regressor = _as_np(model["J_regressor"])                  # (5, 5023)
        weights = _as_np(model["weights"])                          # (5023, 5)
        parents = _as_np(model["kintree_table"])                    # (2, 5)
        parents = (parents[0] if parents.ndim == 2 else parents).astype(np.int64)
        parents[0] = -1

        self.n_verts = int(v_template.shape[0])
        self.n_shape = num_shape
        self.n_exp = num_exp
        assert shapedirs.shape[-1] >= num_shape + num_exp, shapedirs.shape
        assert posedirs.shape == (self.n_verts, 3, 36), posedirs.shape
        assert weights.shape[1] == 5, weights.shape

        self.register_buffer("v_template", torch.from_numpy(v_template))
        self.register_buffer("shapedirs", torch.from_numpy(shapedirs[..., :num_shape + num_exp]))
        self.register_buffer("posedirs", torch.from_numpy(posedirs))
        self.register_buffer("J_regressor", torch.from_numpy(J_regressor))
        self.register_buffer("parents", torch.from_numpy(parents))
        self.register_buffer("lbs_weights", torch.from_numpy(weights))
        self.n_joints = int(weights.shape[1])

        # Eyelid blendshapes: not in the pkl. Load the metrical-tracker ones.
        el = self._load_eyelid(eyelid_l or FLAME_EYELID_L, v_template)
        er = self._load_eyelid(eyelid_r or FLAME_EYELID_R, v_template)
        self.register_buffer("eyelid_l", torch.from_numpy(el))
        self.register_buffer("eyelid_r", torch.from_numpy(er))
        self.has_eyelids = bool(np.abs(el).max() > 0 or np.abs(er).max() > 0)

        faces = np.asarray(model.get("f", model.get("faces", np.zeros((0, 3)))), dtype=np.int64)
        self.faces = faces.reshape(-1, 3) if faces.size else faces

    @staticmethod
    def _load_eyelid(path: str | Path, v_template: np.ndarray) -> np.ndarray:
        p = Path(path)
        if not p.exists():
            print(f"[flame] WARNING eyelid blendshape missing: {p} -> zeros", flush=True)
            return np.zeros_like(v_template)
        arr = _as_np(np.load(p))
        return arr.reshape(v_template.shape)

    def forward(self, exp: torch.Tensor, shape: torch.Tensor, jaw_r: torch.Tensor,
                eyes_r: torch.Tensor, eyelids: torch.Tensor | None = None) -> torch.Tensor:
        B = exp.shape[0]
        dtype, device = exp.dtype, exp.device
        vt = self.v_template.to(device=device, dtype=dtype)
        sd = self.shapedirs.to(device=device, dtype=dtype)
        betas = torch.cat((shape[..., :self.n_shape], exp[..., :self.n_exp]), dim=-1)
        v_shaped = vt + torch.einsum("vdc,bc->bvd", sd, betas)
        J = torch.einsum("jv,bvd->bjd", self.J_regressor.to(device=device, dtype=dtype), v_shaped)

        rot_mats = torch.eye(3, dtype=dtype, device=device).view(1, 1, 3, 3).expand(B, self.n_joints, 3, 3).clone()
        rot_mats[:, self.JOINT["jaw"]] = jaw_r
        rot_mats[:, self.JOINT["eye_l"]] = eyes_r[:, 0]
        rot_mats[:, self.JOINT["eye_r"]] = eyes_r[:, 1]

        # posedirs covers joints 1..4 (neck, jaw, eye_l, eye_r) = 36 values.
        pose_feat = (rot_mats[:, 1:] - torch.eye(3, dtype=dtype, device=device)).reshape(B, -1)
        posedirs = self.posedirs.to(device=device, dtype=dtype)
        assert posedirs.shape[-1] == pose_feat.shape[-1], (posedirs.shape, pose_feat.shape)
        v_posed = v_shaped + torch.einsum("vdc,bc->bvd", posedirs, pose_feat)

        rel = _batch_rigid_transform(rot_mats, J, self.parents.to(device=device, dtype=torch.long))
        W = self.lbs_weights.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        T = torch.einsum("bvj,bjxy->bvxy", W, rel)
        homogen = torch.cat((v_posed, torch.ones((B, self.n_verts, 1), dtype=dtype, device=device)), dim=-1)
        verts = torch.matmul(T, homogen.unsqueeze(-1))[:, :, :3, 0]

        if eyelids is not None and self.has_eyelids:
            verts = verts + (self.eyelid_r.to(device=device, dtype=dtype)[None] * eyelids[:, 1, None, None]
                             + self.eyelid_l.to(device=device, dtype=dtype)[None] * eyelids[:, 0, None, None])
        return verts

    def canonical(self, exp, shape, jaw_r, eyes_r, eyelids=None) -> torch.Tensor:
        return self.forward(exp, shape, jaw_r, eyes_r, eyelids)
