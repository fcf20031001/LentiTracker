"""Student regression network.

Backbone: timm `tf_mobilenetv3_large_minimal_100` with features_only=True
(1.413 M params, final map 960 x H/32 x W/32), initialised from the SMIRK
expression encoder (276/276 tensors transfer with strict=True).

Heads (total ~1.552 M params):
    adaptive_avg_pool2d -> Linear(960,128)+ReLU
      exp      100   raw FLAME expression
      jaw        6   raw 6D rotation
      eyes      12   two raw 6D rotations
      eyelids    2   raw
      head_rot   3   axis-angle of the head rotation *relative to R_base*
      head_trans 3   head position in the camera frame, metres

The four face heads emit *standardised* values (dataset z-scores) and are
converted back to raw parameters with the stored mean/std. This makes "output
zero" mean "predict the dataset mean", which is the right starting point and
keeps every dimension at an O(1) scale for the Huber loss.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

import timm

from config import Config, OUT_DIMS, PARAM_DIMS


def _init_head(head: nn.Linear, std: float = 0.01) -> None:
    nn.init.normal_(head.weight, std=std)
    nn.init.zeros_(head.bias)


class StudentTracker(nn.Module):
    BACKBONE = "tf_mobilenetv3_large_minimal_100"

    def __init__(self, cfg: Config):
        super().__init__()
        self.backbone = timm.create_model(self.BACKBONE, pretrained=False, features_only=True)
        channels = int(self.backbone.feature_info.channels()[-1])
        if channels != 960:
            raise RuntimeError(f"Expected final feature width 960, got {channels}")
        self.proj = nn.Sequential(nn.Linear(channels, 128), nn.ReLU(inplace=True))
        self.exp_head = nn.Linear(128, OUT_DIMS["exp"])
        self.jaw_head = nn.Linear(128, OUT_DIMS["jaw"])
        self.eyes_head = nn.Linear(128, OUT_DIMS["eyes"])
        self.eyelids_head = nn.Linear(128, OUT_DIMS["eyelids"])
        self.rot_head = nn.Linear(128, OUT_DIMS["head_rot"])
        self.trans_head = nn.Linear(128, OUT_DIMS["head_trans"])
        for h in (self.exp_head, self.jaw_head, self.eyes_head, self.eyelids_head,
                  self.rot_head, self.trans_head):
            _init_head(h)
        # translation: start from the typical head-in-camera depth (~1.43 m)
        nn.init.zeros_(self.trans_head.weight)
        with torch.no_grad():
            self.trans_head.bias.copy_(torch.tensor([0.0, 0.0, 1.43]))
        self.register_buffer("pmean", torch.zeros(PARAM_DIMS))
        self.register_buffer("pstd", torch.ones(PARAM_DIMS))
        self.register_buffer("R_base", torch.eye(3))
        self._stats_ready = False

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor, r_base: torch.Tensor | None = None) -> None:
        with torch.no_grad():
            self.pmean.copy_(mean.reshape(-1).to(self.pmean.device, self.pmean.dtype))
            self.pstd.copy_(std.reshape(-1).clamp_min(1e-6).to(self.pstd.device, self.pstd.dtype))
            if r_base is not None:
                self.R_base.copy_(r_base.reshape(3, 3).to(self.R_base.device, self.R_base.dtype))
        self._stats_ready = True

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)[-1]
        h = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        h = self.proj(h)
        exp_z = self.exp_head(h)
        jaw_z = self.jaw_head(h)
        eyes_z = self.eyes_head(h)
        eyel_z = self.eyelids_head(h)
        z = torch.cat([exp_z, jaw_z, eyes_z, eyel_z], dim=-1)
        raw = z * self.pstd + self.pmean            # (B, 120) raw face parameters
        return {
            "z": z,
            "exp": raw[:, 0:100],
            "jaw6": raw[:, 100:106],
            "eyes6": raw[:, 106:118].reshape(-1, 2, 6),
            "eyelids": raw[:, 118:120],
            "head_rot": self.rot_head(h),           # delta axis-angle, radians
            "head_trans": self.trans_head(h),       # metres
        }

    def head_rotation(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Full head rotation R = R_base @ expm(delta), in the camera frame."""
        from flame import axis_angle_to_matrix
        return self.R_base.to(out["head_rot"].device, out["head_rot"].dtype) @ axis_angle_to_matrix(out["head_rot"])

    def output_vector(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """126-dim raw output vector (exp, jaw6, eyes12, eyelids2, rot3, trans3)."""
        e = out["eyes6"]
        return torch.cat([out["exp"], out["jaw6"], e.reshape(e.shape[0], -1),
                          out["eyelids"], out["head_rot"], out["head_trans"]], dim=-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(model: StudentTracker, path: str | Path, device) -> dict:
    obj = torch.load(path, map_location=device, weights_only=False)
    state = obj.get("model", obj.get("state_dict", obj))
    model.load_state_dict(state, strict=True)
    return obj
