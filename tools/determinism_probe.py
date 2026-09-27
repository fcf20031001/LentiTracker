"""Run-to-run noise floor of the two checkpoints on one fixed input.

The local<->server parity check (tools/verify_vs_server.py) compares two
independent runs of the same weights on the same crop.  It failed once on
`eyelids` (1.8e-4 vs a 1e-4 tolerance) after passing with 9e-6 -- a 20x swing on
unchanged code, which means the tolerance is below the noise floor rather than
there being a real difference.  TF32 and cuDNN pick accumulation orders per run.

This measures the floor: N repeats on ONE input tensor, no I/O, no detector.

    python tools/determinism_probe.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_tracker import Tracker   # noqa: E402

import cv2                      # noqa: E402

REPS = 8
KEYS = ["exp", "jaw6", "eyes6", "eyelids", "head_rot", "head_R", "head_trans", "verts"]

crop = cv2.imread(str(ROOT / "sample_017" / "input_00000.png"))
assert crop is not None, "sample_017/input_00000.png missing"

for res in (224, 512):
    tk = Tracker(res)
    x = tk.tensor_from_crop(crop)
    print(f"\n=== res={res}  ({REPS} repeats on the same tensor, TF32={tk.device.type == 'cuda'})")
    acc = {k: [] for k in KEYS}
    for _ in range(REPS):
        out, _, _ = tk.forward(x, with_verts=True)
        for k in KEYS:
            acc[k].append(out[k].detach().float().cpu().numpy().copy())
    print(f"{'key':11s} {'spread':>12s} {'||value||max':>13s} {'spread/scale':>13s}")
    for k in KEYS:
        a = np.stack(acc[k])
        spread = float(np.abs(a - a[0]).max())
        scale = float(np.abs(a[0]).max()) or 1.0
        print(f"{k:11s} {spread:12.3e} {scale:13.4g} {spread / scale:13.3e}")
