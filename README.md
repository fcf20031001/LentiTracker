# LentiTracker

**A 1.55 M-parameter real-time FLAME2020 face tracker, distilled from the Metrical Photometric Tracker.**

LentiTracker is the face-tracking front end of an autostereoscopic (glasses-free 3D)
display pipeline. It regresses metric FLAME2020 head geometry from a single RGB frame
in **~5 ms on a laptop GPU**, which is what makes it usable inside a live 60 FPS
view-synthesis loop. It is a *distilled student*: the supervision comes from the
[Metrical Photometric Tracker](https://github.com/Zielon/metrical-tracker) (ECCV 2022),
but the deployable model is a MobileNetV3-Large backbone with a small multi-head
regressor — **no optimisation at inference time, one forward pass per frame**.

```
frame (BGR)  ──►  face box  ──►  512² crop  ──►  MobileNetV3-Large  ──►  126-d head
                                                  1.41 M backbone       │
                                                                        ▼
                                    FLAME2020 canonical mesh (5023 verts, metres)
                                    + head rotation / translation in the camera frame
```

**Headline numbers** (details and caveats in [§4](#4-speed) and [§5](#5-accuracy)):

| | 224 interface *(delivered)* | 512 interface *(A/B arm)* |
|---|---|---|
| Parameters | **1,552,470** | 1,552,470 |
| Network forward, batch 1 | **4.25 ms → 235 FPS** (server) / 5.85 ms → 159 img/s (laptop) | — / 5.08 ms → 176 img/s |
| End-to-end, frozen box | **12.0 ms → 83 FPS** | 15.8 ms → 63 FPS |
| End-to-end, detect every frame | 946 ms → 1.1 FPS | 940 ms → 1.1 FPS |
| val canonical/all (per-axis L1) | **0.5324 mm** | 0.5518 mm |
| cross-dataset canonical/all (per-axis L1) | **0.5867 mm** | 0.6092 mm |
| Model file | 18.9 MB | 18.9 MB |

> The per-frame numbers are dominated by the **face detector**, not by the network.
> Read [§4](#4-speed) before quoting any of them — there are three different calibers
> in play and they differ by two orders of magnitude.

---

## 1. What "distilled" means here

The teacher is a per-sequence **test-time optimisation** tracker: it fits FLAME2020
shape, expression, texture, camera intrinsics and extrinsics to every frame with a
photometric objective. It takes **~10 s per frame**. That is fine for building a
dataset and useless for a real-time display.

We ran it once over the training corpus to produce dense pseudo-labels, then trained a
feed-forward student to reproduce them:

| | Teacher (Metrical Photometric Tracker) | **LentiTracker (student)** |
|---|---|---|
| Method | per-sequence optimisation, ~10 s/frame | single forward pass, ~5 ms/frame |
| Parameters | full FLAME + texture + camera | **1,552,470** |
| Needs the video sequence | yes (temporal fitting) | no (frame-independent) |
| Output | FLAME mesh, texture, pinhole camera | FLAME params + head pose in the camera frame |
| Role | label generator | deployment |

Two deliberate deviations from the teacher, both verified not to hurt:

* **We do not regress the teacher's raw `camera_R` 6-D vector.** That field is an
  *unnormalised* 6-D rotation whose norm drifts to ±21 away from the manifold, so it is
  converted to a proper rotation matrix first, and the student predicts an axis-angle
  **delta relative to a dataset-level base rotation `R_base`**. Predicting the raw six
  numbers directly is a well-known way to make this task fail.
* **Identity shape never enters the network.** It is a per-subject constant that a
  deployment registration step (e.g. MICA) provides; asking the student to predict it
  from one frame would just add noise. It is supplied out-of-band
  (`--shape mean | row:N | npy:<file>`), and the reported numbers use the per-sequence
  mean shape.

---

## 2. Architecture

```
timm  tf_mobilenetv3_large_minimal_100      features_only=True
      1.413 M params, final feature map (B, 960, H/32, W/32)

adaptive_avg_pool2d → Linear(960, 128) + ReLU

        ┌─ exp        100   raw FLAME expression coefficients
        ├─ jaw          6   raw 6-D rotation
        ├─ eyes        12   two raw 6-D rotations
        ├─ eyelids      2   raw
        ├─ head_rot     3   axis-angle delta (rad) w.r.t. R_base
        └─ head_trans   3   head position in the camera frame (metres)
                                                    total 126 dims
```

* **1,552,470 parameters**, of which 1.41 M are the backbone. The whole model is
  **18.9 MB** on disk.
* The four face-parameter heads emit **standardised** values (dataset z-scores) and are
  de-normalised with the stored mean/std. That makes "output = 0" mean "predict the
  dataset mean", which is the right initialisation and keeps every dimension at an
  O(1) scale for the loss.
* The backbone is initialised from **SMIRK**'s expression encoder
  (`smirk_encoder.expression_encoder.encoder.*`): **276/276 tensors load with
  `strict=True`**. SMIRK's own 50-dim expression head is discarded — our parameter
  space is different.
* Input normalisation follows SMIRK, not ImageNet: **only `/255`**, no mean/std.

`code/flame.py` contains a self-contained canonical-space FLAME2020 decoder
(LBS + eyelid blendshapes), so the model output can be turned into a 5023-vertex mesh
without pulling in a renderer.

---

## 3. Training

| | |
|---|---|
| Supervision | 62,420 teacher-labelled frames / 423 identities |
| Split | 49,414 train / 5,053 val / 7,953 cross-dataset (**INSTA**, 3 unseen identities) |
| Input | 224×224 (or 512×512) FAN-68 `get_bbox(scale)` crop, `/255` only |
| Weight init | backbone ← SMIRK, heads ← small-std Gaussian |
| Loss | parameter Huber (1.0) + rotation geodesic (0.5) + canonical vertex geometry (0.2) + eyelid (0.2) + translation (0.2) |
| Optimiser | AdamW, lr 2e-4, backbone frozen for the first 1,000 steps then unfrozen, grad clip 5.0 |
| Schedule | 12 epochs (A/B arms: fp32 @224, bf16 @512) |
| Wall clock | **0.50 h** for the 224 arm; **2.31 h** for both arms; 137–166 s per epoch |
| Health | 0 non-finite batches, 0 OOM, 0 crashes in either arm |

### Which epoch is delivered, and why it is **not** the best val epoch

Model selection used **cross-dataset (INSTA) canonical/all**, not val. On this split
val is *not* a proxy for generalisation:

| epoch | 224 val | **224 cross** | 512 val | 512 cross |
|---|---|---|---|---|
| 5 | 0.5326 | 0.5925 | 0.5334 | 0.6646 |
| **6** | 0.5324 | **0.5867** ← delivered | 0.5365 | 0.6297 |
| 8 | 0.5295 | 0.5997 | 0.5213 | 0.6544 |
| 9 | 0.5316 | 0.6217 | 0.5288 | **0.6092** ← 512 arm |
| 11 | 0.5267 | 0.6412 | 0.5131 | 0.6559 |
| 12 | **0.5260** | 0.6653 | **0.5196** | 0.6658 |

val falls monotonically all the way to epoch 12, while cross-dataset error bottoms out
at epoch 6 and then climbs **+0.078 mm**. Selecting on val would have shipped a model
that is measurably *worse* out of domain.

> **Caveat worth stating out loud:** INSTA was used to *choose* the epoch, so
> 0.5867 mm is a *cross-dev selection score*, not an unbiased held-out result. A 3-fold
> leave-one-identity-out check (select on 2 identities, score on the third) was run to
> audit this; 224 wins 2 of 3 folds, which is why the 224 arm is the delivered one.

---

## 4. Speed

There are **three different numbers** people mean by "the speed of this tracker". They
differ by two orders of magnitude. Always say which one you mean.

### (a) Network forward only — the academic caliber

| Machine | Input | batch | P50 | Throughput |
|---|---|---|---|---|
| Training server, RTX 4060 Ti | 224 | 1 | **4.25 ms** | **235.5 FPS** (P95 4.31 ms) |
| Training server, RTX 4060 Ti | 224 | 128 | — | **2,067.9 img/s** |
| RTX 4070 Laptop | 224 | 1 | 5.85 ms | 158.6 img/s |
| RTX 4070 Laptop | 224 | 128 | 77.1 ms | 1,660 img/s |
| RTX 4070 Laptop | 512 | 1 | 5.08 ms | 175.7 img/s |
| RTX 4070 Laptop | 512 | 64 | 208.1 ms | 307.2 img/s |

Excludes face detection, image decoding, cropping and FLAME decoding. `torch.compile`
pushes batch-1 to 2,124 FPS on the server — that is an upper bound, not the deployment
number.

Note that at batch 1 the 224 and 512 models cost almost the same: the wall clock is
dominated by CPU-side kernel dispatch, not by the convolution work.

### (b) End-to-end, box frozen — the deployment caliber we actually use

| Input | P50 | FPS | Breakdown |
|---|---|---|---|
| 224 | **12.00 ms** | **83.4** | crop 0.5 + net 8.2 (incl. FLAME) |
| 512 | 15.81 ms | 63.2 | crop 0.5 + net 10.7 (incl. FLAME) |

One detector call on the first frame, then the box is reused. This is not a cheat: the
**teacher's own protocol does exactly this** (`keyframes: [0]`), so it is also the
caliber the accuracy numbers were validated under.

### (c) End-to-end, detect every frame — the true "live camera" caliber

**946 ms per frame → 1.1 FPS** at 2200×3208.

**The bottleneck is the detector, by a factor of ~80.** On a 2200×3208 frame the FAN
detector costs ≈0.95 s, of which the SFD stage is 675 ms — and on this footage SFD
returns **7 candidate faces**, so the 68-landmark network runs on all seven
(≈40 ms each). The student network is 5–8 ms of that total.

Two shortcuts were measured and **rejected**:

* **Downscaling the detector** — 0.5× is 4.9× faster, but `get_bbox` takes
  `max(half_w, half_h)` over the 68 points and is extremely sensitive to individual
  outliers; the box grows **+18%** and even after re-calibrating `bb_scale` the best
  achievable NCC against the teacher's own crop is 0.847 (vs **0.9747** at native
  resolution). Outside the range the student was trained to tolerate.
* **Re-using SFD's candidate boxes** — feeding one box back through
  `get_landmarks_from_image(detected_faces=[box])` costs only 55 ms, but the candidate
  ordering of that path does not match the automatic path (the resulting 68 landmarks
  differ by 667 px). Not usable until the ordering is understood.

A middle path (re-detect every *N* frames, hold the box in between) is not implemented.

---

## 5. Accuracy

All mm figures are **canonical-space vertex error against the teacher's labels**.

> ⚠️ **Two calibers, a factor of ~2 apart. The tables below use per-axis L1.**
> `canonical_mm/*` is the mean over vertices of `(|Δx| + |Δy| + |Δz|) / 3`.
> Papers usually quote the **Euclidean** vertex distance `‖Δ‖`. For a roughly isotropic
> error the two differ by ≈2 (measured ratio 2.03–2.08). Both are correct; quoting one
> without saying which will be read as a factor-of-two error.

| | **224 (delivered, epoch 6)** | 512 (epoch 9) |
|---|---|---|
| val canonical/all, per-axis L1 | **0.5324 mm** | 0.5518 mm |
| val, Euclidean | 1.1077 mm | 1.1464 mm |
| cross-dataset canonical/all, per-axis L1 | **0.5867 mm** | 0.6092 mm |
| cross-dataset, Euclidean | 1.1956 mm | 1.2395 mm |
| cross-dataset lips, per-axis L1 | 1.8459 mm | 1.9212 mm |
| cross-dataset eye region, per-axis L1 | 0.3970 mm | 0.3780 mm |
| cross-dataset head pose | 4.85° | 5.00° |
| cross-dataset translation | 0.0504 m | 0.1143 m |

**Where the error lives:** the lips and eyes. The lips are ≈3.2× the whole-face mean in
Euclidean terms, while the forehead and cheeks are near zero. If you need a single
number for a face *recognition*-style use, the eye/lip regions are what to look at.

**Two honest caveats:**

1. **The official NeRSemble benchmark L1 has not been submitted.** The Metrical
   Photometric Tracker is not on that leaderboard, so there is no externally comparable
   number for either the teacher or this student. Everything above is a *local* metric.
2. **Part of the val mean is a data problem, not a model problem.** The teacher crops a
   whole sequence with the box estimated from **frame 0** at `bbox_scale 2.5`, so when
   the subject moves, later frames clip the face. 20.8% of val frames and 38.3% of
   cross-dataset frames are partially out of crop — in the worst case the crop contains
   only hair and forehead, and no model can recover that. Restricting to frames where
   the face is fully inside the crop:

   | | 224 Euclidean, all frames | 224 Euclidean, face-in-crop frames |
   |---|---|---|
   | val | 1.1077 mm | **1.0018 mm** |
   | cross-dataset | 1.1956 mm | **1.1307 mm** |

### 224 vs 512 — the A/B result

512 costs **3.4× the training compute** and **5.4× less batch-1 deployment throughput**,
and it does not win: the best 512 epoch reaches 0.6092 mm cross-dataset against the
224 model's 0.5867 mm. Feeding 512 images to a backbone whose pretrained features were
learned at 224 degrades the features more than the extra pixels help.

---

## 6. Install

Python 3.10. A CUDA GPU is strongly recommended.

```bash
git clone https://github.com/<you>/LentiTracker.git
cd LentiTracker

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Then provide the licence-restricted assets (see [§7](#7-required-assets)):

```bash
python scripts/download_assets.py --check     # verifies the files and prints what is missing
```

> **First run downloads ~185 MB.** The FAN/SFD detector weights
> (`2DFAN4-*.pth.tar`, `s3fd-*.pth`) are pulled into `torch_home/` automatically the
> first time the detector is used. `torch_home/` is gitignored, so a fresh clone
> fetches them once; on an offline machine, copy that folder in beforehand.

---

## 7. Required assets

**None of these are bundled** — they are not redistributable. See `NOTICE.md`.

| File | Source |
|---|---|
| `assets/flame2020/generic_model.pkl` | <https://flame.is.tue.mpg.de/> → FLAME 2020 |
| `assets/flame2020/FLAME_masks.pkl` | same FLAME download |
| `assets/flame2020/{l,r}_eyelid.npy` | <https://github.com/Zielon/metrical-tracker> → `flame/blendshapes/` |

`generic_model.pkl` alone is enough to **run** the tracker. The masks are needed only
by `code/eval.py` (region metrics); the eyelid blendshapes are needed to reproduce the
full mesh including lids — without them the tracker still runs and still predicts
eyelids, but the decoded mesh's lid region is neutral.

The eyelid blendshapes are also accepted at their original home,
`third_party/metrical-tracker/flame/blendshapes/`, if you already have a
metrical-tracker clone — that location takes precedence.

---

## 8. Quick start

The two interfaces are the **same code**; only the checkpoint differs.

```bash
# 224 interface -- the delivered model
python run_tracker.py --res 224 --input /path/to/your_video.mp4 --out out224

# 512 interface -- the A/B arm
python run_tracker.py --res 512 --input /path/to/your_video.mp4 --out out512

# a folder of images / a single image
python run_tracker.py --res 224 --input /path/to/frames/ --out outdir
python run_tracker.py --res 224 --input /path/to/frame.png

# webcam
python run_tracker.py --res 224 --input 0 --out outcam

# network-only benchmark (same protocol as the training report)
python run_tracker.py --res 224 --bench
python run_tracker.py --res 512 --bench --bench-batches 1 64
```

`--input` accepts **a single image, a folder of images, a video, or a webcam index**.
No sample media ships with the repo, so bring your own footage (see
[§7](#7-required-assets) and the last row of `NOTICE.md` §4).

### Outputs (`--out DIR`)

| File | Contents |
|---|---|
| `tracks.jsonl` | one line per frame: `exp`, `jaw6`, `eyes6`, `eyelids`, `head_rot`, `head_R`, `head_trans` (metres), `yaw/pitch/roll_deg`, `verts` (5023×3, metres), `bbox`, `timings` |
| `overlay.mp4` | visualisation: green = crop box, red = FAN-68 landmarks, panel = canonical FLAME wireframe, HUD = yaw/pitch/roll and ms |
| `summary.json` | timings for this run (`detect_ms`, `net_ms`, `flame_ms`, `end2end_ms` and the corresponding FPS) |

Add `--no-verts` to skip FLAME decoding (saves ~2.3 ms/frame).

### Key flags

| Flag | Meaning |
|---|---|
| `--bbox first` *(default)* | freeze the box after one detection — **the teacher's protocol** |
| `--bbox per-frame` | re-detect every frame — see caliber (c) above before using this |
| `--bbox-scale 2.40` *(default)* | crop scale, calibrated against the teacher's own crops (see below) |
| `--shape mean \| row:N \| npy:FILE` | identity shape source; `mean` = average training identity |
| `--detector fan \| mediapipe` | FAN is the teacher's detector; mediapipe is a fast preview that produces a 1.35–1.88× larger box |
| `--fast` | re-enable cuDNN autotune + TF32 (faster, but no longer bit-reproducible) |
| `--bench [--bench-batches 1 64]` | network-forward benchmark, no file I/O |

### Pipeline integration (Python API)

```python
from run_tracker import Tracker

tk = Tracker(224)                  # or 512; loaded once
res = tk.track_bgr(frame_bgr)      # HxWx3 uint8, OpenCV BGR
if res["detected"]:
    res["verts"]        # (5023, 3) canonical FLAME vertices, metres
    res["head_R"]       # (3, 3) head rotation in the camera frame
    res["head_trans"]   # (3,) metres
    res["yaw_deg"], res["pitch_deg"], res["roll_deg"]
    res["crop512"]      # the teacher-convention 512² crop, ready to display
```

`Tracker` is initialise-once / call-per-frame: the model and the FLAME decoder are
loaded a single time. Pass `lmks=` to reuse a previous 68-landmark set and skip
detection — that is exactly what `--bbox first` does.

---

## 9. Two calibrations you should know about

The student was trained on **the teacher's crops**, so the crop convention matters more
than it looks.

**a) `bb_scale` must be 2.40 on this code path, not the 2.5 in the teacher's config.**
Running the same detector on the same frames, the FAN landmark span comes out about 4%
wider than it did when the dataset was generated, which makes the box 4.2% larger.
Scoring `bb_scale` by NCC against the teacher's own delivered 512² crops gives a clean
unimodal peak (`tools/sweep_bbox_scale.py`):

| `bb_scale` | 2.30 | 2.35 | **2.40** | 2.45 | 2.50 |
|---|---|---|---|---|---|
| NCC vs teacher crop | 0.850 | 0.933 | **0.9747** | 0.905 | 0.829 |

2.40 is the default; `--bbox-scale 2.5` reproduces the teacher's literal value.
For reference, training-time box jitter was `uniform(0.90, 1.00)`, so both values sit
inside the tolerated range — 2.40 is simply closer to the training distribution.

**b) Do not run the detector on a downscaled frame.** See [§4](#4-speed), caliber (c).

### Numerical reproducibility

`run_tracker.py` defaults to `set_reproducible(True)`: cuDNN autotune off, TF32 off.
The reason is concrete — `timm` and `face_alignment` turn `cudnn.benchmark` on as a side
effect, and autotuning selects kernels per process, so **the same input gave different
last bits in different processes** (vertices differing by 1.4e-5 m). With the switch on,
three separate processes produce bit-identical output, and the measured speed cost at
batch 1 is within noise (4.47 ms vs 4.85 ms). Use `--fast` to get autotuning back.

This also makes the port to a new machine checkable: `tools/verify_vs_server.py` feeds
the teacher's own crops through both machines and compares against stored server output.

| Quantity | 224 | 512 |
|---|---|---|
| canonical vertices | 6.8e-6 m (0.007 mm) | 2.4e-5 m (0.024 mm) |
| `head_trans` | 5.8e-5 m | 1.5e-4 m |

The 0.024 mm residual is 4.5% of the 0.53 mm accuracy figure and is fully explained by
**the two machines choosing different cuDNN kernels** — it is not a logic difference.

---

## 10. Repository layout

```
run_tracker.py            inference entry point: both interfaces, the detector,
                          the teacher crop convention, benchmarking, overlays
code/                     training + evaluation pipeline
  net.py                    StudentTracker (backbone + heads)
  flame.py                  canonical FLAME2020 decoder (LBS + eyelids)
  config.py                 paths, dims, hyper-parameters
  train.py / eval.py        training loop / evaluation + metrics
  losses.py                 the five loss terms
  data/                     frame index, loader, augmentation, packing, split
  teacher_config.py         the teacher settings we must match (bbox_scale, size, fps)
  teacher_face_detector.py  FAN-68 + SFD, as the teacher used it
ckpt/                     checkpoints + the statistics the heads need
reports/                  the full training report (metrics, per-epoch curves,
                          leave-one-identity-out audit, failure analysis)
tools/                    diagnostics: crop calibration, detector cost, cross-machine
                          parity, determinism probing, still/overlay rendering
scripts/download_assets.py asset verifier
assets/README.md          where to put the licence-restricted files
NOTICE.md                 third-party licences and what is deliberately absent
```

---

## 11. Known limitations

1. **Detection dominates latency.** 0.95 s/frame at 2200×3208. The fastest verified
   correct path is the frozen box.
2. **No temporal model.** The teacher was run at `fps: 1`, so consecutive frames are not
   reliably adjacent in time and there was no motion supervision to learn from. The
   student is strictly per-frame; expect jitter on a live stream.
3. **Accuracy is concentrated in the lips and eyes** — see [§5](#5-accuracy).
4. **Identity shape is required out-of-band** and is not predicted. Switching the shape
   source between the training mean and a MICA registration moves the metric by only
   0.001–0.002 mm, because shape never enters the network.
5. **Non-commercial research use only** — see `NOTICE.md`.

---

## 12. Licence and citation

Source code: **MIT**. Trained weights: **research / non-commercial use only**, because
the supervision comes from a non-commercial teacher in the FLAME parameter space.
Read **`NOTICE.md`** before use.

If this is useful to you, please cite the upstream work — the Metrical Photometric
Tracker (MICA, ECCV 2022), FLAME (SIGGRAPH Asia 2017) and SMIRK (CVPR 2023) — as listed
in `NOTICE.md`.

> 中文版说明见 [`README.zh-CN.md`](README.zh-CN.md)。
