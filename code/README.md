# FLAME2020 student tracker

Self-contained training / evaluation / benchmark code for the "light student
imitates the metrical FLAME2020 teacher" tracker.

Run everything with `/home/pzy/venvs/FlashAvatar/bin/python` from this directory.
Every mutable artefact is written under `/mnt/sdb6/pzy/lentitracker/model/ckpt`
(the system disk has only ~9 GB free, so nothing may go to `/home`).

## Order of operations

```bash
# 1. identity split + data/label acceptance (must PASS before training)
bash run_acceptance.sh

# 2. 30-step smoke test
bash run_smoke.sh

# 3. group A (224 fp32) and, afterwards, group B (512 bf16)
bash run_224.sh          # then watch ckpt/logs/train_224.log
bash run_512.sh

# 4. evaluate both groups (val + cross-dataset)
python eval.py --resolution 224 --checkpoint ckpt/res224/last.pt --split val
python eval.py --resolution 224 --checkpoint ckpt/res224/last.pt --split test_cross
python eval.py --resolution 512 --checkpoint ckpt/res512_bf16/last.pt --split test_cross --tag "" 

# 5. speed, with explicit calibers
python bench_speed.py --resolution 224 --checkpoint ckpt/res224/last.pt
python bench_speed.py --resolution 512 --checkpoint ckpt/res512_bf16/last.pt
```

## Layout

```
config.py         paths + hyper-parameters (resolution is the A/B switch)
data/split.py     identity level split: 377 train / 40 val / 3 INSTA test_cross
data/dataset.py   frame index, PNG loader, augment, balanced sampler, stats
flame.py          canonical-space FLAME2020 decoder (lbs + eyelid blendshapes)
init_smirk.py     transfer the 276 SMIRK encoder tensors into the backbone
net.py            features_only MobileNetV3-minimal + pooling + 128-d + 6 heads
losses.py         standardised Huber / geodesic rotation / vertex L1 / eyelid / translation
train.py          training loop, warmup freeze, per-epoch checkpoints
eval.py           region-wise canonical error, rotation error, overlay images
acceptance.py     step-0 label-chain verification against the teacher mesh
bench_speed.py    wall vs CUDA-kernel timing, P50/P95, torch.compile row
```

## Facts the code depends on (verified on the server 2026-09-25)

| Fact | Value |
|---|---|
| compact layout | `nersemble_v2_front/<pid>/<seq>.npz` (417 ids) **and** `insta/<name>.npz` (flat, 3 ids) |
| raw layout | `raw/<ds>/<pid>/<seq>/input/{frame_id:05d}.png`, INSTA has no `<seq>` level |
| FLAME joints | 0 global, 1 neck, 2 jaw, 3 left eye, 4 right eye |
| shapedirs | `[:, :, :300]` shape + `[:, :, 300:400]` expression |
| eyelid blendshapes | not in the pkl; `third_party/metrical-tracker/flame/blendshapes/{l,r}_eyelid.npy` |
| head pose | the head stays at the FLAME origin; `camera_R`/`camera_t` are the **camera** pose |
| head rotation magnitude | `camera_R.T` is a ~178 deg flip => regressed as a delta from `R_base`, never raw |
| normalisation | `/255` only, **no** ImageNet mean/std |
| SMIRK native resolution | 224 |
| teacher crop | `bbox_scale 2.5` (face ~55 % of the frame) |

## Deliberate deviations from naive implementations

1. **Head rotation is a delta, not a raw axis-angle.** A ~178 deg rotation is
   singular in axis-angle form; the model emits 3 numbers interpreted as
   `R_base @ expm(delta)` with `R_base` the chordal mean of `camera_R.T`.
2. **The standardised Huber term covers only the 120-d face part**
   (exp/jaw/eyes/eyelids). Rotation and translation have their own terms.
3. **Translation is weighted at 0.05.** The teacher crop is generated per frame
   from a 2.5x MediaPipe box, so the face is always centred and `camera_t` is
   largely unobservable from the crop. It is reported, not relied upon.
4. **Eyelids are wired to real blendshapes**, otherwise the eyelid head would
   have no effect on the geometry loss.
