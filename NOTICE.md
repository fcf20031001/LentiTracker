# Third-party notices and licensing

`LentiTracker` **source code** is released under the MIT licence (`LICENSE`).
That licence does **not** extend to the trained weights, and it does **not**
grant you any rights to the third-party models listed below.

**In one sentence: this is a non-commercial research artefact.** If you need it
for anything commercial, get in touch with the upstream rightsholders first.

---

## 1. What is in this repository

| Item | Licence | Notes |
|---|---|---|
| Source code (`run_tracker.py`, `code/`, `tools/`, `scripts/`) | MIT | §`LICENSE` |
| `ckpt/res224_seqmean_e12/epoch_05.pt` | Research / non-commercial | trained by us, see §2 |
| `ckpt/res512_bf16_seqmean_e12/epoch_08.pt` | Research / non-commercial | trained by us, see §2 |
| `ckpt/*.json`, `ckpt/sequence_shapes.npy` | Research / non-commercial | derived statistics |
| `reports/` | CC BY 4.0 | our own measurements |

## 2. Why the weights are non-commercial

The student was distilled from labels produced by the
**Metrical Photometric Tracker**, and those labels are expressed in the
**FLAME2020** parameter space. Both upstream licences restrict downstream use:

* **Metrical Photometric Tracker** — Zielonka, Bolkart, Thies, *ECCV 2022*.
  Released by the Max Planck Institute for Intelligent Systems under a
  *"Software Copyright License for non-commercial scientific research
  purposes"*. That licence grants a **single-user, non-transferable** right and
  states that the software *"may not be reproduced, modified and/or made
  available in any form to any third party without Max-Planck's prior written
  permission"*, and that it may not be used *"to train methods/algorithms/
  neural networks/etc. for commercial use of any kind"*.
  → We do **not** ship any of its code, model, or data. We ship only weights we
  trained ourselves, and we pass the restriction on.

* **FLAME2020** — Li, Bolkart, Black, Li, Romero, *SIGGRAPH Asia 2017*.
  Available from <https://flame.is.tue.mpg.de/> under a non-commercial research
  licence. The model files are **not** redistributable, so they are **not** in
  this repository — see §3 and `assets/README.md`.

We therefore mark the weights **research / non-commercial use only** and ask you
to cite the upstream work (§5) alongside this repository.

## 3. Files you must obtain yourself

Nothing licence-restricted is bundled. `scripts/download_assets.py` verifies
your copies and prints exactly where to get the missing ones.

| File | Where to get it |
|---|---|
| `assets/flame2020/generic_model.pkl` | <https://flame.is.tue.mpg.de/> → Downloads → FLAME 2020 |
| `assets/flame2020/FLAME_masks.pkl` | same FLAME download page (mask definitions) |
| `assets/flame2020/{l,r}_eyelid.npy` | <https://github.com/Zielon/metrical-tracker> → `flame/blendshapes/` |
| `assets/smirk/SMIRK_em1.pt` *(training only, not needed to run)* | <https://github.com/georgeretsi/smirk> |

## 4. Not distributed here, and why

| Dependency | Licence | Why absent |
|---|---|---|
| Metrical Photometric Tracker (teacher) | MPG non-commercial, no distribution | see §2 |
| FLAME2020 model + masks + eyelid blendshapes | MPI non-commercial | see §2 |
| FLAME2020 **texture** space | MPI non-commercial | not used by the student |
| SMIRK pretrained encoder | see upstream repo | third-party weights |
| `timm` | Apache-2.0 | `pip install timm` |
| `face_alignment` (FAN-64/68 + SFD detector) | BSD-3-Clause | `pip install face-alignment` |
| `2DFAN4-*.pth.tar`, `s3fd-*.pth` | see upstream | auto-downloaded on first run |
| **NeRSemble**, **INSTA**, **MyAvatar** frames & labels | dataset terms, research only | these are recordings of real people; publishing them would breach the dataset agreement and the subjects' consent |

That last row is the reason this repository ships **no demo video or sample
image**. Point `--input` at your own footage.

## 5. Please cite

```bibtex
@proceedings{MICA:ECCV2022,
  author    = {Zielonka, Wojciech and Bolkart, Timo and Thies, Justus},
  title     = {Towards Metrical Reconstruction of Human Faces},
  journal   = {European Conference on Computer Vision},
  year      = {2022}
}

@article{FLAME:SIGGRAPHAsia2017,
  title   = {Learning a model of facial shape and expression from {4D} scans},
  author  = {Li, Tianye and Bolkart, Timo and Black, Michael J. and Li, Hao and Romero, Javier},
  journal = {ACM Transactions on Graphics, (Proc. SIGGRAPH Asia)},
  volume  = {36},
  number  = {6},
  year    = {2017}
}

@inproceedings{SMIRK:CVPR2023,
  title     = {{SMIRK}: Sign-dependent {S}peech-driven {3D} {F}ace {B}lendshapes},
  author    = {Retsinas, George and Filntisis, Panagiotis P. and Danecek, Radek and Abrevaya, Victoria F. and Roussos, Anastasios and Bolkart, Timo and Maragos, Petros},
  booktitle = {CVPR},
  year      = {2023}
}

@inproceedings{Bulat:2017,
  author    = {Bulat, Adrian and Tzimiropoulos, Georgios},
  title     = {How far are we from solving the {2D} \& {3D} Face Alignment problem?},
  booktitle = {ICCV},
  year      = {2017}
}
```

## 6. Datasets used for training / evaluation (not redistributed)

* **NeRSemble** — Kirschstein et al., *NeurIPS 2023 Datasets & Benchmarks*.
* **INSTA** — Zielonka et al., *CVPR 2023*.
* **MyAvatar** — private capture.

Any numbers in `reports/` are *local canonical metrics*; see the caveat in the
main `README.md`. The official NeRSemble benchmark L1/L2 has **not** been
submitted for this model.
