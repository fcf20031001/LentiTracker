# Asset placement

Everything in this folder is **licence-restricted and therefore not shipped with the
repository**. See `../NOTICE.md` for the reasoning.

`run_tracker.py` expects this exact layout:

```
assets/
└── flame2020/
    ├── generic_model.pkl      <- REQUIRED to run
    ├── FLAME_masks.pkl        <- optional (region metrics in code/eval.py)
    ├── l_eyelid.npy           <- optional (eyelid geometry in the decoded mesh)
    └── r_eyelid.npy           <- optional
```

## Where each file comes from

| File | How to get it |
|---|---|
| `generic_model.pkl` | Register at <https://flame.is.tue.mpg.de/>, go to *Downloads*, take the **FLAME 2020** release, and unpack `generic_model.pkl` (this is the `.pkl` variant used by the PyTorch ecosystem; `flame2023.pkl` from the newer release works too if you rename it). |
| `FLAME_masks.pkl` | Same FLAME download page. |
| `l_eyelid.npy`, `r_eyelid.npy` | `git clone https://github.com/Zielon/metrical-tracker` then copy `flame/blendshapes/l_eyelid.npy` and `r_eyelid.npy`. These are the eyelid blendshapes, which are **not** part of the FLAME `.pkl`. |

The typical size of `generic_model.pkl` is ~53 MB, and each eyelid file ~121 KB.

## Helper

```bash
python ../scripts/download_assets.py --check
```

verifies what is present and prints the missing entries with their download locations.

If you already have the files somewhere on disk, `download_assets.py` can also copy them
into place:

```bash
# from a unpacked FLAME release
python ../scripts/download_assets.py --from-flame /path/to/flame2020_release

# additionally pull the eyelid blendshapes out of a metrical-tracker clone
python ../scripts/download_assets.py --from-flame /path/to/flame2020_release \
                                     --from-metrical /path/to/metrical-tracker
```
