"""Identity-level split + compact-dataset index creation.

Layout (verified on disk 2026-09-25):
  compact/nersemble_v2_front/<pid>/<seq>.npz   417 identity directories
  compact/insta/<name>.npz                     FLAT, 3 files (nf_01, nf_03, person_0004)

Only the 3 packed INSTA identities are usable as a cross-dataset test set; the
other 3 INSTA identities (marcel, person_0000_official, person_0000_subset1055)
have raw output but no compact labels, so they cannot be used here.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from config import DATA_ROOT, LAYOUTS, ROOT, SPLIT_VERSION

SPLIT_PATH = ROOT / "ckpt" / "split.json"


def _ids_for_dataset(dataset: str) -> list[str]:
    """Identity ids for a dataset, honouring its compact layout."""
    compact = DATA_ROOT / "compact" / dataset
    if not compact.exists():
        return []
    if LAYOUTS.get(dataset) == "flat":
        return sorted(p.stem for p in compact.glob("*.npz"))
    return sorted(p.name for p in compact.iterdir() if p.is_dir())


def dataset_counts() -> dict[str, int]:
    return {ds: len(_ids_for_dataset(ds)) for ds in LAYOUTS}


def create_split(seed: int = 20260925, *, out_path: Path | None = None,
                 n_train: int = 377, n_val: int = 40) -> dict:
    out_path = out_path or SPLIT_PATH
    ner_ids = _ids_for_dataset("nersemble_v2_front")
    if len(ner_ids) < n_train + n_val:
        raise RuntimeError(
            f"Expected at least {n_train + n_val} NeRSemble identities, found {len(ner_ids)}")
    rng = random.Random(seed)
    shuffled = ner_ids[:]
    rng.shuffle(shuffled)
    split = {
        "version": SPLIT_VERSION,
        "seed": seed,
        "layouts": dict(LAYOUTS),
        "train": {"nersemble_v2_front": sorted(shuffled[:n_train])},
        "val": {"nersemble_v2_front": sorted(shuffled[n_train:n_train + n_val])},
        "test_cross": {"insta": _ids_for_dataset("insta")},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return split


def load_or_create_split(seed: int = 20260925, *, out_path: Path | None = None,
                         force: bool = False) -> dict:
    out_path = out_path or SPLIT_PATH
    if out_path.exists() and not force:
        split = json.loads(out_path.read_text(encoding="utf-8"))
        if int(split.get("version", 0)) == SPLIT_VERSION:
            return split
    return create_split(seed, out_path=out_path)


def record_split_name(split: dict, dataset: str, pid: str) -> str | None:
    for name in ("train", "val", "test_cross"):
        if pid in split.get(name, {}).get(dataset, []):
            return name
    return None


def summarize(split: dict) -> dict:
    return {k: {d: len(v) for d, v in g.items()} for k, g in split.items() if k not in ("seed", "version", "layouts")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--out", type=Path, default=SPLIT_PATH)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    print("available identities:", json.dumps(dataset_counts(), ensure_ascii=False))
    split = load_or_create_split(args.seed, out_path=args.out, force=args.force)
    print(json.dumps(summarize(split), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
