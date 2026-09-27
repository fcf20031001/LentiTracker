#!/usr/bin/env python
"""Check for (and optionally install) the licence-restricted assets LentiTracker needs.

None of these files may be redistributed with the repository -- see NOTICE.md --

  * generic_model.pkl   FLAME2020, https://flame.is.tue.mpg.de/
  * FLAME_masks.pkl     FLAME2020 release, same download page
  * l_eyelid.npy        eyelid blendshape, in the metrical-tracker repo
  * r_eyelid.npy        eyelid blendshape, in the metrical-tracker repo

Usage
-----
    python scripts/download_assets.py --check
        Report what is present / missing and how to obtain the missing pieces.

    python scripts/download_assets.py --from-flame DIR
        Copy generic_model.pkl (or flame2023.pkl) and FLAME_masks.pkl from an
        unpacked FLAME release directory.

    python scripts/download_assets.py --from-flame DIR --from-metrical DIR
        Also copy the eyelid blendshapes out of a metrical-tracker clone.

    python scripts/download_assets.py --from-metrical DIR
        Only the eyelid blendshapes.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DEFAULT_ASSETS = Path(__file__).resolve().parent.parent / "assets" / "flame2020"

# name -> (required, description, origin, where-to-get-it)
#   origin "flame"    == comes from an unpacked FLAME release
#   origin "metrical" == comes from a metrical-tracker clone
SPEC = {
    "generic_model.pkl": (
        True, "FLAME2020 model + 5023-vertex topology", "flame",
        "https://flame.is.tue.mpg.de/  ->  Downloads  ->  FLAME 2020",
    ),
    "FLAME_masks.pkl": (
        False, "vertex masks (lips / eyes / face) used by code/eval.py", "flame",
        "same FLAME download page",
    ),
    "l_eyelid.npy": (
        False, "left eyelid blendshape (not inside the .pkl)", "metrical",
        "https://github.com/Zielon/metrical-tracker  ->  flame/blendshapes/",
    ),
    "r_eyelid.npy": (
        False, "right eyelid blendshape (not inside the .pkl)", "metrical",
        "https://github.com/Zielon/metrical-tracker  ->  flame/blendshapes/",
    ),
}

# spellings seen inside an unpacked release, so the user does not have to rename
ALIASES = {
    "generic_model.pkl": ["generic_model.pkl", "flame2020/generic_model.pkl"],
    "FLAME_masks.pkl": ["FLAME_masks.pkl", "flame_masks.pkl"],
}

# (min, max) plausible byte size -- used as a cheap corruption check
SIZE_HINT = {
    "generic_model.pkl": (40_000_000, 80_000_000),
    "FLAME_masks.pkl": (5_000, 5_000_000),
    "l_eyelid.npy": (10_000, 2_000_000),
    "r_eyelid.npy": (10_000, 2_000_000),
}


def _find(root: Path, target: str) -> Path | None:
    """Look for `target` under `root`, honouring the known spellings."""
    for pat in ALIASES.get(target, [target]):
        cand = root / pat
        if cand.is_file():
            return cand
    wanted = Path(target).name.lower()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name.lower() == wanted:
            return p
    # last resort for generic_model.pkl: accept flame2023.pkl / flame2020.pkl
    if target == "generic_model.pkl":
        for p in sorted(root.rglob("flame20*.pkl")):
            return p
    return None


def _sanity(path: Path) -> str:
    """Cheap plausibility check. Returns "" when fine, else a warning string."""
    lo, hi = SIZE_HINT.get(path.name, (0, 1 << 40))
    n = path.stat().st_size
    if not (lo <= n <= hi):
        return f"unexpected size {n:,} B (expected roughly {lo:,}-{hi:,})"
    if path.suffix == ".npy":
        try:
            import numpy as np

            arr = np.load(path, allow_pickle=True)
        except Exception as exc:  # noqa: BLE001
            return f"numpy could not read it ({type(exc).__name__})"
        if arr.ndim not in (2, 3):
            return f"unexpected npy shape {arr.shape}"
    return ""


def report(assets: Path) -> int:
    print(f"asset directory: {assets}\n")
    missing_required: list[str] = []
    for name, (required, desc, _origin, where) in SPEC.items():
        p = assets / name
        tag = "REQUIRED" if required else "optional"
        if p.is_file():
            warn = _sanity(p)
            print(f"  [{'OK  ' if not warn else 'WARN'}] {name:18s} {tag:9s} "
                  f"{p.stat().st_size:>12,} B  {desc}")
            if warn:
                print(f"         !! {warn}")
        else:
            print(f"  [MISS] {name:18s} {tag:9s} {'':>12s}  {desc}")
            print(f"         get it from: {where}")
            if required:
                missing_required.append(name)

    print()
    if missing_required:
        print("Missing required assets:", ", ".join(missing_required))
        print("The tracker cannot run until these are in place. See assets/README.md.")
        return 1
    print("All required assets are present.")
    print("Optional ones may be added later for region metrics / eyelid geometry.")
    return 0


def install(assets: Path, from_flame: Path | None, from_metrical: Path | None) -> int:
    assets.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for name, (_req, _desc, origin, _where) in SPEC.items():
        root = {"flame": from_flame, "metrical": from_metrical}[origin]
        if root is None:
            continue
        dest = assets / name
        if dest.is_file():
            print(f"  [keep] {name} already present")
            continue
        found = _find(root, name)
        if found is None:
            print(f"  [MISS] {name}: not found under {root}")
            continue
        shutil.copy2(found, dest)
        print(f"  [copy] {found}  ->  {dest}  ({dest.stat().st_size:,} B)")
        copied.append(name)

    print()
    if copied:
        print(f"copied {len(copied)} file(s)\n")
    return report(assets)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check / install the licence-restricted LentiTracker assets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--check", action="store_true", help="only report (default)")
    ap.add_argument("--from-flame", type=Path, default=None,
                    help="unpacked FLAME release directory")
    ap.add_argument("--from-metrical", type=Path, default=None,
                    help="metrical-tracker clone (for the eyelid blendshapes)")
    ap.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS,
                    help=f"override the target directory (default: {DEFAULT_ASSETS})")
    args = ap.parse_args()

    if args.from_flame is None and args.from_metrical is None:
        return report(args.assets_dir)

    for label, root in (("--from-flame", args.from_flame),
                        ("--from-metrical", args.from_metrical)):
        if root is not None and not root.is_dir():
            print(f"error: {label} is not a directory: {root}", file=sys.stderr)
            return 2
    return install(args.assets_dir, args.from_flame, args.from_metrical)


if __name__ == "__main__":
    raise SystemExit(main())
