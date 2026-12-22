"""Prepare the original 32 px split and its aligned native counterpart."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from anime_faces.data.splits import prepare, restore_native_splits
from anime_faces.paths import ARTIFACT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARTIFACT_ROOT / "data/raw/anime-faces-v1.zip")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        files = [p for p in source.namelist()
                 if p.startswith("data/") and p.count("/") == 1 and p.endswith(".png")]
    if not files:
        parser.error("No PNG images were found in the outer data/ directory.")
    _, manifest, _, errors = prepare(args.archive, files, args.prepared)
    counts = restore_native_splits(args.archive, args.prepared, args.native)
    print(f"{len(manifest):,} unique images, {len(errors):,} failed decodes, splits {counts}.")
