"""Align pinned landmarks with archive paths and load screened native portraits."""

from hashlib import file_digest
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

ARCHIVE_SHA256 = "b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23"
ANNOTATIONS_SHA256 = "0ff173f817c5d8149c056328ec17bf050c73d823b0e46e190e2208530c3528aa"
EXCLUDED = {"data/8216.png", "data/1496.png", "data/11955.png", "data/14256.png",
            "data/17256.png", "data/18861.png", "data/20546.png"}


def load_aligned_splits(archive_path, annotations_path, manifest_path):
    """Join the pinned detector labels to the original split order by ZIP path."""
    for path, expected in ((archive_path, ARCHIVE_SHA256), (annotations_path, ANNOTATIONS_SHA256)):
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"File content differs from the pinned source for {path.name}.")
    with ZipFile(archive_path) as archive:
        paths = sorted(
            name for name in archive.namelist()
            if name.startswith("data/") and name.count("/") == 1 and name.endswith(".png")
        )
    with np.load(annotations_path, allow_pickle=False) as annotations:
        positions, keep = annotations["landmarks"], annotations["keep"]
    if (
        len(set(paths)) != len(paths) or positions.shape != (len(paths), 28, 2)
        or keep.shape != (len(paths),) or keep.dtype != np.bool_ or not np.isfinite(positions).all()
    ):
        raise ValueError("Unexpected image names or landmark labels.")

    manifest = pd.read_csv(manifest_path)
    index = manifest.path.map({path: i for i, path in enumerate(paths)})
    if index.isna().any() or not manifest.path.is_unique:
        raise ValueError("Could not uniquely align every manifest image with its annotation.")
    return {
        split: (positions[index[rows].to_numpy()], keep[index[rows].to_numpy()])
        for split, rows in manifest.groupby("split").groups.items()
    }


def reviewed_exclusions(path):
    if path is None:
        return []
    return sorted(pd.read_csv(path, usecols=["archive_path"]).archive_path.dropna().unique().tolist())


def load(root, *, include_paths=False, exclude_paths=(), splits=("train", "val")):
    manifest_path = root / "data/prepared/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    aligned = load_aligned_splits(root / "data/raw/anime-faces-v1.zip",
                                  root / "data/prepared64/landmarks-source.npz", manifest_path)
    excluded_paths = EXCLUDED.union(exclude_paths)
    data = {}
    for split in splits:
        points, keep = aligned[split]
        paths = manifest.loc[manifest.split == split, "path"].to_numpy()
        excluded = np.isin(paths, tuple(excluded_paths))
        eligible = keep & ~excluded
        images = np.load(root / f"data/prepared64/{split}.npy", mmap_mode="r")[eligible]
        tensors = (torch.from_numpy(np.ascontiguousarray(images)), torch.from_numpy(points[eligible]))
        data[split] = (*tensors, paths[eligible]) if include_paths else tensors
    return data


def pixels(images, device):
    return images.to(device).permute(0, 3, 1, 2).float().div(127.5).sub(1)
