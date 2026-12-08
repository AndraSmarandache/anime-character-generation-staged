"""Fit a small landmark probe on the existing 64 px training split."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.landmarks import LandmarkProbe


ARCHIVE_SHA256 = "b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23"
ANNOTATIONS_SHA256 = "0ff173f817c5d8149c056328ec17bf050c73d823b0e46e190e2208530c3528aa"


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


def batch_pixels(images):
    return images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.)


def score(prediction, target):
    error_px = (prediction - target).norm(dim=-1) * 32
    return {
        "mean_error_px": error_px.mean().item(),
        "median_portrait_error_px": error_px.mean(dim=1).median().item(),
        "fraction_of_points_within_4_px": error_px.le(4).float().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--annotations", type=Path, default=Path("data/prepared64/landmarks-source.npz"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Train for at least one epoch.")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    native = root / "data/prepared64"
    labels = load_aligned_splits(
        root / "data/raw/anime-faces-v1.zip", args.annotations, root / "data/prepared/manifest.csv",
    )
    data = {}
    for split in ("train", "val"):
        positions, keep = labels[split]
        images = np.load(native / f"{split}.npy", mmap_mode="r")
        if images.shape != (len(keep), 64, 64, 3):
            raise ValueError(f"Native {split} images must follow the original manifest.")
        data[split] = torch.from_numpy(images[keep]), torch.from_numpy(positions[keep])

    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    out = root / "outputs/resolution64/study" / f"landmark-probe-seed{args.seed}-{args.epochs}epochs"
    out.mkdir(parents=True, exist_ok=False)
    rng = torch.Generator().manual_seed(args.seed)
    probe = LandmarkProbe()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=.001)
    baseline = score(train_y.mean(dim=0), val_y)
    print("Mean training shape:", baseline, flush=True)
    rows = [{"epoch": 0, **baseline}]
    best_error = float("inf")
    for epoch in range(1, args.epochs + 1):
        probe.train()
        for indices in torch.randperm(len(train_x), generator=rng).split(128):
            predicted = probe(batch_pixels(train_x[indices]))
            loss = F.smooth_l1_loss(predicted, train_y[indices], beta=.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        probe.eval()
        with torch.no_grad():
            prediction = torch.cat([probe(batch_pixels(batch)) for batch in val_x.split(128)])
            result = score(prediction, val_y)
        print(f"Epoch {epoch}:", result, flush=True)
        rows.append({"epoch": epoch, **result})
        pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
        if result["mean_error_px"] < best_error:
            best_error = result["mean_error_px"]
            torch.save(probe.state_dict(), out / "probe.pt")
            (out / "best.json").write_text(json.dumps({"epoch": epoch, **result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
