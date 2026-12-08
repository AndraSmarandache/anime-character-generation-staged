"""Count estimated head turns in saved portraits using two landmark models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels
from src.face_balance import face_balance
from src.landmarks import LandmarkProbe


def pose_readings(points, confident):
    offset, _, valid = face_balance(points)
    bucket = np.select([offset < -.2, offset > .2], [0, 2], default=1)
    return np.where((valid & confident).numpy(), bucket, 3)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-indices", type=Path, required=True)
    parser.add_argument("--group", action="append", nargs=2, metavar=("LABEL", "NPZ"), required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)

    root = Path(__file__).resolve().parents[1]
    validation, _, paths = load(root, include_paths=True, splits=("val",))["val"]
    reference = pd.Index(pd.read_csv(args.reference_indices).archive_path)
    indices = pd.Index(paths).get_indexer(reference)
    if not len(indices) or reference.has_duplicates or (indices < 0).any():
        parser.error("reference rows must be distinct paths in the screened validation split")
    groups = {"Held-out drawings": validation[indices].numpy()}
    for label, file in args.group:
        if label in groups:
            parser.error(f"duplicate label: {label}")
        with np.load(file, allow_pickle=False) as archive:
            images = archive["images"]
        if images.shape != (len(indices), 64, 64, 3) or images.dtype != np.uint8:
            parser.error(f"{label}: expected {len(indices)} uint8 RGB portraits at 64 px")
        groups[label] = images

    detector = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    probe = LandmarkProbe().eval()
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    rows = []
    bins = ("negative_turn", "near_frontal", "positive_turn", "unresolved")
    for label, images in groups.items():
        points, confidence = detector(images)
        published = pose_readings(points, confidence.mean(1) >= .5)
        inputs = pixels(torch.from_numpy(images), "cpu")
        local_points = torch.cat([probe(batch) for batch in inputs.split(32)])
        local = pose_readings(local_points, torch.ones(len(images), dtype=torch.bool))
        for model, reading in (("External detector", published), ("Local probe", local)):
            rows.append({"group": label, "model": model, "n": len(images),
                         **dict(zip(bins, np.bincount(reading, minlength=len(bins))))})
        consensus = np.where(published == local, published, 3)
        rows.append({"group": label, "model": "Agreement", "n": len(images),
                     **dict(zip(bins, np.bincount(consensus, minlength=len(bins))))})

    summary = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
