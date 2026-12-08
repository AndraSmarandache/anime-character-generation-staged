"""Screen a synthetic RGB training pool with pose-aware checks fitted on real training crops."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from scripts.compare_anime_diffusion_checkpoints import layout_error
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.face_balance import fit_balance
from src.portrait_grid import labelled_rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    with args.portraits.open("rb") as file:
        source_hash = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        with np.load(file, allow_pickle=False) as source:
            images, seed = source["images"], int(source["seed"])
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (64, 64, 3) or not len(images):
        parser.error("supply a nonempty uint8 array of 64 px RGB portraits")

    torch.set_num_threads(3)
    root = Path(__file__).resolve().parents[1]
    exclusions = reviewed_exclusions(args.reviewed_exclusions)
    _, training = load(root, exclude_paths=exclusions, splits=("train",))["train"]
    calibration = fit_balance(training)
    yaw_train, valid_train, residual_train = layout_error(training, torch.ones_like(training[:, :, 0]), calibration)
    bins_train = torch.bucketize(yaw_train, calibration["edges"], right=True)
    limits = torch.stack([residual_train[valid_train & (bins_train == i)].quantile(.99) for i in range(5)])
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    points, confidence = estimate(images)
    yaw, visible, residual = layout_error(points, confidence, calibration)
    yaw_bin = torch.bucketize(yaw, calibration["edges"], right=True)
    _, unique = np.unique(images.reshape(len(images), -1), axis=0, return_index=True)
    eligible = visible & (residual <= limits[yaw_bin]) & torch.from_numpy(np.isin(np.arange(len(images)), unique))
    kept = np.flatnonzero(eligible.numpy())
    if not len(kept):
        raise ValueError("none of the synthetic portraits passed the screen")

    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "screened-portraits.npz", images=images[kept], seed=seed,
                        source_indices=kept, source_sha256=source_hash)
    with (args.out / "screen.csv").open("w", newline="") as file:
        output = csv.writer(file, lineterminator="\n")
        output.writerow(("source_index", "yaw_proxy", "mean_confidence", "shape_error", "shape_limit", "kept"))
        output.writerows(zip(range(len(images)), yaw.tolist(), confidence.mean(1).tolist(), residual.tolist(),
                             limits[yaw_bin].tolist(), eligible.tolist(), strict=True))
    grid_count = min(8, len(kept))
    order = np.random.default_rng(seed + 1).permutation(kept)
    rows = [("Screened teacher", images[order[i:i + grid_count]])
            for i in range(0, (min(32, len(order)) // grid_count) * grid_count, grid_count)]
    labelled_rows(rows, args.out / "screened-preview.png", scale=2)
    print(f"Kept {len(kept)} of {len(images)} portraits from synthetic seed {seed}.", flush=True)


if __name__ == "__main__":
    main()
