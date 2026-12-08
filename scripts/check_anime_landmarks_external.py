"""Check a geometry-control panel with the original HRNetV2 estimator."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    from anime_face_detector._landmark import load_landmark_model

    torch.set_num_threads(4)
    model = load_landmark_model(args.weights)
    with np.load(args.portraits, allow_pickle=False) as arrays:
        baseline, steered = arrays["baseline"], arrays["steered"]
        targets = (arrays["targets"] + 1) * 32
        indexes = arrays["target_indices"]
    n = len(baseline)
    if steered.shape != (n * len(indexes), 64, 64, 3) or baseline.shape != (n, 64, 64, 3):
        raise ValueError("The archive must match a 64 px fixed-latent geometry panel.")
    box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)
    estimates = [
        np.stack([model.detect(image[:, :, ::-1].copy(), box)[0] for image in images])
        for images in (baseline, steered)
    ]
    before = np.tile(estimates[0], (len(indexes), 1, 1))
    after = estimates[1]
    target = np.repeat(targets, n, axis=0)
    swapped = np.repeat(np.roll(targets, 1, axis=0), n, axis=0)
    result = pd.DataFrame({
        "target_validation_index": np.repeat(indexes, n),
        "latent_index": np.tile(np.arange(n), len(indexes)),
        "baseline_error_px": np.linalg.norm(before[:, :, :2] - target, axis=-1).mean(axis=1),
        "steered_error_px": np.linalg.norm(after[:, :, :2] - target, axis=-1).mean(axis=1),
        "swapped_target_error_px": np.linalg.norm(after[:, :, :2] - swapped, axis=-1).mean(axis=1),
        "baseline_confidence": before[:, :, 2].mean(axis=1),
        "steered_confidence": after[:, :, 2].mean(axis=1),
    })
    result.to_csv(args.portraits.with_name("hrnet-errors.csv"), index=False)
    valid = result.baseline_confidence.ge(.3) & result.steered_confidence.ge(.3)
    print("Pairs with both confidence scores ≥ 0.3:", int(valid.sum()), "/", len(valid))
    print(result.loc[valid].iloc[:, 2:].mean().to_string())
    print("Closer to requested than swapped:", (result.steered_error_px < result.swapped_target_error_px)[valid].sum())


if __name__ == "__main__":
    main()
