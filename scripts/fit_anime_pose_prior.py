"""Fit and audit a three-component pose prior on the landmark training split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.face_balance import face_balance, fit_balance
from src.landmark_prior import POSE_NAMES, fit_pose_prior, pose_groups, sample_pose_prior


def summarize(labels, points, training, calibration):
    rows = []
    tree = cKDTree(training.flatten(1).numpy())
    for name, shapes in zip(labels, points, strict=True):
        yaw, residual, valid = face_balance(shapes)
        groups = pose_groups(yaw.numpy())
        bins = (yaw[:, None] >= calibration["edges"]).sum(1)
        distance = (residual - calibration["baseline"][bins]).abs().mean(1).numpy()
        nearest, _ = tree.query(shapes.flatten(1).numpy(), workers=2)
        nearest *= 32 / np.sqrt(28)
        for group, label in enumerate(POSE_NAMES):
            mask = (groups == group) & valid.numpy()
            if mask.any():
                rows.append({"group": name, "pose": label, "n": int(mask.sum()),
                             "median_abs_yaw": np.median(np.abs(yaw.numpy()[mask])),
                             "median_shape_error": np.median(distance[mask]),
                             "median_train_distance_px": np.median(nearest[mask]),
                             "exact_training_shapes": int((nearest[mask] == 0).sum())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--align-eyes", action="store_true", help="fit shapes after removing crop placement, roll and scale")
    parser.add_argument("--local-jitter", type=float, default=0.,
                        help="scale covariance around each selected anchor instead of the pose-group mean")
    args = parser.parse_args()
    torch.set_num_threads(3)
    exclusions = sorted(reviewed_exclusions(args.reviewed_exclusions))
    data = load(Path(__file__).resolve().parents[1], exclude_paths=exclusions)
    training, validation = (data[split][1] for split in ("train", "val"))
    yaw, _, valid = face_balance(training)
    valid_val = face_balance(validation)[2]
    prior = fit_pose_prior(training, align_eyes=args.align_eyes, local_jitter=args.local_jitter)
    rng = np.random.default_rng(args.seed)
    train_ids = rng.choice(np.flatnonzero(valid.numpy()), 512, replace=False)
    val_ids = rng.choice(np.flatnonzero(valid_val.numpy()), 512, replace=False)
    proposed = sample_pose_prior(prior, pose_groups(yaw[train_ids].numpy()), rng, anchors=training[train_ids])
    summary = summarize(("Held-out shapes", "Empirical guides", "Fitted guides"),
                        (validation[val_ids], training[train_ids], proposed), training[valid], fit_balance(training))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "pose-prior.npz", **prior, excluded_paths=np.array(exclusions, dtype=str))
    pd.DataFrame({"pose": POSE_NAMES, "training_shapes": prior["counts"], "components": prior["ranks"],
                  "target_variance": prior["variance"]}).to_csv(args.out / "fit.csv", index=False)
    summary.to_csv(args.out / "shape-summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
