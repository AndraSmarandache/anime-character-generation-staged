"""Review matched real-only, routed and two-stage draws at the same starting noise."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.compare_anime_diffusion_checkpoints import layout_error, pose_summary
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.review_anime_portrait_starts import block_means
from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.face_balance import fit_balance
from src.portrait_grid import labelled_rows


def read_sample(path):
    with np.load(path, allow_pickle=False) as sample:
        return dict(sample)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real_only", type=Path)
    parser.add_argument("routed", type=Path)
    parser.add_argument("handoff", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    control, routed, handoff = map(read_sample, (args.real_only, args.routed, args.handoff))
    settings = ("seed", "heun_steps", "checkpoint_step", "training_parent_step", "training_setup", "churn", "churn_seed")
    finishes_routed = bool(handoff.get("synthetic_high_noise", False))
    final_model = routed if finishes_routed else control
    if (any(not np.array_equal(sample[key], control[key]) for sample in (routed, handoff) for key in settings)
            or any(float(sample["guidance"]) != 1. for sample in (control, routed))
            or float(handoff["guidance"]) != 0. or int(handoff["guide_step"]) != int(routed["checkpoint_step"])
            or int(control["synthetic_per_batch"])
            or any(not np.array_equal(handoff[key], final_model[key]) for key in ("synthetic_per_batch", "synthetic_hash"))
            or not bool(routed.get("synthetic_high_noise", False))):
        parser.error("supply matched real-only and routed draws and a handoff between their checkpoints")
    names = ("Real only", "Noisiest-slot mix", "Real-first handoff" if finishes_routed else "Two-stage denoising")
    groups = {name: sample["images"][:24] for name, sample in zip(names, (control, routed, handoff), strict=True)}
    if any(v.dtype != np.uint8 or v.shape != (24, 64, 64, 3) for v in groups.values()):
        parser.error("supply at least 24 native RGB portraits for each approach")

    torch.set_num_threads(3)
    root = Path(__file__).resolve().parents[1]
    reference = load(root, exclude_paths=reviewed_exclusions(args.reviewed_exclusions), splits=("train",))["train"][1]
    calibration = fit_balance(reference)
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    real_pixels = groups[names[0]].astype(np.int16)
    real_coarse = block_means(real_pixels)
    rows = []
    for name, images in groups.items():
        rgb = np.abs(real_pixels - images).mean((1, 2, 3))
        coarse = np.abs(real_coarse - block_means(images)).mean((1, 2, 3))
        pose = pose_summary(*layout_error(*estimate(images), calibration))
        rows.append({"group": name, "n": len(images), "median_rgb_change": np.median(rgb),
                     "median_coarse_rgb_change": np.median(coarse), **pose})

    args.out.mkdir(parents=True, exist_ok=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "handoff-summary.csv", index=False)
    labelled_rows([(name, images[:8]) for name, images in groups.items()], args.out / "comparison.png", scale=2)
    for i, (name, folder) in enumerate(zip(names[:2], ("real-vs-handoff", "routed-vs-handoff"), strict=True)):
        panel = args.out / folder
        panel.mkdir()
        blind_pairs(groups[name], groups[names[2]], np.random.default_rng(args.seed + i), panel, alternative="handoff")
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
