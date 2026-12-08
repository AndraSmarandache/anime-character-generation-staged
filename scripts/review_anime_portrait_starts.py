"""Audit source resemblance and face geometry after coarse or full portrait starts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_anime_diffusion_eyes import measure
from scripts.compare_anime_diffusion_checkpoints import layout_error, pose_summary
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.face_balance import fit_balance


def block_means(images):
    return images.reshape(-1, 8, 8, 8, 8, 3).mean((2, 4))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="an extended portrait-start comparison archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    labels = {"source": "Synthetic source", "ordinary": "Ordinary full schedule", "control": "Short noise-only",
              "guided": "Full portrait start", "coarse": "Coarse portrait start"}
    with np.load(args.samples, allow_pickle=False) as archive:
        groups = {key: archive[key] for key in labels}
    source = groups["source"]
    if len(source) < 24 or any(v.dtype != np.uint8 or v.shape != (len(source), 64, 64, 3) for v in groups.values()):
        parser.error("supply matching batches of at least 24 RGB portraits at 64 px")

    torch.set_num_threads(3)
    root = Path(__file__).resolve().parents[1]
    reference = load(root, exclude_paths=reviewed_exclusions(args.reviewed_exclusions), splits=("train",))["train"][1]
    calibration = fit_balance(reference)
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    source_points, source_confidence = estimate(source)
    source_yaw, source_visible, _ = layout_error(source_points, source_confidence, calibration)
    target_rgb = block_means(source)
    rows = []
    for key, images in groups.items():
        points, confidence = (source_points, source_confidence) if key == "source" else estimate(images)
        yaw, visible, error = layout_error(points, confidence, calibration)
        shared = visible & source_visible
        turned = shared & source_yaw.abs().gt(.2)
        eyes = measure(images, points, confidence)
        rows.append({"group": labels[key], "n": len(images), "mean_coarse_rgb_error": np.abs(block_means(images) - target_rgb).mean(),
                     "visible_pairs": int(shared.sum()), "turned_pairs": int(turned.sum()),
                     "same_turn_side": int((yaw[turned] * source_yaw[turned] > 0).sum()),
                     "eligible_eyes": int(eyes.eligible.sum()),
                     "colour_gaps_over_20": int((eyes.eligible & (eyes.chroma_gap > 20)).sum()),
                     **pose_summary(yaw, visible, error)})

    args.out.mkdir(parents=True, exist_ok=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "source-and-anatomy.csv", index=False)
    for reference_key, folder in (("ordinary", "ordinary-vs-coarse"), ("guided", "full-vs-coarse")):
        out = args.out / folder
        out.mkdir()
        blind_pairs(groups[reference_key][:24], groups["coarse"][:24], np.random.default_rng(args.seed), out, alternative="coarse")
    print(summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
