"""Compare eye-window chroma on cached, same-noise diffusion samples."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.repair_anime_eyes import LEFT, RIGHT, detector_with_scores
from scripts.run_anime_unet_heatmaps import load
from src.face_balance import face_balance
from src.unet_heatmaps import eye_aperture, eye_colour_difference, harmonise_eyes


def measure(images, points, scores):
    yaw, _, valid = face_balance(points)
    eye_confidence = torch.stack([scores[:, eye].mean(1) for eye in (LEFT, RIGHT)], dim=1)
    aperture = torch.stack([eye_aperture(points, eye) for eye in (LEFT, RIGHT)], dim=1)
    eligible = valid & (eye_confidence >= .5).all(1) & (aperture >= .15).all(1) & (yaw.abs() <= .2)
    return pd.DataFrame({"sample_index": np.arange(len(images)), "eligible": eligible.numpy(),
                         "chroma_gap": eye_colour_difference(images, points).numpy()})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, help="NPZ with w1 and one array per other guidance weight")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    with np.load(args.pilot, allow_pickle=False) as pilot:
        groups = {key: pilot[key] for key in pilot.files}
    if "w1" not in groups:
        parser.error("the NPZ must contain an unguided w1 group")
    count = len(groups["w1"])
    if any(images.shape != (count, 64, 64, 3) or images.dtype != np.uint8 for images in groups.values()):
        parser.error("each guidance group must contain the same number of 64 px RGB uint8 images")
    val, _ = load(Path(__file__).resolve().parents[1])["val"]
    order = np.random.default_rng(90302).permutation(len(val))
    if not 0 < count <= len(val):
        parser.error("sample count must be positive and fit within the validation set")
    groups = {"Real validation": val[order[:count]].numpy(), **groups}

    measurements = {}
    for label, images in groups.items():
        points, scores = estimate(images)
        measurements[label] = measure(images, points, scores)
        if label == "w1":
            edited, changed = harmonise_eyes(images, points, scores)
            edited_points, edited_scores = estimate(edited)
            measurements["w1 + eye colour"] = measure(edited, edited_points, edited_scores)
            measurements["w1 + eye colour"]["colour_edited"] = changed
    baseline = measurements["w1"]
    summaries, paired = [], []
    for label, frame in measurements.items():
        eligible = frame.eligible
        gap = frame.chroma_gap
        summaries.append({"group": label, "n": count, "eligible": int(eligible.sum()),
                          "median_chroma_gap": gap.median(), "above_20": int((gap > 20).sum()),
                          "eligible_median_gap": gap[eligible].median(),
                          "eligible_above_20": int((gap[eligible] > 20).sum())})
        if label not in {"Real validation", "w1"}:
            common = eligible & baseline.eligible
            before, after = baseline.chroma_gap[common] > 20, gap[common] > 20
            paired.append({"group": label, "eligible_in_both": int(common.sum()),
                           "above_to_below_or_equal": int((before & ~after).sum()),
                           "below_or_equal_to_above": int((~before & after).sum())})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(measurements, names=["group"]).reset_index(level=0).to_csv(args.out / "eye-readings.csv", index=False)
    pd.DataFrame(paired).to_csv(args.out / "paired-eye-readings.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out / "eye-summary.csv", index=False)
    print(summary.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
