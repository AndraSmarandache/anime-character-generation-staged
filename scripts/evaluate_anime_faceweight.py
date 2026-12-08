"""Compare matched EDM continuations with uniform and landmark-weighted losses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
import torch

from scripts.audit_anime_diffusion_eyes import measure
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import LEFT, RIGHT, detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels
from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.face_balance import face_balance, fit_balance
from src.stylegan import landmark_heatmaps
from src.unet_heatmaps import eye_aperture


def denoising_errors(models, images, points, rng):
    rows = []
    for sigma in (.2, .5, 1.5):
        noise = torch.randn(images.shape, generator=rng)
        for start in range(0, len(images), 8):
            group = slice(start, start + 8)
            target = pixels(images[group], "cpu")
            corrupt = target + sigma * noise[group].permute(0, 3, 1, 2)
            mask = landmark_heatmaps(points[group], 64).amax(dim=1) >= .5
            level = torch.full((len(target),), sigma)
            for name, model in models.items():
                error = (model(corrupt, level) - target).abs().mean(1) * 127.5
                regions = {"all": error.mean((1, 2))}
                for label, region in (("landmark", mask), ("rest", ~mask)):
                    area = region.sum((1, 2))
                    regions[label] = ((error * region).sum((1, 2)) / area.clamp_min(1)).masked_fill(area == 0, float("nan"))
                rows.extend({"sigma": sigma, "group": name, "sample": start + i,
                             **{region: values[i].item() for region, values in regions.items()}} for i in range(len(target)))
    return pd.DataFrame(rows)


def eye_gaps(estimate, images, calibration=None):
    points, confidence = estimate(images)
    result = measure(images, points, confidence)
    left = eye_aperture(points, LEFT).clamp_min(.02)
    right = eye_aperture(points, RIGHT).clamp_min(.02)
    result["aperture_gap"] = (left / right).log().abs().numpy()
    if calibration is not None:
        yaw, residual, valid = face_balance(points)
        pose_bin = (yaw[:, None] >= calibration["edges"]).sum(1)
        error = (residual - calibration["baseline"][pose_bin]).abs().mean(1)
        result["pose_proxy"] = yaw.numpy()
        result["geometry_confident"] = (valid & (confidence.mean(1) >= .5)).numpy()
        result["shape_error"] = error.numpy()
    return result


def geometry_summary(readings):
    rows = []
    for label, frame in readings.items():
        near = frame.pose_proxy.abs() <= .2
        for pose, subset in (("Near frontal", near), ("Other angle", ~near)):
            eligible = frame.geometry_confident & subset
            rows.append({"group": label, "pose": pose, "n": int(eligible.sum()),
                         "median_shape_error": frame.loc[eligible, "shape_error"].median()})
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "control", "weighted"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21508)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    if not 24 <= args.count <= 512:
        parser.error("use between 24 and 512 fresh portraits")
    torch.set_num_threads(4)
    parent, parent_step, _ = load_ema(args.parent)
    control, control_steps, settings = load_ema(args.control)
    weighted, weighted_steps, alternative = load_ema(args.weighted)
    matched = ("seed", "batch", "base", "dropout", "lr", "warmup", "ema_halflife_kimg", "ema_rampup",
               "device", "precision")
    if (control_steps != weighted_steps or any(settings[key] != alternative[key] for key in matched)
            or settings["parent_step"] != parent_step or alternative["parent_step"] != parent_step
            or settings["face_weight"] != 0 or alternative["face_weight"] <= 0):
        parser.error("supply matched continuations from the same parent EMA")

    data = load(Path(__file__).resolve().parents[1])
    validation, points = data["val"]
    rng = torch.Generator().manual_seed(args.seed)
    reference = torch.randperm(len(validation), generator=rng)[:max(args.count, 128)]
    args.out.mkdir(parents=True, exist_ok=False)
    models = {"Original EMA": parent, "Uniform loss": control, "Landmark-weighted loss": weighted}
    errors = denoising_errors(models, validation[reference[:96]], points[reference[:96]], rng)
    errors.to_csv(args.out / "denoising-errors.csv", index=False)
    summary = errors.groupby(["sigma", "group"], as_index=False)[["all", "landmark", "rest"]].mean()
    summary.to_csv(args.out / "denoising-summary.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)

    noises = torch.randn(args.count, 3, 64, 64, generator=torch.Generator().manual_seed(args.seed + 1))
    images = {}
    for name, model in list(models.items())[1:]:
        images[name] = to_uint8(torch.cat([sample(model, batch, steps=18) for batch in noises.split(16)]))
        print(f"Sampled {args.count} portraits with {name.lower()}", flush=True)
    first, second = images.values()
    np.savez_compressed(args.out / "portraits.npz", control=first, weighted=second, validation_index=reference[:args.count].numpy())
    blind_pairs(first[:24], second[:24], np.random.default_rng(args.seed + 2), args.out, alternative="weighted")
    labelled_rows([(name, batch[:8]) for name, batch in images.items()], args.out / "comparison.png", label_width=300)

    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    calibration = fit_balance(data["train"][1])
    readings = {name: eye_gaps(estimate, group, calibration) for name, group in {
        "Real validation": validation[reference[:args.count]].numpy(), **images}.items()}
    pd.concat(readings, names=["group"]).reset_index(level=0).to_csv(args.out / "eye-readings.csv", index=False)
    geometry_summary(readings).to_csv(args.out / "geometry-summary.csv", index=False)
    first, second = list(readings.values())[1:]
    eligible = first.eligible & second.eligible
    counts = []
    for metric, threshold in (("chroma_gap", 20.), ("aperture_gap", .5)):
        before, after = first[metric] > threshold, second[metric] > threshold
        improved, worsened = int((eligible & before & ~after).sum()), int((eligible & ~before & after).sum())
        counts.append({"metric": metric, "eligible_in_both": int(eligible.sum()), "improved": improved,
                       "worsened": worsened, "exact_mcnemar_p": binomtest(improved, improved + worsened).pvalue
                       if improved + worsened else 1.})
    paired = pd.DataFrame(counts)
    paired.to_csv(args.out / "paired-eye-changes.csv", index=False)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
