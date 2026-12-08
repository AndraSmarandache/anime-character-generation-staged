"""Test a bounded, pose-aware correction to clean EDM predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.portrait_review import blind_pairs
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.face_balance import PoseBalanceLoss, fit_balance
from src.landmarks import LandmarkProbe
from src.portrait_grid import labelled_rows, to_uint8


def balance_correction(prediction, geometry, step_size):
    with torch.enable_grad():
        estimate = prediction.detach().requires_grad_(True)
        distance, tolerance, weight, _, _ = geometry.measure(estimate.clamp(-1, 1))
        gradient, = torch.autograd.grad(distance.sum(), estimate)
    excess = ((distance.detach() - tolerance) / tolerance.clamp_min(.02)).clamp(0, 1)
    strength = step_size * excess * weight.detach()
    gradient = gradient - gradient.mean(dim=(-2, -1), keepdim=True)
    scale = gradient.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1.e-12)
    return (strength[:, None, None, None] * gradient / scale), strength


def evaluate_geometry(out, ordinary, guided, calibration, detector_path, seed):
    from scripts.compare_anime_diffusion_checkpoints import layout_error
    from scripts.repair_anime_eyes import detector_with_scores

    estimate = detector_with_scores(detector_path / "deps", detector_path / "model.safetensors")
    y1, valid1, e1 = layout_error(*estimate(ordinary), calibration)
    y2, valid2, e2 = layout_error(*estimate(guided), calibration)
    common = valid1 & valid2
    distance = np.abs(ordinary.astype(np.float32) - guided).mean((1, 2, 3))
    rows = pd.DataFrame({"index": np.arange(len(ordinary)), "rgb_mae": distance, "both_valid": common.numpy(),
                         "ordinary_yaw": y1.numpy(), "guided_yaw": y2.numpy(),
                         "ordinary_shape_error": e1.numpy(), "guided_shape_error": e2.numpy()})
    rows.to_csv(out / "independent-geometry.csv", index=False)
    rng = np.random.default_rng(seed)
    summary = []
    frontal = common & (y1.abs() <= .2) & (y2.abs() <= .2)
    for label, mask in (("All jointly usable", common), ("Both near frontal", frontal)):
        before, after = e1[mask].numpy(), e2[mask].numpy()
        if len(before):
            change = after - before
            boot = rng.integers(len(change), size=(10_000, len(change)))
            low, high = np.quantile(change[boot].mean(1), (.025, .975))
            summary.append({"subset": label, "n": len(change), "ordinary_median": np.median(before),
                            "guided_median": np.median(after), "mean_change": change.mean(), "ci_low": low, "ci_high": high})
    scores = pd.DataFrame(summary)
    scores.to_csv(out / "independent-summary.csv", index=False)
    print(scores.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path, help="ordinary CPU sampling archive for this checkpoint")
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--step-size", type=float, default=.08)
    parser.add_argument("--interval", type=float, nargs=2, default=(.8, 5.))
    parser.add_argument("--calibrate-probe", action="store_true", help="fit the real-face tolerance to this probe's predictions")
    parser.add_argument("--detector", type=Path, help="external landmark detector directory for an independent review")
    args = parser.parse_args()
    if args.count < 24 or not 0 < args.step_size <= 1 or not 0 <= args.interval[0] < args.interval[1]:
        parser.error("supply at least 24 draws, a step size in (0, 1] and an increasing noise interval")
    torch.set_num_threads(4)
    model, step, config = load_ema(args.checkpoint)
    if config.get("layout_channels", 0):
        parser.error("supply an unconditional denoiser")
    with np.load(args.reference, allow_pickle=False) as archive:
        if (int(archive["checkpoint_step"]) != step or len(archive["images"]) < args.count
                or float(archive["guidance"]) != 1 or float(archive["churn"]) != 0
                or bool(archive.get("flip_average", False)) or "guide_points" in archive):
            parser.error("supply enough ordinary Heun draws from the same EMA")
        reference, seed, steps = archive["images"][:args.count], int(archive["seed"]), int(archive["heun_steps"])
    root = Path(__file__).resolve().parents[1]
    excluded = reviewed_exclusions(args.reviewed_exclusions)
    train, points = load(root, exclude_paths=excluded, splits=("train",))["train"]
    annotation_calibration = fit_balance(points)
    calibration = annotation_calibration
    probe = LandmarkProbe().eval().requires_grad_(False)
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    if args.calibrate_probe:
        ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + 17))[:1024]
        with torch.no_grad():
            points = torch.cat([probe(pixels(train[batch], "cpu")) for batch in ids.split(32)])
        calibration = fit_balance(points)
    geometry = PoseBalanceLoss(probe, calibration)
    noise = torch.randn(args.count, 3, 64, 64, generator=torch.Generator().manual_seed(seed))
    predictions, activity = [], []

    def guided(x, sigma):
        clean = model(x, sigma)
        level = float(sigma[0])
        if not args.interval[0] <= level <= args.interval[1]:
            return clean
        correction, strength = balance_correction(clean, geometry, args.step_size)
        activity.append({"sigma": level, "images": len(x), "active": int((strength > 0).sum()),
                         "max_step": float(correction.abs().max())})
        return clean - correction

    args.out.mkdir(parents=True, exist_ok=False)
    settings = {"source": "probe predictions" if args.calibrate_probe else "annotations", "images": len(points),
                "tolerance": calibration["tolerance"].tolist(), "edges": calibration["edges"].tolist()}
    (args.out / "calibration.json").write_text(json.dumps(settings, indent=2) + "\n")
    for batch in noise.split(16):
        predictions.append(to_uint8(sample(guided, batch, steps=steps)))
        print(f"Sampled {sum(len(group) for group in predictions)}/{args.count} guided portraits", flush=True)
    images = np.concatenate(predictions)
    pd.DataFrame(activity).to_csv(args.out/"guidance-activity.csv", index=False)
    labelled_rows([("Ordinary EMA", reference[:8]), ("Pose correction", images[:8])], args.out/"comparison.png")
    blind_pairs(reference[:24], images[:24], np.random.default_rng(seed + 7), args.out, alternative="guided")
    np.savez_compressed(args.out/"portraits.npz", ordinary=reference, guided=images, seed=seed,
                        checkpoint_step=step, heun_steps=steps, interval=args.interval, step_size=args.step_size)
    if args.detector is not None:
        evaluate_geometry(args.out, reference, images, annotation_calibration, args.detector, seed + 3)


if __name__ == "__main__":
    main()
