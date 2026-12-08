"""Measure matched luminance edges on noisy held-out portraits in three EDM checkpoints."""
import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.run_anime_unet_heatmaps import load, pixels
from src.diffusion import luminance_edges, trajectory_feature_error
from src.diffusion_checkpoints import load_ema
from src.face_balance import face_balance
from src.face_edges import signed_contour_loss, signed_luminance_edges
from src.haar import detail_bands
from src.landmarks import LandmarkProbe
from src.unet_heatmaps import REGIONS, box_mask


EDGE_REGIONS = ("left_eye", "right_eye", "mouth")
REGION_METRICS = tuple(f"{part}_signed_edge_mae" for part in EDGE_REGIONS)


def edge_readings(predicted, target_edges):
    predicted_edges = torch.cat([edges.flatten(1) for edges in luminance_edges(predicted)], dim=1)
    difference = predicted_edges - target_edges
    edge = target_edges >= .2
    smooth = target_edges <= .03
    return {
        "edge_mae": difference.abs().mean(1) * 127.5,
        "edge_contrast_error": (difference * edge).sum(1).div(edge.sum(1)) * 127.5,
        "smooth_region_error": (difference.abs() * smooth).sum(1).div(smooth.sum(1)) * 127.5,
    }


def region_masks(points):
    masks = {}
    for part in EDGE_REGIONS:
        box = box_mask(points[:, REGIONS[part]], 3)[:, 0, 8:-8, 8:-8].bool()
        masks[part] = (box[:, :, 1:] & box[:, :, :-1], box[:, 1:, :] & box[:, :-1, :])
    return masks


def region_edge_readings(predicted, reference_edges, masks):
    predicted_edges = signed_luminance_edges(predicted[:, :, 8:-8, 8:-8])
    differences = [(drawn - target).abs() for drawn, target in zip(predicted_edges, reference_edges, strict=True)]
    values = {}
    for part, pair in masks.items():
        count = sum(mask.sum((1, 2)) for mask in pair)
        error = sum((difference * mask).sum((1, 2)) for difference, mask in zip(differences, pair, strict=True))
        values[f"{part}_signed_edge_mae"] = (error * 127.5 / count.clamp_min(1)).masked_fill(count == 0, torch.nan)
    return values


def pose_draw(points, rng):
    yaw, _, valid = face_balance(points)
    groups = {"Left turn": yaw < -.2, "Frontal": yaw.abs() <= .2, "Right turn": yaw > .2}
    indices = {}
    for name, mask in groups.items():
        pool = (mask & valid).nonzero().flatten()
        indices[name] = pool[torch.randperm(len(pool), generator=rng)[:32]]
    return indices


def pose_readings(drawn, target, points, probe):
    coarse_drawn, coarse_target = (F.avg_pool2d(image, 8) for image in (drawn, target))
    fine_drawn, fine_target = (image - F.interpolate(coarse, size=image.shape[-2:], mode="bilinear", align_corners=False)
                               for image, coarse in ((drawn, coarse_drawn), (target, coarse_target)))
    energy = fine_target.square().mean((1, 2, 3)).clamp_min(1.e-8)
    detected = probe(drawn.clamp(-1, 1))
    return {
        "coarse_mae": (coarse_drawn - coarse_target).abs().mean((1, 2, 3)) * 127.5,
        "fine_mae": (fine_drawn - fine_target).abs().mean((1, 2, 3)) * 127.5,
        "fine_energy_ratio": fine_drawn.square().mean((1, 2, 3)) / energy,
        "landmark_error_px": (detected - points).norm(dim=-1).mean(1) * 32,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("uniform", type=Path)
    parser.add_argument("candidate", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--adversarial", action="store_true", help="measure the effect of an adversarial loss")
    variant.add_argument("--perceptual", action="store_true", help="measure the effect on both edges and frozen features")
    variant.add_argument("--wavelet", action="store_true", help="measure residual detail at two Haar scales")
    variant.add_argument("--signed-edge", action="store_true", help="measure weighted signed luminance differences")
    variant.add_argument("--bottleneck", action="store_true", help="compare shape and detail by held-out head turn")
    parser.add_argument("--landmark-probe", type=Path, help="probe trained independently of the two denoisers")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=27320)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.bottleneck != (args.landmark_probe is not None):
        parser.error("use --bottleneck and --landmark-probe together")
    torch.set_num_threads(3)
    parent, step, _ = load_ema(args.parent, args.device)
    uniform, count, baseline = load_ema(args.uniform, args.device)
    candidate, comparison_count, experiment = load_ema(args.candidate, args.device)
    methods = {"perceptual": "Perceptual", "adversarial": "Adversarial", "wavelet": "Wavelet", "signed_edge": "Signed edge",
               "bottleneck": "Bottleneck"}
    method = next((label for flag, label in methods.items() if getattr(args, flag)), "Contour")
    weight = f"{method.lower().replace(' ', '_')}_weight"
    fields = ("parent_step", "seed", "batch", "base", "dropout", "lr", "warmup",
              "ema_halflife_kimg", "ema_rampup", "device", "precision", "excluded_paths", "face_weight")
    key = "bottleneck_blocks" if args.bottleneck else weight
    first, second = (config.get(key, 0) for config in (baseline, experiment))
    if (count != comparison_count or baseline.get("parent_step") != step
            or any(baseline.get(field) != experiment.get(field) for field in fields) or first != 0 or second <= 0):
        parser.error(f"supply an original EMA and two matched continuations that differ in {key}")
    if args.perceptual:
        with args.parent.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != experiment.get("perceptual_teacher_hash"):
                parser.error("the original EMA must be the perceptual teacher")

    images, points, paths = load(Path(__file__).resolve().parents[1], include_paths=True,
                                 exclude_paths=baseline.get("excluded_paths", []))["val"]
    rng = torch.Generator().manual_seed(args.seed)
    if args.bottleneck:
        batches = [(pose, part) for pose, ids in pose_draw(points, rng).items() for part in ids.split(8) if len(part)]
        grouping, sigmas = ["sigma", "pose"], (.3, 1., 3., 8.)
        probe = LandmarkProbe().to(args.device).eval()
        probe.load_state_dict(torch.load(args.landmark_probe, map_location="cpu", weights_only=True))
    else:
        batches = [(None, part) for part in torch.randperm(len(images), generator=rng)[:96].split(8)]
        grouping, sigmas = ["sigma"], (.09, .3, .5, 1.)
    if args.signed_edge:
        yaw, _, valid = face_balance(points)
        poses = np.where(~valid.numpy(), "Uncertain", np.where(yaw.abs().numpy() <= .2, "Near frontal", "Other angle"))
    models = {"Original EMA": parent, "Uniform": uniform, method: candidate}
    rows = []
    for sigma in sigmas:
        for pose, batch in batches:
            target = pixels(images[batch], args.device)
            target_edges = torch.cat([edges.flatten(1) for edges in luminance_edges(target)], dim=1)
            corrupt = target + sigma * torch.randn(target.shape, generator=rng).to(args.device)
            level = torch.full((len(target),), sigma, device=args.device)
            descriptor = {} if pose is None else {"pose": pose}
            pose_targets = None if pose is None else points[batch].to(args.device)
            if args.signed_edge:
                masks = region_masks(points[batch].to(args.device))
                reference_edges = signed_luminance_edges(target[:, :, 8:-8, 8:-8])
            for label, model in models.items():
                drawn = model(corrupt, level)
                measurements = edge_readings(drawn, target_edges)
                measurements["rgb_mae"] = (drawn - target).abs().mean((1, 2, 3)) * 127.5
                if args.signed_edge:
                    measurements["weighted_signed_edge_mae"] = signed_contour_loss(drawn, target, per_image=True) * 127.5
                    measurements.update(region_edge_readings(drawn, reference_edges, masks))
                if args.perceptual:
                    measurements["frozen_feature_mse"] = trajectory_feature_error(parent, corrupt, target, drawn, level)
                if args.wavelet:
                    fine, coarse = detail_bands((drawn - target).float())
                    measurements["haar_fine_rmse"] = fine.square().mean((1, 2, 3)).sqrt() * 127.5
                    measurements["haar_coarse_rmse"] = coarse.square().mean((1, 2, 3)).sqrt() * 127.5
                if pose_targets is not None:
                    measurements.update(pose_readings(drawn, target, pose_targets, probe))
                measurements = {name: value.cpu().numpy() for name, value in measurements.items()}
                rows.extend({"evaluated_path": paths[idx], "group": label, "sigma": sigma,
                             **({"pose": poses[idx]} if args.signed_edge else descriptor),
                             **{name: float(value[i]) for name, value in measurements.items()}}
                            for i, idx in enumerate(batch.tolist()))
    frames = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    frames.to_csv(args.out / "denoising-records.csv", index=False)
    summary = frames.groupby(["group", *grouping], as_index=False).mean(numeric_only=True)
    summary.to_csv(args.out / "denoising-summary.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)

    rng = np.random.default_rng(args.seed + 1)
    effects = []
    metrics = ("edge_mae", "edge_contrast_error", "smooth_region_error", "rgb_mae")
    if args.signed_edge:
        metrics += ("weighted_signed_edge_mae", *REGION_METRICS)
        local_stats = frames.groupby(["group", "sigma", "pose"])[list(REGION_METRICS)].agg(["mean", "count"])
        local_stats.columns = ["_".join(values) for values in local_stats.columns]
        local_stats.reset_index().to_csv(args.out / "regional-summary.csv", index=False)
    if args.perceptual:
        metrics += ("frozen_feature_mse",)
    if args.wavelet:
        metrics += ("haar_fine_rmse", "haar_coarse_rmse")
    if args.bottleneck:
        metrics += ("coarse_mae", "fine_mae", "fine_energy_ratio", "landmark_error_px")
    for values, frame in frames.groupby(grouping):
        descriptor = dict(zip(grouping, values, strict=True))
        for metric in metrics:
            paired = frame.pivot(index="evaluated_path", columns="group", values=metric).dropna()
            if paired.empty:
                continue
            resampling = rng.integers(len(paired), size=(10_000, len(paired)))
            for reference in ("Original EMA", "Uniform"):
                difference = (paired[method] - paired[reference]).to_numpy()
                lower, upper = np.quantile(difference[resampling].mean(1), (.025, .975))
                effects.append({**descriptor, "metric": metric, "reference": reference, "n": len(paired),
                                f"{method.lower()}_minus_reference": difference.mean(), "ci_low": lower, "ci_high": upper})
    pd.DataFrame(effects).to_csv(args.out / "paired-effects.csv", index=False)


if __name__ == "__main__":
    main()
