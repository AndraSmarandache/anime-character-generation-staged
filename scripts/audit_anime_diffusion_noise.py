"""Measure local detail and whole-face geometry at fixed reconstruction noise levels."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from scripts.run_anime_unet_heatmaps import load, masked_l1, pixels, reviewed_exclusions
from scripts.train_anime_context_repair import gradient_error
from src.diffusion_checkpoints import load_ema
from src.face_balance import face_balance
from src.landmarks import LandmarkProbe
from src.portrait_components import component_maps
from src.portrait_grid import labelled_rows, to_uint8


NOISE_LEVELS = (.08, .30, .585, 1.1, 1.9, 3.26)


@torch.inference_mode()
def audit(model, probe, clean, points, noise):
    maps = component_maps(points).amax(1, keepdim=True)
    target = probe(clean)
    rows, grid = [], []
    for sigma in NOISE_LEVELS:
        inputs = clean + sigma * noise
        reconstructed = torch.cat([model(batch, batch.new_full((len(batch),), sigma)).clamp(-1, 1)
                                   for batch in inputs.split(16)])
        found = probe(reconstructed)
        displacement = (found - target).norm(dim=-1) * 32
        residual = reconstructed - clean
        rows.append({
            "sigma": sigma,
            "n": len(clean),
            "valid_probe_estimates": int(face_balance(found)[2].sum()),
            "component_rgb_mae": float(masked_l1(reconstructed, clean, maps).mean() * 127.5),
            "component_gradient_mae": float(gradient_error(reconstructed, clean, maps).mean() * 127.5),
            "median_eye_displacement_px": float(displacement[:, 11:23].mean(1).quantile(.5)),
            "median_face_displacement_px": float(displacement.mean(1).quantile(.5)),
            "coarse_rgb_mae": float(F.avg_pool2d(residual, 4).abs().mean() * 127.5),
        })
        grid.append((f"Noise σ = {sigma:g}", to_uint8(reconstructed[:8])))
    return rows, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--validation-inputs", required=True, type=Path)
    parser.add_argument("--reviewed-exclusions", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)

    root = Path(__file__).resolve().parents[1]
    exclusions = reviewed_exclusions(args.reviewed_exclusions)
    images, points, paths = load(root, include_paths=True, exclude_paths=exclusions, splits=("val",))["val"]
    targets = pd.read_csv(args.validation_inputs, usecols=["archive_path"]).archive_path
    order = pd.Index(paths).get_indexer(targets)
    if len(order) < 8 or targets.duplicated().any() or (order < 0).any():
        parser.error("select at least eight distinct crops from the screened validation split")
    clean, points = pixels(images[order], "cpu"), points[order]
    if not face_balance(points)[2].all():
        parser.error("selected clean crops must pass the landmark geometry check")
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(args.seed))

    probe = LandmarkProbe().eval()
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    args.out.mkdir(parents=True, exist_ok=False)
    outputs = []
    for index, checkpoint in enumerate(args.checkpoints, start=1):
        model, step, _ = load_ema(checkpoint)
        rows, grid = audit(model, probe, clean, points, noise)
        outputs.extend({"run": checkpoint.parent.name, "step": step, **row} for row in rows)
        labelled_rows([("Clean validation", to_uint8(clean[:8])), *grid], args.out / f"reconstruction-{index}.png")
    pd.DataFrame(outputs).to_csv(args.out / "noise-audit.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
