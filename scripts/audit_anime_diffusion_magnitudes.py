"""Measure residual branch scales on fixed screened validation crops."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_anime_unet_heatmaps import load, pixels
from src.diffusion_checkpoints import load_ema


def rms(values):
    return values.float().square().mean().sqrt().item()


@torch.inference_mode()
def measure(checkpoint, clean, noise):
    model, step, _ = load_ema(checkpoint)
    stages = {"Encoder 64 px": model.net.down[0][0], "Bottleneck 8 px": model.net.middle[2],
              "Decoder 64 px": model.net.up[-1][0]}
    observed = {}

    def record(stage, branch):
        def hook(_module, _inputs, output):
            observed[stage, branch] = rms(output)
        return hook

    handles = [module.register_forward_hook(record(stage, branch))
               for stage, block in stages.items()
               for branch, module in (("skip", block.skip), ("residual", block.conv2))]
    rows = []
    try:
        for sigma in (.1, .5, 2.):
            model(clean + sigma * noise, clean.new_full((len(clean),), sigma))
            for stage, block in stages.items():
                skip, residual = (observed[stage, branch] for branch in ("skip", "residual"))
                rows.append({"step": step, "sigma": sigma, "stage": stage, "skip_rms": skip,
                             "residual_rms": residual, "residual_over_skip": residual / skip,
                             "residual_kernel_rms": rms(block.conv2.weight)})
    finally:
        for handle in handles:
            handle.remove()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--exclude-validation", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()

    torch.set_num_threads(2)
    exclusions = pd.read_csv(args.exclude_validation, usecols=["path"])["path"]
    root = Path(__file__).resolve().parents[1]
    validation, _, paths = load(root, splits=("val",), include_paths=True, exclude_paths=exclusions)["val"]
    indices = np.random.default_rng(args.seed).choice(len(validation), size=12, replace=False)
    clean = pixels(validation[indices], "cpu")
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(args.seed))
    rows = [row for checkpoint in args.checkpoints for row in measure(checkpoint, clean, noise)]
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"archive_path": paths[indices]}).to_csv(args.out / "validation-crops.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out / "branch-scales.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
