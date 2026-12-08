"""Compare equal-energy artificial line marks at two locations in held-out portraits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from scripts.study_anime_line_repair import bridge_masks, eligible
from src.diffusion import trajectory_feature_error
from src.diffusion_checkpoints import load_ema
from src.portrait_grid import labelled_rows, to_uint8


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    teacher, step, _ = load_ema(args.teacher)
    images, points, paths = load(Path(__file__).resolve().parents[1], include_paths=True,
                                exclude_paths=reviewed_exclusions(args.reviewed_exclusions))["val"]
    rng = torch.Generator().manual_seed(args.seed)
    ids = eligible(points)
    ids = ids[torch.randperm(len(ids), generator=rng)]
    mask = bridge_masks(points[ids], rng)
    shift = 8
    valid = (~mask[:, :, -shift:].any((1, 2, 3))).nonzero().flatten()[:96]
    ids, mask = ids[valid], mask[valid]
    clean = pixels(images[ids], "cpu")

    # keep both marks in gamut, then translate exactly the same perturbation
    headroom = torch.minimum(clean + 1, clean.roll(-shift, dims=-2) + 1)
    delta = -.8 * headroom * mask
    bridge = clean + delta
    lower = clean + delta.roll(shift, dims=-2)
    rms = (bridge - clean).square().mean((1, 2, 3)).sqrt() * 127.5
    torch.testing.assert_close(rms, (lower - clean).square().mean((1, 2, 3)).sqrt() * 127.5)

    sigma = torch.full((len(ids),), .5)
    noisy = clean + .5 * torch.randn(clean.shape, generator=rng)
    scores = {}
    for name, choice in (("between_eyes", bridge), ("eight_pixels_lower", lower)):
        scores[name] = torch.cat([
            trajectory_feature_error(teacher, u, x, y, s)
            for u, x, y, s in zip(noisy.split(8), clean.split(8), choice.split(8), sigma.split(8), strict=True)
        ]).numpy()

    args.out.mkdir(parents=True, exist_ok=False)
    results = pd.DataFrame({"archive_path": paths[ids.numpy()], "teacher_step": step, "sigma": .5,
                            "rgb_rms": rms.numpy(), **scores})
    results.to_csv(args.out / "paired-scores.csv", index=False)
    difference = results.between_eyes - results.eight_pixels_lower
    sample = np.random.default_rng(args.seed + 1).choice(difference.to_numpy(), (10_000, len(difference)))
    low, high = np.quantile(sample.mean(1), (.025, .975))
    summary = pd.DataFrame([{"n": len(ids), "mean_rgb_rms": rms.mean().item(),
                            **{name: values.mean() for name, values in scores.items()},
                            "mean_paired_difference": difference.mean(), "ci_low": low, "ci_high": high}])
    summary.to_csv(args.out / "summary.csv", index=False)
    labelled_rows([(label, to_uint8(batch[:8])) for label, batch in
                   (("Original portrait", clean), ("Line between eyes", bridge), ("Line 8 px lower", lower))],
                  args.out / "same-rms.png")
    print(summary.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
