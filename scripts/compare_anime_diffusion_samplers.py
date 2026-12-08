"""Change the Heun step count at fixed diffusion weights and starting noise."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import laplace

from src.portrait_grid import labelled_rows
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.stylegan import device_name


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=93830)
    parser.add_argument("--steps", type=int, nargs=2, default=(18, 40))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.count < 8 or min(args.steps) < 2 or args.steps[0] == args.steps[1]:
        parser.error("use at least eight portraits and two distinct step counts of at least two")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    device = device_name() if args.device == "auto" else args.device
    model, _, _ = load_ema(args.checkpoint, device)
    noise = torch.randn(args.count, 3, 64, 64, generator=torch.Generator().manual_seed(args.seed))

    groups = {}
    for steps in args.steps:
        result = torch.cat([sample(model, batch.to(device), steps=steps).cpu() for batch in noise.split(16)])
        groups[steps] = result.add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).numpy()
        print(f"Sampled {args.count} portraits with {steps} solver steps", flush=True)
    for steps, portraits in groups.items():
        np.savez_compressed(args.out / f"heun-{steps}.npz", images=portraits)
    first, second = (images.astype(np.float32) for images in groups.values())
    changes = np.abs(first - second).mean((1, 2, 3))
    audit = {"sample_index": np.arange(args.count), "paired_rgb_mae": changes}
    for steps, images in groups.items():
        gray = images.astype(np.float32) @ np.array([.299, .587, .114], dtype=np.float32)
        audit[f"laplace_variance_{steps}"] = [laplace(portrait).var() for portrait in gray]
    pd.DataFrame(audit).to_csv(args.out / "paired-sampler-readings.csv", index=False)
    for start in range(0, args.count, 8):
        labelled_rows([(f"{steps} Heun steps", images[start:start + 8]) for steps, images in groups.items()],
                      args.out / f"comparison-{start:03d}.png")


if __name__ == "__main__":
    main()
