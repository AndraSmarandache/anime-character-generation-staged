"""Compare anime draws with and without the layout of a synthetic source portrait."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.portrait_grid import labelled_rows, to_uint8
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.stylegan import device_name


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path, help="NPZ file of native uint8 RGB portraits under 'images'")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=226702)
    parser.add_argument("--sigmas", type=float, nargs="+", default=(1.25, 2.5, 5.))
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument("--coarse-guide-size", type=int, choices=(4, 8, 16, 32),
                        help="add a blurred portrait start and a full-schedule unconditional control")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if args.steps < 2 or any(not np.isfinite(sigma) or sigma <= .002 for sigma in args.sigmas):
        parser.error("use at least two solver steps and finite starting noise levels above 0.002")
    with np.load(args.source, allow_pickle=False) as arrays:
        source = arrays["images"]
    if source.dtype != np.uint8 or source.ndim != 4 or source.shape[1:] != (64, 64, 3) or not len(source):
        parser.error("source images must be a nonempty N×64×64×3 array of uint8 pixels")

    torch.set_num_threads(3)
    device = device_name() if args.device == "auto" else args.device
    model, step, _ = load_ema(args.checkpoint, device)
    pixels = torch.from_numpy(source).permute(0, 3, 1, 2).to(device, torch.float32).div(127.5).sub(1)
    noise = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    coarse = ordinary = None
    if args.coarse_guide_size is not None:
        small = F.avg_pool2d(pixels, 64 // args.coarse_guide_size)
        coarse = F.interpolate(small, size=(64, 64), mode="bilinear", align_corners=False)
        ordinary = np.concatenate([to_uint8(sample(model, batch, steps=args.steps).cpu()) for batch in noise.split(8)])
    for sigma in args.sigmas:
        # the sampler multiplies its starting input by sigma before the first denoising call
        starts = {"Noise only": noise, "Portrait start": noise + pixels / sigma}
        if coarse is not None:
            starts["Coarse portrait start"] = noise + coarse / sigma
        results = {
            label: np.concatenate([
                to_uint8(sample(model, batch, steps=args.steps, sigma_max=sigma).cpu())
                for batch in start.split(8)
            ])
            for label, start in starts.items()
        }
        extras = {} if coarse is None else {"coarse": results["Coarse portrait start"], "ordinary": ordinary,
                                           "guide_size": args.coarse_guide_size}
        np.savez_compressed(args.out / f"sigma-{sigma:g}.npz", source=source,
                            control=results["Noise only"], guided=results["Portrait start"],
                            sigma=sigma, checkpoint_step=step, seed=args.seed, solver_steps=args.steps, **extras)
        groups = [("Synthetic source", source), *results.items()]
        if ordinary is not None:
            groups.insert(1, ("Ordinary EDM", ordinary))
        for offset in range(0, len(source), 8):
            labelled_rows([(label, values[offset:offset + 8]) for label, values in groups],
                          args.out / f"sigma-{sigma:g}-{offset:03d}.png")
        print(f"Compared {len(source)} matched starts at sigma={sigma:g}", flush=True)


if __name__ == "__main__":
    main()
