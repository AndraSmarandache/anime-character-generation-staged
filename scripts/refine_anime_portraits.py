"""Test partial-noise EDM refinement around already repaired face regions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt

from scripts.run_anime_unet_heatmaps import pixels
from src.portrait_grid import labelled_rows, to_uint8
from src.portrait_review import blind_pairs
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.unet_heatmaps import REGIONS, box_mask


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("portraits", type=Path, help="portraits.npz from the repair experiment")
    parser.add_argument("--previous-key", type=Path, help="exclude repaired indices seen in a previous source panel")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--sigma", type=float, default=.25)
    args = parser.parse_args()
    if args.count < 8 or args.count % 4 or not .002 < args.sigma <= 1:
        parser.error("use a count of eight or more divisible by four and a sigma in (0.002, 1]")
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    with np.load(args.portraits, allow_pickle=False) as archive:
        images, landmarks = archive["repaired"], archive["target"]
    pool = np.arange(len(images))
    if args.previous_key:
        key = pd.read_csv(args.previous_key)
        pool = np.setdiff1d(pool, key.loc[key.group == "repaired", "sample_index"])
    if len(pool) < args.count:
        parser.error("fewer unseen portraits are available than requested")
    selected = rng.choice(pool, args.count, replace=False)
    before = images[selected]
    landmarks = torch.from_numpy(landmarks[selected])
    core = torch.stack([box_mask(landmarks[:, REGIONS[name]], 3) for name in ("left_eye", "right_eye", "mouth")])
    core = core.bool().any(dim=0)
    feather = np.stack([np.clip(1 - distance_transform_edt(~mask[0]) / 4, 0, 1) for mask in core.numpy()])
    keep = torch.from_numpy(feather[:, None]).float()

    model, _, config = load_ema(args.checkpoint)
    if config.get("layout_channels", 0):
        parser.error("use an unconditional EMA checkpoint")
    clean = pixels(torch.from_numpy(before), "cpu")
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(args.seed))
    latent = clean / args.sigma + noise  # the solver scales this to clean + sigma times noise
    refined = torch.cat([sample(model, batch, steps=18, sigma_max=args.sigma) for batch in latent.split(8)])
    protected = to_uint8(clean * keep + refined * (1 - keep))
    free = to_uint8(refined)
    difference = np.abs(protected.astype(np.float32) - before)
    if difference[core[:, 0].numpy()].any():
        raise RuntimeError("face regions changed despite the protection mask")

    args.out.mkdir(parents=True, exist_ok=False)
    blind_pairs(before, protected, rng, args.out)
    labelled_rows([("Original repair", before[:8]), ("Unrestricted pass", free[:8]),
                   ("Face regions kept", protected[:8])], args.out / "comparison.png")
    pd.DataFrame({"pair": np.arange(1, len(before) + 1), "source_index": selected,
                  "protected_fraction": core.float().mean((1, 2, 3)).numpy(),
                  "paired_rgb_mae": difference.mean((1, 2, 3))}).to_csv(args.out / "measurements.csv", index=False)
    np.savez_compressed(args.out / "samples.npz", original=before, refined=free, protected=protected)
    print(f"Refined {len(before)} portraits, median RGB MAE {np.median(difference.mean((1, 2, 3))):.2f}", flush=True)


if __name__ == "__main__":
    main()
