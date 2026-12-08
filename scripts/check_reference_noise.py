"""Hold the styles fixed and change only the StyleGAN2 synthesis noise at inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anime_research import draw_grids, power_fractions
from src.stylegan import uint8_images
from src.stylegan_reference import reference_latents, reference_models


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("generator_kind") != "nvidia-stylegan2":
        parser.error("Choose a StyleGAN2 reference checkpoint.")
    g, _ = reference_models("cpu", ffhq_prefix=bool(state["options"].get("ffhq_source_sha256")))
    g.eval().load_state_dict(state["ema"])
    z = reference_latents(64, g.z_dim, 1028, "cpu")
    images = {}
    for mode in ("const", "none", "random"):
        torch.manual_seed(76302)
        images[mode] = np.concatenate([uint8_images(g(b, None, noise_mode=mode, fused_modconv=False))
                                       for b in z.split(8)])
    rows = []
    const = images["const"].astype(np.float32)
    for name, group in images.items():
        diff = np.abs(const - group)
        high = power_fractions(group)[:, 23:].sum(1)
        rows.append(dict(noise=name, native_images=len(group), mean_absolute_change=diff.mean(),
                         power_at_24_to_32_over_64=high.mean(), mean_across_z_pixel_sd=group.std(axis=0).mean()))
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "noise.csv", index=False)
    draw_grids(args.out / "noise.png", images, {}, title="Where does the grain come from?",
               detail="Same styles in each column · only synthesis noise changes")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
