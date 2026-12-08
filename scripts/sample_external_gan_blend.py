"""Draw from fractional updates to the pretrained native anime generator."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.sample_external_anime_stylegan import display_rgb, load_external_checkpoint
from scripts.train_external_anime_transfer import FINE_GENERATOR_PREFIXES, STYLEGAN2_SHA256, draw
from src.portrait_grid import labelled_rows


def draw_trial(model, source, adapted, gain, reset, latents, seed, batch):
    weights = {name: value if name.startswith(reset) else value.lerp(adapted[name], gain)
               for name, value in source.items()}
    model.load_state_dict(weights)
    return display_rgb(draw(model, latents, seed, batch)).clamp(0, 1).mul(255).byte().numpy()


def detail_strength(images):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    pooled = F.avg_pool2d(x, 2).repeat_interleave(2, -1).repeat_interleave(2, -2)
    return (x - pooled).abs().mean((1, 2, 3)).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.run / "adapted.pt", map_location="cpu", weights_only=True)
    settings = state["config"]
    module, architecture, published, digest = load_external_checkpoint("StyleGAN2", args.checkpoint, args.vendor)
    if digest != STYLEGAN2_SHA256 or settings["checkpoint_sha256"] != digest or settings.get("initialization") == "random":
        parser.error("use a fine-tune that started from the pinned published native generator")
    device = args.device or settings["device"]
    model = module.Generator(**architecture["Gen_config"]).eval().to(device)
    with np.load(args.run / "portraits.npz", allow_pickle=False) as run:
        latent_seed, noise_seed = int(run["seed"]), int(run["noise_seed"])
        count = len(run["adapted"])
        reference = {"Published": run["original"], "Full update": run["adapted"]}
    latents = torch.randn(count, architecture["z_dim"], generator=torch.Generator().manual_seed(latent_seed)).to(device)
    conditions = {"Published": (0., ()), "25% update": (.25, ()), "50% update": (.5, ()),
                  "Keep fine blocks": (1., FINE_GENERATOR_PREFIXES), "Full update": (1., ())}
    images = {label: draw_trial(model, published["G"], state["ema"], gain, reset,
                                latents, noise_seed, settings["batch"])
              for label, (gain, reset) in conditions.items()}
    replay = {label: float(np.abs(images[label].astype(float) - target).mean()) for label, target in reference.items()}
    scores = []
    for label, batch in images.items():
        error = np.abs(batch.astype(float) - images["Published"]).mean((1, 2, 3))
        scores.extend(zip([label] * count, range(count), error, detail_strength(batch), strict=True))
    measures = pd.DataFrame(scores, columns=["condition", "index", "rgb_mae_from_source", "fine_rgb_deviation"])
    summary = measures.groupby("condition", sort=False).median(numeric_only=True).drop(columns="index")

    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "replay.json").write_text(json.dumps({"device": device, "latent_seed": latent_seed,
                                                    "noise_seed": noise_seed, "endpoint_rgb_mae": replay}, indent=2) + "\n")
    for label, batch in images.items():
        slug = label.lower().replace("%", "").replace(" ", "-")
        np.savez_compressed(args.out / f"{slug}.npz", images=batch, seed=latent_seed)
    labelled_rows([(label, batch[:8]) for label, batch in images.items()], args.out / "comparison.png", scale=2)
    measures.to_csv(args.out / "per-portrait.csv", index=False)
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(3).to_string())
    print("Endpoint replay RGB change", replay)


if __name__ == "__main__":
    main()
