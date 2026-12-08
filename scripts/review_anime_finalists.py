"""Create the fixed native 64 px finalist panel and its blind review key."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_anime_research import draw_grids
from src.portrait_review import draw_blind_grid
from src.stylegan import Generator, normal, uint8_images


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    latent = normal((128, 64), 88311, "cpu")
    validation = np.load(root / "data/prepared64/val.npy", mmap_mode="r")
    reference = validation[np.random.default_rng(88312).choice(len(validation), len(latent), replace=False)]
    candidates = {"Selected 36k": "selected", "Control 40k": "control", "Reconstruction 40k": "reconstruction"}
    images = {}
    for label, name in candidates.items():
        state = torch.load(root / "models" / f"native64_{name}.pt", map_location="cpu", weights_only=True)
        model = Generator(resolution=64, kind=state["generator_kind"]).eval()
        model.load_state_dict(state["ema"])
        images[label] = np.concatenate([uint8_images(model(batch)) for batch in latent.split(16)])
    args.out.mkdir(parents=True, exist_ok=True)
    draw_blind_grid(args.out, reference, images, count=24, seed=88313, distinct=True)
    draw_grids(args.out / "finalist-samples.png", images, {},
               title="Native 64 px finalists", detail="First eight shared random inputs with ψ = 1 · seed 29")


if __name__ == "__main__":
    main()
