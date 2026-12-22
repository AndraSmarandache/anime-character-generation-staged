"""Sample the EMA generator in a complete native GAN checkpoint."""

import argparse
from pathlib import Path

from anime_faces.inference.gan_checkpoints import checkpoint_model
from anime_faces.models.native_gan import DISPLAY_SEEDS, draw, seed_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DISPLAY_SEEDS)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    generator, state = checkpoint_model(args.checkpoint, args.device)
    samples = draw(generator, args.seeds, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seed_grid(samples, args.seeds, f"{state['run']['arm'].capitalize()} · {state['step']:,} updates").save(args.out)
