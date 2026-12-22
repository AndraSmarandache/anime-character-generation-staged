"""Train the course GAN and its matched perceptual-loss branch at 32 × 32."""

import argparse
from pathlib import Path

from anime_faces.paths import ARTIFACT_ROOT
from anime_faces.training.style_experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ARTIFACT_ROOT / "data/prepared/train.npy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=28)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory for this matched course run.")
    run_experiment(args.train, args.out, batch=args.batch, seed=args.seed)
