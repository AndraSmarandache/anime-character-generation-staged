"""Replay the compact trainer's noise draws and audit the synthetic slot's noise level."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from src.diffusion import edm_noise_levels

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="trusted local full checkpoint from the real-data control")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    batch = config["batch"]
    rng = torch.Generator().manual_seed(config["seed"])
    rows = []
    for step in range(1, state["step"] + 1):
        torch.randint(config["train_images"], (batch,), generator=rng)  # draw the real batch indices
        torch.rand(batch, generator=rng)  # draw the horizontal flip flags
        sigma = edm_noise_levels(batch, rng)
        torch.randn((batch, 3, 64, 64), generator=rng)  # draw the additive image noise
        rows.append((step, float(sigma[-1]), float(sigma.max())))
    if not torch.equal(rng.get_state(), state["rng"]):
        raise ValueError("the replay did not reach the checkpoint's saved training RNG state")

    args.out.mkdir(parents=True, exist_ok=False)
    draws = pd.DataFrame(rows, columns=("step", "fixed_slot_sigma", "noisiest_slot_sigma"))
    draws.to_csv(args.out / "training-noise.csv", index=False)
    figure, axis = plt.subplots(figsize=(7, 3.75), layout="constrained")
    for name, column, colour in (("Fixed slot", "fixed_slot_sigma", "#146e9e"),
                                 ("Noisiest slot", "noisiest_slot_sigma", "#ab5126")):
        values = np.sort(draws[column].to_numpy())
        rank = np.arange(1, len(values) + 1) / len(values)
        axis.step(values, rank, where="post", label=f"{name}, median {np.median(values):.2f}", color=colour)
    axis.axvline(1, color="#676767", linestyle=":", linewidth=1)
    axis.set(xscale="log", xlabel="Training noise level σ (log scale)", ylabel="Share of updates at or below σ",
             title="Noise applied to the synthetic portrait")
    axis.legend(loc="lower right", frameon=False)
    axis.grid(axis="y", color="#e0e0e0", linewidth=.6)
    figure.savefig(args.out / "training-noise.png", dpi=170, facecolor="white")
    print(draws.iloc[:, 1:].quantile([0., .1, .5, .9, 1.]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
