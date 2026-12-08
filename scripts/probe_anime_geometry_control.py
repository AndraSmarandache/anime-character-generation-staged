"""Test geometry control at fixed latents through latent steering or a trained condition."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.fit_anime_landmark_probe import load_aligned_splits
from src.landmarks import LandmarkProbe
from src.stylegan import Generator, normal, uint8_images


def select_targets(landmarks, keep):
    """Choose held-out shapes at three fixed horizontal eye-centre quantiles."""
    valid = np.flatnonzero(keep)
    eye_x = landmarks[valid, 11:23, 0].mean(axis=1)
    order = valid[np.argsort(eye_x, kind="stable")]
    return order[np.rint(np.array([.20, .50, .80]) * (len(order) - 1)).astype(int)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=60451)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("The number of optimisation steps must be nonnegative.")
    if args.tag and not args.tag.replace("-", "").isalnum():
        parser.error("Use letters, digits or hyphens in an output tag.")

    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    prepared = data / "prepared64"
    annotations = load_aligned_splits(
        data / "raw/anime-faces-v1.zip", prepared / "landmarks-source.npz", data / "prepared/manifest.csv",
    )
    val_landmarks, keep = annotations["val"]
    indexes = select_targets(val_landmarks, keep)
    expected = torch.from_numpy(val_landmarks[indexes])
    valid_images = np.load(prepared / "val.npy", mmap_mode="r")
    probe = LandmarkProbe().eval().requires_grad_(False)
    probe.load_state_dict(torch.load(args.probe, map_location="cpu", weights_only=True))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["resolution"] != 64:
        parser.error("Use a native 64 px generator checkpoint.")
    generator = Generator(resolution=64, kind=state["generator_kind"]).eval().requires_grad_(False)
    generator.load_state_dict(state["ema"])
    conditioned = generator.geometry_encoder is not None
    if conditioned != (args.steps == 0):
        parser.error("Use zero steps to test a trained condition and positive steps for latent steering.")
    n = 8
    with torch.no_grad():
        original = generator.mapping(normal((n, 64), args.seed, "cpu"))
        initial_shapes = state["geometry_samples"][:n] if conditioned else None
        base_images = generator.synthesize(original, geometry=initial_shapes)
        base_shapes = probe(base_images)
    original = original.repeat(len(indexes), 1)
    targets = expected.repeat_interleave(n, dim=0)
    rows = []
    if args.steps:
        with torch.no_grad():
            reference_styles = generator.mapping(normal((2048, 64), args.seed + 1, "cpu"))
            scale = reference_styles.std(dim=0).clamp_min(.01)
        delta = torch.zeros_like(original, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.04)
        for step in range(1, args.steps + 1):
            images = generator.synthesize(original + scale * delta, alternate=original, cutoff=6)
            shape_loss = F.mse_loss(probe(images), targets)
            movement_loss = .003 * delta.square().mean()
            optimizer.zero_grad()
            (shape_loss + movement_loss).backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-1.5, 1.5)
            if step == 1 or step % 20 == 0 or step == args.steps:
                stats = (step, float(shape_loss.detach()), float(movement_loss.detach()))
                print(*stats, flush=True)
                rows.append(stats)

    with torch.no_grad():
        if conditioned:
            steered = generator.synthesize(original, geometry=targets)
        else:
            steered = generator.synthesize(original + scale * delta, alternate=original, cutoff=6)
        steered_shapes = probe(steered)
        baseline = base_shapes.repeat(len(indexes), 1, 1)
        error = lambda a, b: (a - b).norm(dim=-1).mean(dim=-1) * 32
        shifted = expected.roll(1, dims=0).repeat_interleave(n, dim=0)
        scores = pd.DataFrame({
            "target_validation_index": np.repeat(indexes, n),
            "latent_index": np.tile(np.arange(n), len(indexes)),
            "baseline_error_px": error(baseline, targets),
            "steered_error_px": error(steered_shapes, targets),
            "swapped_target_error_px": error(steered_shapes, shifted),
        })

    folder = f"geometry-control-{args.checkpoint.stem}-seed{args.seed}-{args.steps}steps"
    if args.tag:
        folder += f"-{args.tag}"
    output = root / "outputs/resolution64/study" / folder
    output.mkdir(parents=True, exist_ok=False)
    scores.to_csv(output / "paired-errors.csv", index=False)
    baseline_rgb, steered_rgb = uint8_images(base_images), uint8_images(steered)
    np.savez_compressed(
        output / "portraits.npz", baseline=baseline_rgb, steered=steered_rgb,
        targets=val_landmarks[indexes], target_indices=indexes,
    )
    if rows:
        pd.DataFrame(rows, columns=("step", "shape_loss", "movement_loss")).to_csv(output / "optimisation.csv", index=False)
    print(scores.groupby("target_validation_index").mean(numeric_only=True).drop(columns="latent_index").to_string())

    fig = Figure(figsize=(12.5, 6.1), facecolor="white")
    axes = fig.subplots(1 + len(indexes), n + 1, squeeze=False)
    portraits = (baseline_rgb, *np.split(steered_rgb, len(indexes)))
    for row, images in enumerate(portraits):
        for col, image in enumerate(images, 1):
            axes[row, col].imshow(image, interpolation="nearest")
        if row:
            axes[row, 0].imshow(valid_images[indexes[row - 1]], interpolation="nearest")
            xy = (val_landmarks[indexes[row - 1]] + 1) * 32
            axes[row, 0].scatter(xy[:, 0], xy[:, 1], s=5, c="#50fcea", edgecolors="#192839", linewidth=.25)
            axes[row, 0].set(xlim=(-.5, 63.5), ylim=(63.5, -.5))
        for ax in axes[row]:
            ax.axis("off")
    axes[0, 0].text(.5, .46, "Held-out\nshape targets", ha="center", transform=axes[0, 0].transAxes)
    for index in range(n):
        axes[0, index + 1].set_title(f"Latent {index + 1}", fontsize=9)
    fig.suptitle("Fixed latents with three different early-style targets", y=.98, fontweight="bold", fontsize=16)
    detail = (
        "First row uses random training shapes. The lower rows directly change the supplied geometry."
        if conditioned else
        "First row shows the original outputs. Only early styles are optimised for the three lower rows."
    )
    fig.text(.5, .918, detail, ha="center", fontsize=9)
    fig.subplots_adjust(left=.02, right=.99, top=.88, bottom=.03, wspace=.08, hspace=.13)
    fig.savefig(output / "geometry-steering.png", dpi=145)


if __name__ == "__main__":
    main()
