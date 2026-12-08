"""Count similar portraits within the same measured eye-line angle and eye-width ratio."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.face_data import difference_hash
from src.stylegan import Generator, device_name, normal, uint8_images
from src.stylegan_reference import reference_models


def draw_rates(table, path):
    groups = list(table.groupby("setting", sort=False))
    fig = Figure(figsize=(3.3 * len(groups) + 1.1, 3.6), layout="constrained", facecolor="white")
    axes = fig.subplots(1, len(groups), squeeze=False)[0]
    norm = Normalize(0., max(.1, 100 * table.close_rate.max()))
    for axis, (label, group) in zip(axes, groups):
        values = 100 * group.sort_values("pose_bin").close_rate.to_numpy().reshape(3, 3)
        grid = axis.imshow(values, cmap="Blues", norm=norm)
        for (y, x), value in np.ndenumerate(values):
            axis.text(x, y, f"{value:.2f}", ha="center", va="center",
                      color="white" if norm(value) > .57 else "black")
        axis.set_xticks(range(3), ["Low", "Mid", "High"])
        axis.set_yticks(range(3), ["Low", "Mid", "High"])
        axis.set(xlabel="Eye-width ratio", title=label.replace("layout-pretrained-", "Control ").replace("transport-", "Transport "))
    axes[0].set_ylabel("Eye-line tilt")
    fig.colorbar(grid, ax=axes, shrink=.78, label="Near-identical pairs (%)")
    fig.suptitle("How often do portraits in the same pose bin repeat?", fontsize=13)
    fig.savefig(path, dpi=160)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from anime_face_detector._landmark import load_landmark_model

    torch.set_num_threads(3)
    detector = load_landmark_model(args.weights)
    device = device_name()
    z = normal((512, 64), 1028, device)
    val = np.load("data/prepared64/val.npy", mmap_mode="r")
    groups = {"real-validation": val[np.random.default_rng(173).choice(len(val), len(z), replace=False)]}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        kind = state["generator_kind"]
        if kind == "nvidia-stylegan2":
            g, _ = reference_models(device)
        else:
            g = Generator(resolution=64, kind=kind).to(device)
        g.eval().load_state_dict(state["ema"])
        if kind == "nvidia-stylegan2":
            batches = [g(b, None, noise_mode="const", fused_modconv=False) for b in z.split(16)]
        else:
            batches = [g(b) for b in z.split(16)]
        groups[path.stem] = np.concatenate([uint8_images(b) for b in batches])
    args.out.mkdir(parents=True, exist_ok=True)
    measurements, rows = [], []
    limits = None
    box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)
    for label, images in groups.items():
        coordinates = np.stack([detector.detect(im[:, :, ::-1].copy(), box, flip_test=False)[0] for im in images])
        left, right = coordinates[:, 11:17, :2], coordinates[:, 17:23, :2]
        eye_line = right.mean(1) - left.mean(1)
        tilt = (np.degrees(np.arctan2(eye_line[:, 1], eye_line[:, 0])) + 90) % 180 - 90
        widths = [np.maximum(np.ptp(eye[:, :, 0], axis=1), 1.) for eye in (left, right)]
        ratio = np.log(widths[0] / widths[1])
        if limits is None:
            limits = np.quantile(np.stack((tilt, ratio)), [1/3, 2/3], axis=1).T
            pd.DataFrame(limits, index=["tilt_degrees", "log_width_ratio"], columns=["lower", "upper"]).to_csv(args.out / "boundaries.csv")
        bins = np.digitize(tilt, limits[0]) * 3 + np.digitize(ratio, limits[1])
        confidence = coordinates[:, :, 2].mean(axis=1)
        measurements.append(pd.DataFrame(dict(setting=label, sample_index=np.arange(len(images)), tilt=tilt,
                                               log_width_ratio=ratio, pose_bin=bins, mean_confidence=confidence)))
        hashes = np.array([difference_hash(Image.fromarray(image)) for image in images], dtype=np.uint64)
        for group in range(9):
            indices = np.flatnonzero(bins == group)
            a, b = np.triu_indices(len(indices), 1)
            close = np.bitwise_count(hashes[indices[a]] ^ hashes[indices[b]]) <= 3
            rows.append(dict(setting=label, pose_bin=group, portraits=len(indices), pairs=len(a),
                             close=int(close.sum()), close_rate=close.mean() if len(a) else np.nan))
        print(f"Measured {label} on {len(images)} portraits", flush=True)
    pd.concat(measurements).to_csv(args.out / "measurements.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "rates.csv", index=False)
    draw_rates(table, args.out / "pose-repetition.png")
    real = table[table.setting == "real-validation"].set_index("pose_bin")
    weights = real.pairs / real.pairs.sum()
    for label, group in table.groupby("setting", sort=False):
        rates = group.set_index("pose_bin").close_rate
        rate = (rates * weights).sum(skipna=False)
        print(f"{label}: {rate:.6%} after standardising to validation pair counts", flush=True)


if __name__ == "__main__":
    main()
