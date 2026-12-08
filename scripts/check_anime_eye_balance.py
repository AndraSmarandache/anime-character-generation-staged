"""Measure discriminator responses to controlled edits of one or both visible eyes."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
import torch

from src.stylegan import Discriminator
from src.gan_features import feature_net, features, layout_projection, projected_classifier


def validation_eyes(root):
    prepared = root / "data/prepared64"
    manifest = pd.read_csv(root / "data/prepared/manifest.csv")
    with ZipFile(root / "data/raw/anime-faces-v1.zip") as archive:
        paths = sorted(name for name in archive.namelist() if name.count("/") == 1 and name.endswith(".png"))
    source = np.load(prepared / "landmarks-source.npz")
    ids = pd.Index(paths).get_indexer(manifest.loc[manifest.split == "val", "path"])
    if (ids < 0).any() or len(paths) != len(source["landmarks"]):
        raise ValueError("The landmarks do not align with the original archive.")
    eyes = 32 * (1 + source["landmarks"][ids, 11:23].reshape(-1, 2, 6, 2))
    widths, heights = np.ptp(eyes, axis=2).transpose(2, 0, 1)
    dx, dy = np.diff(eyes.mean(axis=2), axis=1)[:, 0].T
    ratio = widths[:, 0] / widths[:, 1].clip(1)
    valid = source["keep"][ids] & (abs(dy) <= .18 * abs(dx)) & (abs(dx) >= 13)
    valid &= (ratio >= .8) & (ratio <= 1.25) & (widths.min(axis=1) >= 6)
    valid &= (heights / widths.clip(1)).min(axis=1) >= .22
    return eyes, np.flatnonzero(valid)


def edit_eye(image, eye, operation):
    yy, xx = np.mgrid[:64, :64]
    cx, cy = eye.mean(0)
    width, height = np.ptp(eye, axis=0)
    radius = np.hypot((xx - cx) / (.78 * width), (yy - cy) / (.91 * height))
    blend = np.clip((1 - radius) / .36, 0, 1)
    if operation == "widen":
        coordinates = [yy, cx + (xx - cx) / 1.45]
        edit = np.stack([map_coordinates(channel, coordinates, order=1) for channel in image.transpose(2, 0, 1)], axis=2)
    else:
        iris = np.hypot((xx - cx) / (.32 * width), (yy - cy) / (.65 * height))
        blend = np.clip((1 - iris) / .42, 0, 1)
        value = image.mean(axis=2, keepdims=True)
        colour = (image - value)[:, :, [2, 0, 1]]
        edit = value + colour
    return image * (1 - blend[:, :, None]) + edit * blend[:, :, None]


def conditions(images, points, sides):
    variants = {"Unedited": images}
    for label in ("widen", "colour"):
        one = np.stack([edit_eye(pic, pair[side], label) for pic, pair, side in zip(images, points, sides)])
        both = np.stack([edit_eye(pic, pair[1-side], label) for pic, pair, side in zip(one, points, sides)])
        variants[f"One eye {label}"] = one
        variants[f"Both eyes {label}"] = both
    return variants


def plot_examples(path, variants):
    figure = Figure(figsize=(10, 7.6), facecolor="white")
    axes = figure.subplots(len(variants), 6)
    for row, (label, group) in zip(axes, variants.items()):
        for i, axis in enumerate(row):
            axis.imshow(group[i].clip(0, 255).astype(np.uint8), interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            if i == 0:
                axis.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10)
            for spine in axis.spines.values():
                spine.set_visible(False)
    figure.suptitle("One edited eye, two edited eyes, and the same original face", fontsize=16, fontweight="bold")
    figure.subplots_adjust(left=.19, right=.985, top=.91, bottom=.02, wspace=.12, hspace=.15)
    figure.savefig(path, dpi=140)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    eye_points, candidates = validation_eyes(root)
    rng = np.random.default_rng(88420)
    ids = rng.choice(candidates, min(192, len(candidates)), replace=False)
    if not len(ids):
        raise ValueError("No validation crops meet the landmark filters.")
    val = np.load(root / "data/prepared64/val.npy", mmap_mode="r")
    variants = conditions(val[ids].astype(np.float32), eye_points[ids], rng.integers(2, size=len(ids)))
    args.out.mkdir(parents=True, exist_ok=True)
    plot_examples(args.out / "eye-edits.png", variants)
    tensors = {label: torch.from_numpy(data).permute(0, 3, 1, 2).float().div(127.5).sub(1)
               for label, data in variants.items()}
    encoder = feature_net("cpu")
    maps = {key: torch.cat([features(encoder, x) for x in batch.split(32)]) for key, batch in tensors.items()}
    rows = []
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu", weights_only=True)
        d = Discriminator(resolution=64).eval()
        d.load_state_dict(state["discriminator"])
        # hold the minibatch statistic constant so only the portrait changes
        d.fixed_spread = d.batch_spread(d.features(tensors["Unedited"][:32])).item()
        outputs = {"Whole image": {name: torch.cat([d(x) for x in batch.split(32)]).numpy()
                                   for name, batch in tensors.items()}}
        for key in ("patch", "layout"):
            if f"{key}_discriminator" not in state:
                continue
            head = projected_classifier("cpu", spatial=key == "patch", channels=128 if key == "patch" else 256).eval()
            head.load_state_dict(state[f"{key}_discriminator"])
            transform = torch.nn.Identity() if key == "patch" else layout_projection("cpu", state["layout_head"], state["seed"])
            outputs[key] = {name: torch.cat([head(transform(x)).flatten(1).mean(1) for x in batch.split(32)]).numpy()
                            for name, batch in maps.items()}
        for head, values in outputs.items():
            original = values["Unedited"]
            for label, scores in values.items():
                delta = scores - original
                rows.append((path.stem, head, label, len(delta), np.median(delta), (delta < -1e-6).mean(),
                             (scores > 0).mean(), np.abs(variants[label] - variants["Unedited"]).mean()))
    result = pd.DataFrame(rows, columns=["checkpoint", "judge", "condition", "n", "median_logit_delta",
                                         "fraction_decreased", "positive_fraction", "mean_rgb_change"])
    result.to_csv(args.out / "eye-critic.csv", index=False)
    print(f"{len(ids)} crops sampled from {len(candidates)} approximate eye pairs")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
