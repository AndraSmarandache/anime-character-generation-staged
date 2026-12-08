"""Compare native contours and flip consistency on paired, unconditional 64 px draws."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

from src.stylegan import Generator, device_name, normal, uint8_images


def edges(images):
    luminance = images.astype(np.float32) @ np.array([.299, .587, .114], dtype=np.float32)
    dx = gaussian_filter(luminance, .8, order=(0, 1), axes=(1, 2))
    dy = gaussian_filter(luminance, .8, order=(1, 0), axes=(1, 2))
    return np.hypot(dx, dy)


def draw_pairs(groups, level, out, seed, count=32):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(next(iter(groups.values()))), count, replace=False)
    labels = list(groups)
    colour = level is None
    prefix = "colour" if colour else "lines"
    key = []
    for start in range(0, count, 8):
        fig = Figure(figsize=(8.2, 7.3), facecolor="white", layout="constrained")
        axes = fig.subplots(4, 4)
        for j, index in enumerate(indices[start:start + 8]):
            order = rng.permutation(labels)
            key.append((start + j + 1, index, *order))
            for side, label in enumerate(order):
                ax = axes[j // 2, 2 * (j % 2) + side]
                if colour:
                    ax.imshow(groups[label][index], interpolation="nearest")
                else:
                    ax.imshow(groups[label][index], cmap="Greys", vmin=0, vmax=level, interpolation="nearest")
                ax.set_title(f"{start + j + 1:02d} {'AB'[side]}", fontsize=10)
                ax.axis("off")
        title = "Which portrait has more coherent facial features?" if colour else "Which outline reads as a coherent face?"
        fig.suptitle(title, fontsize=15)
        fig.savefig(out / f"blind-{prefix}-{start // 8 + 1}.png", dpi=125)
    key_name = "colour-key.csv" if colour else "line-key.csv"
    pd.DataFrame(key, columns=["pair", "latent_index", "A", "B"]).to_csv(out / key_name, index=False)


def flip_consistency(model, images):
    from anime_face_detector._landmark import FLIP_PAIRS

    order = np.arange(28)
    for left, right in FLIP_PAIRS:
        order[left], order[right] = right, left
    box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)
    mirror_box = box.copy()
    mirror_box[[0, 2]] = 63 - box[[2, 0]]
    rows = []
    for index, rgb in enumerate(images):
        bgr = rgb[:, :, ::-1].copy()
        original = model.detect(bgr, box, flip_test=False)[0]
        mirrored = model.detect(bgr[:, ::-1].copy(), mirror_box, flip_test=False)[0][order]
        mirrored[:, 0] = 63 - mirrored[:, 0]
        error = np.linalg.norm(original[:, :2] - mirrored[:, :2], axis=1)
        rows.append((index, error.mean(), np.median(error), original[:, 2].mean(), mirrored[:, 2].mean()))
    return pd.DataFrame(rows, columns=["index", "mean_error_px", "median_error_px", "confidence", "flip_confidence"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-seed", type=int, default=73145)
    parser.add_argument("--hrnet-weights", type=Path)
    parser.add_argument("--colour", action="store_true", help="also save colour pairs with the same randomisation")
    args = parser.parse_args()
    if args.checkpoints[0].stem == args.checkpoints[1].stem:
        parser.error("Use distinct checkpoint names.")
    prepared = Path(__file__).resolve().parents[1] / "data/prepared64"
    device = device_name()
    z = normal((512, 64), 1028, device)
    samples = {}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = Generator(resolution=state["resolution"], kind=state["generator_kind"]).to(device).eval()
        if model.geometry_encoder is not None or state["resolution"] != 64:
            parser.error("This comparison uses unconditional 64 px generators.")
        model.load_state_dict(state["ema"])
        samples[path.stem] = np.concatenate([uint8_images(model(batch)) for batch in z.split(32)])
    args.out.mkdir(parents=True, exist_ok=False)
    train = np.load(prepared / "train.npy", mmap_mode="r")
    calibration = train[np.random.default_rng(73144).choice(len(train), len(z), replace=False)]
    level = float(np.quantile(edges(calibration), .985))
    draw_pairs({name: edges(images) for name, images in samples.items()}, level, args.out, args.review_seed)
    if args.colour:
        draw_pairs(samples, None, args.out, args.review_seed)
    print(f"Common contour display saturation at gradient magnitude {level:.4f}", flush=True)
    if args.hrnet_weights is not None:
        from anime_face_detector._landmark import load_landmark_model

        torch.set_num_threads(3)
        detector = load_landmark_model(args.hrnet_weights)
        val = np.load(prepared / "val.npy", mmap_mode="r")
        groups = {"real-validation": val[np.random.default_rng(173).choice(len(val), len(z), replace=False)], **samples}
        results = []
        for name, images in groups.items():
            frame = flip_consistency(detector, images)
            frame.insert(0, "source", name)
            results.append(frame)
            print(name, frame.mean_error_px.mean(), flush=True)
        pd.concat(results, ignore_index=True).to_csv(args.out / "flip-consistency.csv", index=False)


if __name__ == "__main__":
    main()
