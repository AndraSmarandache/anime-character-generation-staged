"""Matched-sample evaluation with a frozen ImageNet encoder."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import laplace
from torch import nn
from torch.nn import functional as F
from torchvision.models import inception_v3, Inception_V3_Weights
from anime_faces.models.stylegan import Generator, device_name, generate, normal, uint8_images


def polynomial_mmd(x, y):
    """Unbiased squared MMD with (x dot y / feature dimension + 1)^3."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    def kernel(a, b):
        dots = np.einsum("ik,jk->ij", a, b, optimize=False)
        return (dots / a.shape[1] + 1.) ** 3
    xx, yy = kernel(x, x), kernel(y, y)
    # Omit self-pairs within each set for the unbiased estimate.
    off_x = (xx.sum() - xx.trace()) / (len(x) * (len(x) - 1))
    off_y = (yy.sum() - yy.trace()) / (len(y) * (len(y) - 1))
    return off_x + off_y - 2 * kernel(x, y).mean()


@torch.inference_mode()
def embed(net, images, device, *, size=299):
    chunks = []
    for batch in np.array_split(images, (len(images) + 15) // 16):
        x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        chunks.append(net((x - mean) / std).cpu().numpy())
    values = np.concatenate(chunks)
    if not np.isfinite(values).all():
        raise ArithmeticError("The image encoder produced non-finite features.")
    return values


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def inception_encoder(device):
    net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, progress=False)
    net.fc = nn.Identity()
    return net.to(device).eval()


def score_embeddings(embeds):
    test_features = embeds["test"]
    n = len(test_features)
    rows, blocks = [], []
    for key, feats in embeds.items():
        if key == "test":
            continue
        normalized = unit(feats)
        distances = 1 - np.sum(normalized[::2] * normalized[1::2], axis=1)
        scores = []
        for start in range(0, n, 64):
            block = slice(start, start + 64)
            score = polynomial_mmd(test_features[block], feats[block])
            scores.append(score)
            blocks.append((key, start // 64, score))
        rows.append((key, n, np.mean(scores), np.std(scores, ddof=1), distances.mean()))
    metrics = pd.DataFrame(rows, columns=["setting", "N", "MMD2", "block_sd", "pair_cosine_distance"])
    return metrics, pd.DataFrame(blocks, columns=["setting", "block", "MMD2"])


def evaluate(prepared, checkpoints, out, n=512):
    """Use disjoint 64-image blocks for sampling variation and paired settings."""
    if n < 128 or n % 64:
        raise ValueError("Use a multiple of 64 with at least two blocks.")
    device = device_name()
    net = inception_encoder(device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    samples, embeds = {}, {}
    rng = np.random.default_rng(328)
    for label in ("test", "val"):
        data = np.load(Path(prepared) / f"{label}.npy", mmap_mode="r")
        samples[label] = data[rng.choice(len(data), n, replace=False)]
        embeds[label] = embed(net, samples[label], device)
    z = normal((n, 64), 1028, device)
    for branch in ("baseline", "perceptual"):
        g = Generator().to(device).eval()
        g.load_state_dict(torch.load(Path(checkpoints) / f"{branch}.pt", map_location=device, weights_only=True))
        with torch.inference_mode():
            centre = g.mapping(normal((2048, 64), 828, device)).mean(0, keepdim=True)
            for psi in (.5, .75, 1.):
                key = f"{branch} {psi:.2f}"
                samples[key] = np.concatenate([uint8_images(generate(g, zz, psi, centre)) for zz in z.split(32)])
                embeds[key] = embed(net, samples[key], device)
    metrics, blocks = score_embeddings(embeds)
    metrics.to_csv(out / "metrics.csv", index=False)
    blocks.to_csv(out / "blocks.csv", index=False)
    return metrics, samples, embeds


def compare_resolutions(prepared, checkpoints, out):
    """Compare paired 32 and 64 px baselines and the earlier 32 px extension."""
    import matplotlib.pyplot as plt

    n = 512
    rng = np.random.default_rng(328)
    samples = {}
    for label in ("test", "val"):
        data = np.load(Path(prepared) / f"{label}.npy", mmap_mode="r")
        if data.shape[1:] != (64, 64, 3):
            raise ValueError(f"Expected a native 64 px {label} split.")
        samples[label] = data[rng.choice(len(data), n, replace=False)]

    device = device_name()
    z = normal((n, 64), 1028, device)
    for label, (resolution, checkpoint) in checkpoints.items():
        model = Generator(resolution=resolution).to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        images = np.concatenate([uint8_images(generate(model, batch)) for batch in z.split(32)])
        if resolution == 32:
            images = np.stack([
                np.asarray(Image.fromarray(image).resize((64, 64), Image.Resampling.BICUBIC))
                for image in images
            ])
        samples[label] = images
        print(f"Generated {n} samples for {label}", flush=True)

    encoder = inception_encoder(device)
    embeddings = {}
    for label, images in samples.items():
        embeddings[label] = embed(encoder, images, device)
        print(f"Measured {label}", flush=True)
    metrics, blocks = score_embeddings(embeddings)
    edge_strengths = {}
    for label, images in samples.items():
        gray = [np.asarray(Image.fromarray(image).convert("L"), dtype=np.float32) for image in images]
        edge_strengths[label] = np.median([laplace(image, mode="reflect").var() for image in gray])
    metrics["median_edge_variance"] = metrics.setting.map(edge_strengths)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    blocks.to_csv(out / "blocks.csv", index=False)
    pd.Series(edge_strengths, name="median_edge_variance").rename_axis("setting").to_csv(
        out / "edge_strength.csv"
    )

    columns = 8
    fig, axes = plt.subplots(len(checkpoints), columns, figsize=(12, 5.7), squeeze=False)
    fig.suptitle("Anime faces at 32 and 64 pixels", x=.5, y=.97, fontsize=20, fontweight="bold")
    fig.text(.5, .907, "Same eight random inputs in every row · ψ = 1", ha="center", fontsize=11)
    for row, label in zip(axes, checkpoints):
        for axis, image in zip(row, samples[label][:columns]):
            axis.imshow(image, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
        row[0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=10, fontsize=10)
    fig.subplots_adjust(left=.16, right=.98, bottom=.12, top=.86, wspace=.07, hspace=.14)
    fig.text(.5, .05, "32 px outputs resized to 64 px with bicubic interpolation.", ha="center", fontsize=10)
    fig.savefig(out / "comparison.png", dpi=160, facecolor="white")
    plt.close(fig)
    return metrics
