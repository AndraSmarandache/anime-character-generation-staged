"""Train and test landmark-guided restoration outside the annotated face."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.portrait_review import blind_pairs
from scripts.run_anime_unet_heatmaps import load, masked_l1, pixels
from src.portrait_grid import labelled_rows, to_uint8
from src.unet_heatmaps import box_mask, heatmaps, load_unet


def support(points):
    exterior = 1 - box_mask(points, 3)
    blend = F.avg_pool2d(exterior, 7, stride=1, padding=3, count_include_pad=False)
    return exterior * blend


def corrupt(images, exterior, rng):
    n, _, height, width = images.shape
    probabilities = exterior[:, 0].flatten(1)
    probabilities = probabilities + (probabilities.sum(1, keepdim=True) == 0)  # full-face crops stay unchanged
    ids = torch.multinomial(probabilities, 2, replacement=True, generator=rng)
    centre = torch.stack((ids % width, ids // width), dim=-1).float() + .5
    dx, dy = torch.meshgrid(torch.arange(width) + .5, torch.arange(height) + .5, indexing="xy")
    coords = torch.stack((dx, dy), dim=-1)
    variance = 2 * (5 + 6 * torch.rand(n, 2, 1, 1, generator=rng)).square()
    distance = (coords - centre[:, :, None, None]).square().sum(-1)
    strength = (-distance / variance).exp()
    shifts = (2 * torch.rand(n, 2, 1, 1, 2, generator=rng) - 1) * 6
    offset = (strength[..., None] * shifts).sum(1)
    grid = (coords + offset) / images.new_tensor([width, height]) * 2 - 1
    shifted = F.grid_sample(images, grid, align_corners=False, padding_mode="border")
    blurred = F.avg_pool2d(shifted, 5, stride=1, padding=2, count_include_pad=False)
    weight = exterior * strength.amax(1, keepdim=True)
    return images.lerp(shifted.lerp(blurred, .45), weight), weight


def restore(model, images, points, exterior):
    no_holes = torch.zeros_like(exterior)
    return (images + .25 * exterior * model(images, no_holes, heatmaps(points))).clamp(-1, 1)


def gradient_error(result, target, weight):
    dx = masked_l1(result.diff(dim=3), target.diff(dim=3), weight[..., 1:])
    dy = masked_l1(result.diff(dim=2), target.diff(dim=2), weight[..., 1:, :])
    return (dx + dy) / 2


def score_variants(variants, clean, changed):
    return [{"variant": name, "masked_rgb_mae": float(masked_l1(image, clean, changed).mean() * 127.5),
             "masked_gradient_mae": float(gradient_error(image, clean, changed).mean() * 127.5)}
            for name, image in variants.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-unet", required=True, type=Path)
    parser.add_argument("--portraits", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path, help="fresh selection run with source screen")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=76231)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("use a positive number of steps and a positive batch size")
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(args.seed)
    data = load(Path(__file__).resolve().parents[1])
    images, landmarks = data["train"]
    model = load_unet(args.initial_unet).train()
    torch.nn.init.zeros_(model.out.weight)
    torch.nn.init.zeros_(model.out.bias)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3.e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    log = []
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(images), (args.batch,), generator=rng)
        clean, points = pixels(images[indices], "cpu"), landmarks[indices]
        exterior = support(points)
        damaged, affected = corrupt(clean, exterior, rng)
        predicted = restore(model, damaged, points, exterior)
        weight = affected + .20 * exterior
        colour = masked_l1(predicted, clean, weight).mean()
        edge = gradient_error(predicted, clean, weight).mean()
        loss = colour + .5 * edge
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        if step == 1 or step % 64 == 0 or step == args.steps:
            entry = {"step": step, "colour_l1": colour.item(), "gradient_l1": edge.item()}
            log.append(entry)
            print(entry, flush=True)
    pd.DataFrame(log).to_csv(args.out / "training.csv", index=False)
    torch.save(model.state_dict(), args.out / "context-unet.pt")

    model.eval()
    with torch.inference_mode():
        val_images, val_points = data["val"]
        val_ids = torch.randperm(len(val_images), generator=torch.Generator().manual_seed(args.seed + 1))[:128]
        clean, points = pixels(val_images[val_ids], "cpu"), val_points[val_ids]
        exterior = support(points)
        damaged, affected = corrupt(clean, exterior, torch.Generator().manual_seed(args.seed + 2))
        learned = torch.cat([restore(model, image, shape, mask) for image, shape, mask in
                             zip(damaged.split(16), points.split(16), exterior.split(16))])
        blurred = F.avg_pool2d(damaged, 3, stride=1, padding=1, count_include_pad=False)
        sharpened = (damaged + .35 * exterior * (damaged - blurred)).clamp(-1, 1)
        outcomes = pd.DataFrame(score_variants({"Corrupted input": damaged, "Simple sharpen": sharpened,
                                                "Learned restoration": learned}, clean, affected))
        outcomes.to_csv(args.out / "validation.csv", index=False)
        print(outcomes.round(3).to_string(index=False), flush=True)
        labelled_rows([(name, to_uint8(batch[:8])) for name, batch in
                       [("Original validation", clean), ("Distorted", damaged),
                        ("Sharpened", sharpened), ("Learned restoration", learned)]], args.out / "validation.png")

        selection = pd.read_csv(args.selection / "selection.csv")
        shown = pd.read_csv(args.selection / "source-screen/source-indices.csv")
        viewed = set(selection.loc[shown.ordinary_quartet, "Ordinary draw"])
        viewed.update(selection.loc[shown.ranked_quartet, "Score with diversity"])
        available = selection.loc[~selection["Score with diversity"].isin(viewed), "Score with diversity"].to_numpy()
        audit_rng = np.random.default_rng(args.seed + 3)
        chosen = audit_rng.choice(available, 20, replace=False)
        with np.load(args.portraits, allow_pickle=False) as archive:
            source, points = archive["repaired"][chosen], torch.from_numpy(archive["target"][chosen])
        exterior = support(points)
        original = pixels(torch.from_numpy(source), "cpu")
        result = to_uint8(restore(model, original, points, exterior))
        protected = exterior[:, 0].eq(0).numpy()
        if np.any(source[protected] != result[protected]):
            raise RuntimeError("protected face pixels changed")
        pd.DataFrame({"pair": np.arange(1, len(chosen) + 1), "source_index": chosen}).to_csv(
            args.out / "review-indices.csv", index=False)
        blind_pairs(source, result, audit_rng, args.out, alternative="restored")
        labelled_rows([("Existing repair", source[:8]), ("Outer restoration", result[:8])], args.out / "comparison.png")
        np.savez_compressed(args.out / "portraits.npz", original=source, restored=result)


if __name__ == "__main__":
    main()
