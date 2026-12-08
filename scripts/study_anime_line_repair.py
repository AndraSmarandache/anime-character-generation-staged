"""Compare interpolation and learned inpainting for thin marks between the eyes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anime_masked_edm import redraw, region_mae
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.diffusion_checkpoints import load_ema
from src.portrait_grid import labelled_rows, to_uint8
from src.portrait_line_repair import LineRepair, vertical_fill


def bridge_masks(points, rng):
    anchors = (points[:, [13, 17]] + 1) * 32
    centre = anchors.mean(1)
    gap = (anchors[:, 1, 0] - anchors[:, 0, 0]).abs()
    width, tilt, thickness, offset = torch.rand(4, len(points), generator=rng)
    axis = torch.arange(64) + .5
    dx = axis - centre[:, 0, None]
    dy = axis - centre[:, 1, None] - (offset[:, None] - .5) * 3
    line = dx[:, None, :] * (tilt[:, None, None] - .5) * .35
    length = gap[:, None] * (.22 + .18 * width[:, None])
    mask = (dx.abs() <= length)[:, None, :] & ((dy[:, :, None] - line).abs() <= .55 + .7 * thickness[:, None, None])
    return mask[:, None] & ((axis > .5) & (axis < 63.5))[None, None, :, None]


def eligible(points):
    anchors = points[:, [13, 17]]
    return (torch.isfinite(anchors).all((1, 2)) & ((anchors[:, 0, 0] - anchors[:, 1, 0]).abs() >= .18)
            & (anchors.abs().amax((1, 2)) < .86)).nonzero().flatten()


@torch.inference_mode()
def repairs(model, denoiser, source, mask, device, seed):
    prior = vertical_fill(source, mask)
    fitted = torch.cat([model(p, m) for p, m in zip(prior.split(16), mask.split(16), strict=True)])
    noise = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed))
    context = torch.cat([redraw(denoiser, p.to(device), m.to(device), n.to(device), .9,
                                project=True).cpu()
                         for p, m, n in zip(prior.split(8), mask.split(8), noise.split(8), strict=True)])
    variants = {"Interpolation": prior, "Learned correction": fitted, "EDM correction": context}
    for result in variants.values():
        if not torch.equal(result.masked_fill(mask, 0), source.masked_fill(mask, 0)):
            raise RuntimeError("the repair changed an unmarked pixel")
    return variants


def marked_portraits(archive, ledger):
    with np.load(archive, allow_pickle=False) as data:
        images = data["images"]
        step = int(data["checkpoint_step"])
        seed = int(data["seed"])
    table = pd.read_csv(ledger)
    columns = ["sample", "x0", "y0", "x1", "y1"]
    if not set(columns) <= set(table) or not len(table):
        raise ValueError("supply sample and rectangle coordinates for every reviewed mark")
    if (images.ndim != 4 or images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8
            or not all(pd.api.types.is_integer_dtype(table[col]) for col in columns)
            or not table["sample"].is_unique or not table["sample"].between(0, len(images) - 1).all()
            or not ((0 <= table.x0) & (table.x0 < table.x1) & (table.x1 <= 64)
                    & (0 < table.y0) & (table.y0 < table.y1) & (table.y1 < 64)).all()):
        raise ValueError("use native portraits and unique valid half-open mark rectangles")
    masks = torch.zeros(len(table), 1, 64, 64, dtype=torch.bool)
    for mask, (_, x0, y0, x1, y1) in zip(masks, table[columns].itertuples(index=False, name=None), strict=True):
        mask[:, y0:y1, x0:x1] = True
    return images[table["sample"]], masks, table, step, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--marks", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="device used by the frozen EDM")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("provide a positive update count")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    generated, marked, ledger, archive_step, archive_seed = marked_portraits(args.portraits, args.marks)
    denoiser, step, _ = load_ema(args.checkpoint, device=args.device)
    if step != archive_step:
        parser.error("use portraits from the selected EMA")
    split = load(Path(__file__).resolve().parents[1], include_paths=True,
                 exclude_paths=reviewed_exclusions(args.reviewed_exclusions))
    images, points, _ = split["train"]
    candidates = eligible(points)
    model = LineRepair()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    args.out.mkdir(parents=True, exist_ok=False)
    log = []
    for update in range(1, args.steps + 1):
        ids = candidates[torch.randint(len(candidates), (16,), generator=rng)]
        clean = pixels(images[ids], "cpu")
        mask = bridge_masks(points[ids], rng)
        prior = vertical_fill(clean, mask)
        loss = region_mae(model(prior, mask), clean, mask).mean() / 127.5
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update == 1 or update % 40 == 0 or update == args.steps:
            log.append({"update": update, "masked_mae": loss.item() * 127.5})
            print(log[-1], flush=True)
    pd.DataFrame(log).to_csv(args.out / "training.csv", index=False)
    torch.save({"model": model.state_dict(), "seed": args.seed, "steps": args.steps}, args.out / "line-repair.pt")

    model.eval()
    images, points, paths = split["val"]
    candidates = eligible(points)
    val_rng = torch.Generator().manual_seed(args.seed + 1)
    ids = candidates[torch.randperm(len(candidates), generator=val_rng)[:64]]
    clean = pixels(images[ids], "cpu")
    mask = bridge_masks(points[ids], val_rng)
    opacity = .65 + .30 * torch.rand(len(ids), 1, 1, 1, generator=val_rng)
    damaged = torch.where(mask, clean.lerp(torch.full_like(clean, -.9), opacity), clean)
    validation = {"Artificial mark": damaged, **repairs(model, denoiser, damaged, mask, args.device, args.seed + 2)}
    records = pd.DataFrame({"archive_path": paths[ids], "marked_pixels": mask.sum((1, 2, 3)).numpy(),
                            **{name: region_mae(result, clean, mask).numpy() for name, result in validation.items()}})
    records.to_csv(args.out / "validation.csv", index=False)
    table = records.drop(columns="archive_path").agg(["mean", "median"]).T
    table.to_csv(args.out / "validation-summary.csv")
    print(table.round(2).to_string(), flush=True)
    labelled_rows([(name, to_uint8(result[:8])) for name, result in
                   {"Real validation": clean, **validation}.items()], args.out / "validation.png")

    source = pixels(torch.from_numpy(generated), "cpu")
    outputs = {"Original draw": source, **repairs(model, denoiser, source, marked, args.device, args.seed + 3)}
    labelled_rows([(name, to_uint8(result)) for name, result in outputs.items()], args.out / "generated.png", scale=6)
    ledger.assign(checkpoint_step=step, noise_seed=archive_seed,
                  marked_pixels=marked.sum((1, 2, 3)).numpy()).to_csv(args.out / "generated-marks.csv", index=False)
    np.savez_compressed(args.out / "generated.npz", **{name: to_uint8(result) for name, result in outputs.items()})


if __name__ == "__main__":
    main()
