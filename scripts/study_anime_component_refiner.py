"""Learn to repair local reconstruction errors made by the native anime EDM."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, masked_l1, pixels, reviewed_exclusions
from scripts.train_anime_context_repair import gradient_error
from src.diffusion_checkpoints import load_ema
from src.face_balance import face_balance
from src.portrait_components import COMPONENTS, ComponentRefiner, component_maps
from src.portrait_grid import labelled_rows, to_uint8
from src.portrait_review import blind_pairs


@torch.no_grad()
def predict(denoiser, clean, generator):
    estimates, levels = [], []
    for batch in clean.split(16):
        sigma = .15 + .40 * torch.rand(len(batch), generator=generator)
        noisy = batch + sigma[:, None, None, None] * torch.randn(batch.shape, generator=generator)
        estimates.append(denoiser(noisy, sigma).clamp(-1, 1))
        levels.append(sigma)
    return torch.cat(estimates), torch.cat(levels)


def crop_batch(source, count, generator):
    images, points, paths = source
    eligible = face_balance(points)[2].nonzero().flatten()
    if len(eligible) < count:
        raise ValueError("the requested split has too few screened images")
    order = eligible[torch.randperm(len(eligible), generator=generator)[:count]]
    return pixels(images[order], "cpu"), component_maps(points[order]), paths[order.numpy()]


def measure(before, after, target, maps, noise):
    rows = []
    for index, name in enumerate((*COMPONENTS, "components")):
        mask = maps[:, index:index + 1] if index < len(COMPONENTS) else maps.amax(1, keepdim=True)
        available = mask.flatten(1).any(1)
        for label, values in (("EDM reconstruction", before), ("After refinement", after)):
            rgb = masked_l1(values, target, mask)
            gradient = gradient_error(values, target, mask)
            for band, keep in (("All", available), ("sigma >= 0.35", available & (noise >= .35))):
                rows.append({"region": name, "noise": band, "variant": label, "n": int(keep.sum()),
                             "rgb_mae": float(rgb[keep].mean() * 127.5),
                             "gradient_mae": float(gradient[keep].mean() * 127.5)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reviewed-exclusions", required=True, type=Path)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--identity-weight", type=float, default=1.,
                        help="loss weight for the three intact drawings in each batch")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.train_count < 16:
        parser.error("use at least one update and 16 training crops")
    if not 0 <= args.identity_weight <= 1:
        parser.error("the identity weight must be between 0 and 1")
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    data = load(root, include_paths=True, exclude_paths=reviewed_exclusions(args.reviewed_exclusions))
    train, train_maps, train_paths = crop_batch(data["train"], args.train_count, rng)
    val, val_maps, val_paths = crop_batch(data["val"], 96, rng)
    del data
    with np.load(args.portraits, allow_pickle=False) as archive:
        generated = archive["images"]
    if generated.shape != (64, 64, 64, 3) or generated.dtype != np.uint8:
        parser.error("supply 64 native RGB portraits in a uint8 archive")
    args.out.mkdir(parents=True, exist_ok=False)
    denoiser, step, _ = load_ema(args.checkpoint)
    train_input, train_sigma = predict(denoiser, train, rng)
    val_input, val_sigma = predict(denoiser, val, rng)
    del denoiser
    print(f"Prepared {len(train)} training and {len(val)} validation reconstructions", flush=True)

    model = ComponentRefiner()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    loss_weight = torch.ones(12)
    loss_weight[9:] = args.identity_weight
    log = []
    for update in range(1, args.steps + 1):
        batch = torch.randint(len(train), (12,), generator=rng)
        target, maps = train[batch], train_maps[batch]
        inputs = torch.cat((train_input[batch[:9]], target[9:]))
        weight = maps.amax(1, keepdim=True)
        pred = model(inputs, maps)
        pixel_loss = masked_l1(pred, target, weight)
        edge_loss = gradient_error(pred, target, weight)
        loss = ((pixel_loss + .65 * edge_loss) * loss_weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        log.append({"update": update, "loss": loss.item()})
        if update % 96 == 0:
            print(f"Update {update}: {np.mean([row['loss'] for row in log[-96:]]):.5f}", flush=True)

    model.eval()
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    with torch.no_grad():
        reconstructed = torch.cat([model(x, m) for x, m in zip(val_input.split(16), val_maps.split(16), strict=True)])
        intact = torch.cat([model(x, m) for x, m in zip(val.split(16), val_maps.split(16), strict=True)])
        points, scores = estimate(generated)
        maps = component_maps(points, scores)
        original = pixels(torch.from_numpy(generated), "cpu")
        refined = to_uint8(torch.cat([model(x, m) for x, m in zip(original.split(16), maps.split(16), strict=True)]))
    unchanged = ~maps.amax(1).bool().numpy()
    assert np.array_equal(refined[unchanged], generated[unchanged])
    scores = measure(val_input, reconstructed, val, val_maps, val_sigma)
    scores.to_csv(args.out / "validation.csv", index=False)
    intact_change = masked_l1(intact, val, val_maps.amax(1, keepdim=True)) * 127.5
    pd.DataFrame({"archive_path": val_paths, "intact_component_mae": intact_change.numpy()}).to_csv(
        args.out / "intact-validation.csv", index=False)
    pd.DataFrame(log).to_csv(args.out / "training.csv", index=False)
    for split, paths, sigma in (("train", train_paths, train_sigma), ("val", val_paths, val_sigma)):
        pd.DataFrame({"archive_path": paths, "sigma": sigma.numpy()}).to_csv(args.out / f"{split}-inputs.csv", index=False)
    delta = np.abs(refined.astype(np.int16) - generated).mean((1, 2, 3))
    windows = maps.flatten(2).any(2).numpy()
    frame = pd.DataFrame(windows, columns=COMPONENTS)
    frame.insert(0, "sample_index", np.arange(len(frame)))
    frame["rgb_change"] = delta
    frame.to_csv(args.out / "generated.csv", index=False)
    np.savez_compressed(args.out / "portraits.npz", images=refined, before=generated)
    torch.save({"state": model.state_dict(), "base_step": step, "seed": args.seed, "updates": args.steps,
                "identity_weight": args.identity_weight},
               args.out / "refiner.pt")
    labelled_rows([("Clean validation", to_uint8(val[:8])), ("EDM reconstruction", to_uint8(val_input[:8])),
                   ("After refinement", to_uint8(reconstructed[:8]))], args.out / "validation.png")
    labelled_rows([("Regular sampling", generated[:8]), ("After refinement", refined[:8])], args.out / "comparison.png")
    blind_pairs(generated[:24], refined[:24], np.random.default_rng(args.seed + 1), args.out)
    print(scores.query("region == 'components'").round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
