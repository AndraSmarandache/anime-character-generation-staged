"""Matched pilot: fill masked portrait regions with and without landmark heatmaps.

Both arms share the architecture, initial weights, batches and masks. The control
receives zero heatmap channels. Training uses the screened training split; every
reported number uses screened validation. The test split is not opened.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F

from scripts.fit_anime_landmark_probe import load_aligned_splits
from scripts.run_anime_face_balance import EXCLUDED
from src.gan_features import feature_net, features
from src.portrait_grid import to_uint8
from src.unet_heatmaps import (REGIONS, HeatmapUNet, PatchCritic, blob_mask, box_mask, close_eye, eye_aperture,
                               gradient_energy, heatmaps, iris_colour_error, load_unet)

TRAIN_REGIONS = ("left_eye", "right_eye", "both_eyes", "mouth", "nose_mouth")
# v1 to v3 used the "eyes" set; v4 adds the whole inner face and free-form blotches
MASK_SETS = {
    "eyes": dict(zip(TRAIN_REGIONS, (.3, .3, .15, .15, .1))),
    "face": {"left_eye": .2, "right_eye": .2, "both_eyes": .08, "mouth": .17, "nose_mouth": .1,
             "inner_face": .1, "blobs": .15},
}


def reviewed_exclusions(path):
    if path is None:
        return []
    return sorted(pd.read_csv(path, usecols=["archive_path"]).archive_path.dropna().unique().tolist())


def load(root, *, include_paths=False, exclude_paths=(), splits=("train", "val")):
    manifest_path = root / "data/prepared/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    aligned = load_aligned_splits(root / "data/raw/anime-faces-v1.zip",
                                  root / "data/prepared64/landmarks-source.npz", manifest_path)
    excluded_paths = EXCLUDED.union(exclude_paths)
    data = {}
    for split in splits:
        points, keep = aligned[split]
        paths = manifest.loc[manifest.split == split, "path"].to_numpy()
        excluded = np.isin(paths, tuple(excluded_paths))
        eligible = keep & ~excluded
        images = np.load(root / f"data/prepared64/{split}.npy", mmap_mode="r")[eligible]
        tensors = (torch.from_numpy(np.ascontiguousarray(images)), torch.from_numpy(points[eligible]))
        data[split] = (*tensors, paths[eligible]) if include_paths else tensors
    return data


def pixels(images, device):
    return images.to(device).permute(0, 3, 1, 2).float().div(127.5).sub(1)


def training_masks(points, rng, mask_set="eyes"):
    names, weights = zip(*MASK_SETS[mask_set].items())
    region = torch.multinomial(torch.tensor(weights), len(points), replacement=True, generator=rng)
    mask = torch.zeros(len(points), 1, 64, 64)
    for r, name in enumerate(names):
        rows = (region == r).nonzero().flatten()
        if len(rows):
            if name == "blobs":
                mask[rows] = blob_mask(points[rows], rng)
                continue
            pad = 2 + 3 * torch.rand(len(rows), 1, generator=rng)
            mask[rows] = box_mask(points[rows][:, REGIONS[name]], pad)
    return mask


def masked_l1(prediction, target, mask):
    return ((prediction - target).abs() * mask).sum((1, 2, 3)) / (3 * mask.sum((1, 2, 3)).clamp_min(1))


def patch_weights(mask):
    """Critic patches (16 x 16) that overlap the filled region."""
    return (F.avg_pool2d(mask, 4) > 0).to(mask.dtype)


def train(arm, data, args, device, out):
    torch.manual_seed(args.seed)
    model = HeatmapUNet(mirror=args.mirror).to(device)
    critic = PatchCritic().to(device) if args.adversarial > 0 else None
    betas = (.5, .99) if critic is not None else (.9, .999)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=betas, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    if critic is not None:
        critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, betas=(.5, .99))
    fnet = feature_net(device) if args.perceptual > 0 else None
    rng = torch.Generator().manual_seed(args.seed + 1)
    images, points = data["train"]
    order = torch.cat([torch.randperm(len(images), generator=rng)
                       for _ in range(args.steps * args.batch // len(images) + 1)])
    log, started = [], time.time()
    for step in range(args.steps):
        rows = order[step * args.batch:(step + 1) * args.batch]
        target, p = pixels(images[rows], device), points[rows]
        mask = training_masks(p, rng, args.mask_set).to(device)
        maps = heatmaps(p.to(device))
        if arm == "control":
            maps = torch.zeros_like(maps)
        prediction = model(target, mask, maps)
        composite = target * (1 - mask) + prediction * mask
        l1 = masked_l1(prediction, target, mask).mean()
        loss, row = l1, {"step": step, "masked_l1": l1.item()}
        if args.lowpass > 0:
            # colour fidelity: L1 between 4x average-pooled images, wherever a pooled cell touches the mask
            cells = (F.avg_pool2d(mask, 4) > 0).to(mask.dtype)
            lowpass = masked_l1(F.avg_pool2d(composite, 4), F.avg_pool2d(target, 4), cells).mean()
            loss = loss + args.lowpass * lowpass
            row["lowpass"] = lowpass.item()
        if fnet is not None:
            perceptual = (features(fnet, composite) - features(fnet, target)).abs().mean()
            loss = loss + args.perceptual * perceptual
            row["perceptual"] = perceptual.item()
        if critic is not None:
            weight = patch_weights(mask)
            real_score = critic(target, mask)
            fake_score = critic(composite.detach(), mask)
            critic_loss = (((1 - real_score).relu() + (1 + fake_score).relu()) * weight).sum() / weight.sum()
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_opt.step()
            adversarial = -(critic(composite, mask) * weight).sum() / weight.sum()
            loss = loss + args.adversarial * adversarial
            row.update(critic=critic_loss.item(), adversarial=adversarial.item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == args.steps - 1:
            log.append({**row, "seconds": time.time() - started})
            print(arm, log[-1], flush=True)
    pd.DataFrame(log).to_csv(out / f"train-{arm}.csv", index=False)
    torch.save(model.state_dict(), out / f"unet-{arm}.pt")
    return model.eval()


@torch.no_grad()
def fill(model, images, mask, maps, device, arm):
    results = []
    for i in range(0, len(images), 256):
        x = pixels(images[i:i + 256], device)
        m = mask[i:i + 256].to(device)
        h = maps[i:i + 256].to(device)
        if arm == "control":
            h = torch.zeros_like(h)
        y = model(x, m, h)
        results.append((x * (1 - m) + y * m).cpu())
    return torch.cat(results)



def conditions(points, rng):
    """Fixed validation conditions: plain occlusions, a donor eye-shape swap and a wink."""
    n = len(points)
    out = {}
    for name in TRAIN_REGIONS + ("inner_face",):
        out[name] = (box_mask(points[:, REGIONS[name]], 3.), points)
    eye = REGIONS["left_eye"]
    donor = torch.randperm(n, generator=rng)
    donor = torch.where(donor == torch.arange(n), (donor + 1) % n, donor)
    swapped = points.clone()
    shape = points[donor][:, eye]
    swapped[:, eye] = shape - shape.mean(1, keepdim=True) + points[:, eye].mean(1, keepdim=True)
    union = torch.cat((points[:, eye], swapped[:, eye]), dim=1)
    out["swap_left_eye"] = (box_mask(union, 3.), swapped)
    winked = close_eye(points, eye)
    union = torch.cat((points[:, eye], winked[:, eye]), dim=1)
    out["wink_left_eye"] = (box_mask(union, 3.), winked)
    return out, donor


def detector(deps, weights):
    sys.path.insert(0, str(deps))
    from anime_face_detector._landmark import load_landmark_model
    model = load_landmark_model(weights)
    box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)

    def estimate(images):
        found = [model.detect(image[:, :, ::-1].copy(), box)[0] for image in images]
        return torch.from_numpy(np.stack(found)[:, :, :2] / 32 - 1).float()
    return estimate


def sheet(rows, path, scale=3):
    grid = np.concatenate([np.concatenate(list(row), axis=1) for row in rows], axis=0)
    Image.fromarray(grid).resize((grid.shape[1] * scale, grid.shape[0] * scale), Image.Resampling.NEAREST).save(path)


def overlay(images, points, color=(255, 40, 40)):
    out = images.copy()
    pix = ((points.numpy() + 1) * 32).round().astype(int).clip(0, 63)
    for i in range(len(out)):
        out[i, pix[i, :, 1], pix[i, :, 0]] = color
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.e-3)
    parser.add_argument("--perceptual", type=float, default=0., help="SqueezeNet feature L1 weight")
    parser.add_argument("--adversarial", type=float, default=0., help="local PatchGAN hinge weight")
    parser.add_argument("--critic-lr", type=float, default=2.e-4)
    parser.add_argument("--mask-set", choices=tuple(MASK_SETS), default="eyes")
    parser.add_argument("--mirror", action="store_true", help="also feed the left-right flipped masked image")
    parser.add_argument("--lowpass", type=float, default=0., help="weight of an L1 loss on 4x pooled images")
    parser.add_argument("--reuse", type=Path, help="evaluate saved unet-{control,heatmap}.pt from this folder")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--arms", nargs="+", choices=("control", "heatmap"), default=["control", "heatmap"],
                        help="train only some arms (tuning runs); the matched comparison needs both")
    parser.add_argument("--detector-n", type=int, default=512)
    parser.add_argument("--detector-deps", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/deps"))
    parser.add_argument("--detector-weights", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/model.safetensors"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    auto = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(auto if args.device == "auto" else args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "device": str(device)}
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    data = load(root)
    print({k: len(v[0]) for k, v in data.items()}, "device", device, flush=True)
    models = {}
    for arm in args.arms:
        if args.reuse is None:
            models[arm] = train(arm, data, args, device, args.out)
        else:
            models[arm] = load_unet(args.reuse / f"unet-{arm}.pt", device)

    images, points = data["val"]
    conds, donor = conditions(points, torch.Generator().manual_seed(args.seed + 2))
    real = pixels(images, "cpu")
    rows, filled = [], {}
    for name, (mask, target_points) in conds.items():
        maps = heatmaps(target_points)
        for arm, model in models.items():
            result = fill(model, images, mask, maps, device, arm)
            filled[(name, arm)] = result
            rows.append({"condition": name, "arm": arm,
                         "masked_l1_to_original": masked_l1(result, real, mask).mean().item(),
                         "line_energy_ratio_to_real": (gradient_energy(result, mask).mean()
                                                       / gradient_energy(real, mask).mean()).item()})
            if name in ("left_eye", "right_eye"):
                # in 0-255 units, at the iris centre of the hidden eye
                rows[-1]["iris_colour_error"] = 127.5 * iris_colour_error(result, real, points, REGIONS[name]).mean().item()
    pd.DataFrame(rows).to_csv(args.out / "reconstruction.csv", index=False)
    print(pd.DataFrame(rows).to_string(), flush=True)

    # independent HRNetV2 readings on the first validation portraits
    n = min(args.detector_n, len(images))
    estimate = detector(args.detector_deps, args.detector_weights)
    reference = estimate(images[:n].numpy())
    eye = REGIONS["left_eye"]
    label = points[:n]
    readings = [{"condition": "real", "arm": "reference",
                 "eye_error_to_label_px": ((reference[:, eye] - label[:, eye]).norm(dim=-1) * 32).mean().item(),
                 "eye_aperture": eye_aperture(reference, eye).median().item()}]
    for (name, arm), result in filled.items():
        if name not in ("left_eye", "swap_left_eye", "wink_left_eye"):
            continue
        found = estimate(to_uint8(result[:n]))
        target = conds[name][1][:n]
        row = {"condition": name, "arm": arm,
               "eye_error_to_label_px": ((found[:, eye] - label[:, eye]).norm(dim=-1) * 32).mean().item(),
               "eye_error_to_target_px": ((found[:, eye] - target[:, eye]).norm(dim=-1) * 32).mean().item(),
               "target_shift_from_label_px": ((target[:, eye] - label[:, eye]).norm(dim=-1) * 32).mean().item(),
               "eye_aperture": eye_aperture(found, eye).median().item(),
               "target_aperture": eye_aperture(target, eye).median().item(),
               "label_aperture": eye_aperture(label, eye).median().item()}
        if name == "wink_left_eye":
            row["share_aperture_below_half_original"] = (
                eye_aperture(found, eye) < .5 * eye_aperture(reference, eye)).float().mean().item()
        if name == "swap_left_eye":
            to_target = (found[:, eye] - target[:, eye]).norm(dim=-1).mean(1)
            to_label = (found[:, eye] - label[:, eye]).norm(dim=-1).mean(1)
            row["share_closer_to_swapped_shape"] = (to_target < to_label).float().mean().item()
        readings.append(row)
    pd.DataFrame(readings).to_csv(args.out / "detector.csv", index=False)
    print(pd.DataFrame(readings).to_string(), flush=True)

    k = 10
    real8 = to_uint8(real[:k])
    swap_mask, swap_points = conds["swap_left_eye"]
    wink_mask, wink_points = conds["wink_left_eye"]
    grid = [real8]
    for name, target in (("left_eye", None), ("swap_left_eye", swap_points), ("wink_left_eye", wink_points)):
        masked = to_uint8(real[:k] * (1 - conds[name][0][:k]))
        grid.append(masked if target is None else overlay(masked, target[:k]))
        grid.extend(to_uint8(filled[(name, arm)][:k]) for arm in models)
    sheet(grid, args.out / "examples.png")
    np.save(args.out / "swap-donors.npy", donor.numpy())


if __name__ == "__main__":
    main()
