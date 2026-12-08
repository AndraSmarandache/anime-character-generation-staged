"""Score diffusion checkpoints against the same real set as the final repair review.

The real reference, the demo portraits and the repaired portraits come from the
final repair run (latent seed 90301), so every number here is directly comparable
with that table. For each EMA checkpoint the script samples portraits with the EDM
Heun sampler and writes feature metrics, repetition counts, a training-neighbour
screen with nearest-neighbour sheets, a comparison sheet and a blind review grid.
With --harmonise-eyes the last diffusion group is also scored after the less open eye
takes the iris colour of the other one (the colour transfer of chapter 6, no redrawing).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate_anime_research import (manifold_metrics, review_repetition,
                                             screen_training_neighbours)
from scripts.repair_anime_eyes import detector_with_scores, readings
from scripts.run_anime_unet_heatmaps import load
from src.portrait_review import draw_blind_grid
from src.diffusion import sample
from src.diffusion_checkpoints import load_ema
from src.unet_heatmaps import harmonise_eyes
from src.evaluation import embed, inception_encoder, score_embeddings
from src.portrait_grid import labelled_rows
from src.stylegan import device_name


def nearest_training(samples, train, device):
    """Index and RGB distance of the nearest train portrait for each sample (pixel L2)."""
    bank = torch.from_numpy(train).to(device).flatten(1).float()
    bank_norm = bank.square().sum(1)
    indices, distances = [], []
    for chunk in np.array_split(samples, max(1, len(samples) // 64)):
        query = torch.from_numpy(chunk).to(device).flatten(1).float()
        d = query.square().sum(1, keepdim=True) - 2 * query @ bank.T + bank_norm[None]
        value, index = d.min(1)
        indices.append(index.cpu())
        distances.append(value.clamp_min(0).sqrt().cpu() / np.sqrt(bank.shape[1]))
    return torch.cat(indices).numpy(), torch.cat(distances).numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="ema-*.pt files from train_anime_diffusion")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repair-run", type=Path,
                        default=Path("outputs/resolution64/study/final-repair-blind-90301"))
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--latent-seed", type=int, default=90301)
    parser.add_argument("--sampler-steps", type=int, default=32)
    parser.add_argument("--churn", type=float, default=0.)
    parser.add_argument("--blind", action="store_true", help="draw a blind grid for the last checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--guide", type=Path, help="earlier EMA checkpoint used for autoguidance")
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.],
                        help="autoguidance weights; each one is sampled as its own group")
    parser.add_argument("--no-landmarks", action="store_true", help="skip the HRNet eye readings")
    parser.add_argument("--harmonise-eyes", action="store_true",
                        help="add the last diffusion group with matched iris colours")
    parser.add_argument("--detector-deps", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/deps"))
    parser.add_argument("--detector-weights", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/model.safetensors"))
    args = parser.parse_args()
    device = device_name() if args.device == "auto" else args.device
    root = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=True)

    data = load(root)
    val_images = data["val"][0].numpy()
    train_images = data["train"][0].numpy()
    order = np.random.default_rng(args.latent_seed + 1).permutation(len(val_images))
    reference = val_images[order[:args.count]]  # the same real set as scripts/repair_anime_eyes.py
    repair = np.load(args.repair_run / "portraits.npz")
    groups = {"Demo 36k": repair["original"][:args.count], "Demo + repair": repair["repaired"][:args.count]}

    guide, guide_step, _ = load_ema(args.guide, device) if args.guide else (None, None, None)
    latents = torch.randn(args.count, 3, 64, 64, generator=torch.Generator().manual_seed(args.latent_seed))
    for path in args.checkpoints:
        model, step, _ = load_ema(path, device)
        for weight in args.guidance:
            images = []
            for chunk in latents.split(64):
                out = sample(model, chunk.to(device), steps=args.sampler_steps, s_churn=args.churn,
                             guide=guide, guidance=weight)
                images.append(out.add(1).mul(127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
            label = f"Diffusion {step / 1000:g}k"
            name = f"samples-{step:06d}"
            if guide is not None and weight != 1.:
                label += f" guided {weight:g} by {guide_step / 1000:g}k"
                name += f"-guided-{weight:g}-by-{guide_step:06d}"
            groups[label] = np.concatenate(images)
            np.savez_compressed(args.out / f"{name}.npz", images=groups[label])
            print(f"sampled {label}", flush=True)

    estimate = None
    if args.harmonise_eyes or not args.no_landmarks:
        estimate = detector_with_scores(args.detector_deps, args.detector_weights)
    if args.harmonise_eyes:
        label = list(groups)[-1]
        groups[f"{label} + eye colour"], edited = harmonise_eyes(groups[label], *estimate(groups[label]))
        np.savez_compressed(args.out / f"{name}-eye-colour.npz", images=groups[f"{label} + eye colour"],
                            edited=edited)
        print(f"eye colour matched in {edited.sum()} of {len(edited)} portraits", flush=True)

    network = inception_encoder("cpu")
    features = {"Real validation": embed(network, reference, "cpu")}
    features.update({name: embed(network, images, "cpu") for name, images in groups.items()})
    scores, _ = score_embeddings({"test": features["Real validation"],
                                  **{name: features[name] for name in groups}})
    scores[["precision", "recall", "density", "coverage"]] = [
        manifold_metrics(features["Real validation"], features[name]) for name in scores.setting]
    scores.to_csv(args.out / "feature-metrics.csv", index=False)
    print(scores.round(4).to_string(index=False), flush=True)

    if not args.no_landmarks:
        # eye confidence, eye asymmetry and the colour difference between the two irises (chapter 6)
        rows = [readings(estimate, images, name)[1]
                for name, images in {"Real validation": reference, **groups}.items()]
        pd.DataFrame(rows).to_csv(args.out / "landmarks.csv", index=False)
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    review_repetition(args.out, reference, groups, features)
    screen_training_neighbours(args.out, train_images, groups)
    print(pd.read_csv(args.out / "repetition.csv").to_string(index=False))
    print(pd.read_csv(args.out / "training-neighbour-summary.csv").to_string(index=False))

    last = list(groups)[-1]
    index, distance = nearest_training(groups[last], train_images, device)
    _, real_distance = nearest_training(reference, train_images, device)
    pd.DataFrame({"setting": [last, "Real validation"],
                  "median_rgb_rms_to_nearest_train": [np.median(distance), np.median(real_distance)],
                  "min_rgb_rms_to_nearest_train": [distance.min(), real_distance.min()]}
                 ).to_csv(args.out / "nearest-train-pixels.csv", index=False)
    closest = np.argsort(distance)[:8]
    labelled_rows([(f"{last}\nclosest to\ntraining", groups[last][closest]),
                   ("Nearest\ntraining\nportrait", train_images[index[closest]]),
                   (f"{last}\nrandom", groups[last][8:16]),
                   ("Nearest\ntraining\nportrait", train_images[index[8:16]])],
                  args.out / "nearest-training.png")
    pick = np.arange(24, 32)
    labelled_rows([("Real\ndrawings", reference[pick]), ("Demo 36k", groups["Demo 36k"][pick]),
                   ("Demo +\nrepair", groups["Demo + repair"][pick])]
                  + [(name, groups[name][:8]) for name in groups if name.startswith("Diffusion")],
                  args.out / "comparison.png")
    if args.blind:
        # independent draws: every tile comes from a different sample index, so raw and edited
        # versions of the same portrait never appear together
        blind = {"Demo 36k": groups["Demo 36k"], "Demo + repair": groups["Demo + repair"], last: groups[last]}
        if args.harmonise_eyes:
            blind[last.removesuffix(" + eye colour")] = groups[last.removesuffix(" + eye colour")]
        draw_blind_grid(args.out, reference, blind, count=24, seed=args.latent_seed + 7, distinct=True)


if __name__ == "__main__":
    main()
