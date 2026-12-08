"""Check a trained portrait critic on held-out images and matched perturbations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.run_anime_unet_heatmaps import load, pixels
from src.diffusion_checkpoints import load_ema
from src.portrait_grid import labelled_rows, to_uint8
from src.stylegan import Discriminator


def luminance(images):
    coefficients = images.new_tensor((.299, .587, .114))[None, :, None, None]
    return (images * coefficients).sum(1, keepdim=True)


def matched_edits(images):
    luma = luminance(images)
    blurred = F.avg_pool2d(F.pad(luma, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    # clip the shared RGB shift to keep each pixel in gamut without changing chroma
    soft_edges = (.5 * (blurred - luma)).clamp(-1 - images.amin(1, keepdim=True), 1 - images.amax(1, keepdim=True))
    soft_edges = soft_edges.expand_as(images)
    less_colour = .25 * (luma - images)
    rms_edge = soft_edges.square().mean((1, 2, 3), keepdim=True).sqrt()
    rms_colour = less_colour.square().mean((1, 2, 3), keepdim=True).sqrt()
    rms = torch.minimum(rms_edge, rms_colour)
    edge_edit = images + soft_edges * (rms / rms_edge.clamp_min(1e-10))
    colour_edit = images + less_colour * (rms / rms_colour.clamp_min(1e-10))
    return edge_edit, colour_edit, rms.flatten() * 127.5


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_ema", type=Path)
    parser.add_argument("adversary_state", type=Path)
    parser.add_argument("uniform_samples", type=Path)
    parser.add_argument("adversarial_samples", type=Path)
    parser.add_argument("--reference-list", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=263044)
    args = parser.parse_args()
    torch.set_num_threads(3)
    denoiser, step, config = load_ema(args.baseline_ema)
    checkpoint = torch.load(args.adversary_state, weights_only=False, map_location="cpu")
    if (checkpoint["step"] != step or checkpoint["config"].get("parent_step") != config.get("parent_step")
            or checkpoint["config"]["seed"] != config["seed"]):
        parser.error("supply a matched baseline EMA and adversarial training state")
    critic = Discriminator(resolution=64, fixed_spread=0.).eval()
    critic.load_state_dict(checkpoint["adversary"]["critic"])

    references = pd.read_csv(args.reference_list)
    images, _, paths = load(Path(__file__).resolve().parents[1], include_paths=True)["val"]
    indices = references["validation_index"].to_numpy()
    if (not len(indices) or not np.issubdtype(indices.dtype, np.integer) or len(np.unique(indices)) != len(indices)
            or np.any((indices < 0) | (indices >= len(paths)))
            or not np.array_equal(paths[indices], references["archive_path"].to_numpy())):
        parser.error("the reference list does not match the local validation split")
    if set(paths[indices]).intersection(config.get("excluded_paths", [])):
        parser.error("the reference list includes excluded drawings")
    clean = pixels(images[indices], "cpu")
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(args.seed))
    noisy = clean + .5 * noise
    recon = torch.cat([denoiser(batch, torch.full((len(batch),), .5)) for batch in noisy.split(8)]).clamp(-1, 1)
    edges, colour, change = matched_edits(recon)
    for edited in (edges, colour):
        torch.testing.assert_close((edited - recon).square().mean((1, 2, 3)).sqrt() * 127.5, change, atol=1e-5, rtol=1e-5)
    def scores(batch):
        return torch.cat([critic(chunk) for chunk in batch.split(16)])

    ordinary = scores(recon)
    edge_drop, colour_drop = ordinary - scores(edges), ordinary - scores(colour)
    rows = pd.DataFrame({"archive_path": paths[indices], "rgb_rms_change": change.numpy(),
                         "edge_logit_drop": edge_drop.numpy(), "chroma_logit_drop": colour_drop.numpy()})
    paired = (edge_drop - colour_drop).numpy()
    boot = np.random.default_rng(args.seed + 1).choice(paired, (10_000, len(paired)), replace=True).mean(axis=1)
    low, high = np.quantile(boot, (.025, .975))
    summary = rows.mean(numeric_only=True).to_dict()
    summary.update(n=len(rows), mean_paired_drop=float(paired.mean()), ci_low=low, ci_high=high)

    real_logits = scores(clean)
    groups = {"Real validation": clean}
    for label, path in (("Uniform draws", args.uniform_samples), ("Adversarial draws", args.adversarial_samples)):
        with np.load(path, allow_pickle=False) as batch:
            groups[label] = pixels(torch.from_numpy(batch["images"].copy()), "cpu")
    discrimination = []
    for label, group in groups.items():
        logits = scores(group)
        difference = real_logits[:, None] - logits[None, :]
        auc = (difference.gt(0).float() + .5 * difference.eq(0).float()).mean()
        chroma = (group - luminance(group)).square().mean((1, 2, 3)).sqrt().mean() * 127.5
        discrimination.append({"sample": label, "n": len(logits), "acceptance_at_zero": logits.gt(0).float().mean().item(),
                               "mean_logit": logits.mean().item(), "mean_chroma_rms": chroma.item(),
                               "auc_real_above_fake": None if label == "Real validation" else auc.item()})

    args.out.mkdir(parents=True, exist_ok=False)
    rows.to_csv(args.out / "critic-perturbations.csv", index=False)
    pd.DataFrame([summary]).to_csv(args.out / "critic-perturbation-summary.csv", index=False)
    pd.DataFrame(discrimination).to_csv(args.out / "critic-source-scores.csv", index=False)
    labelled_rows([(label, to_uint8(values[:8])) for label, values in
                   (("EDM prediction", recon), ("Softer edges", edges), ("Reduced chroma", colour))], args.out / "comparison.png", scale=2)
    print(pd.DataFrame([summary]).round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(discrimination).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
