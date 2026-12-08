"""Compare ordinary draws with choosing one of four by a training-manifold score."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
import torch

from scripts.evaluate_anime_research import draw_grids, manifold_metrics, review_repetition
from src.portrait_review import draw_blind_grid
from src.evaluation import embed, inception_encoder, score_embeddings, unit
from src.stylegan import Generator, device_name, normal, uint8_images


def realism_scores(real, samples):
    """Use the three-neighbour radius and discard the widest half of the real balls."""
    distances = cdist(real, real)
    np.fill_diagonal(distances, np.inf)
    radii = np.partition(distances, 2, axis=1)[:, 2]
    keep = radii <= np.median(radii)
    distances_to_samples = cdist(real[keep], samples)
    ratio = radii[keep, None] / np.maximum(distances_to_samples, 1e-12)
    return ratio.max(axis=0)


def select_diverse(quartets, scores, vectors, similarity_cutoff):
    """Keep one candidate per quartet, discounting unusually close earlier selections."""
    selected = []
    for quartet in quartets:
        values = scores[quartet]
        if selected:
            similarities = np.einsum("ij,kj->ik", vectors[quartet], vectors[selected])
            novelty_penalty = np.clip(
                (similarities.max(axis=1) - similarity_cutoff) / (1 - similarity_cutoff), 0, 1
            )
            values = values - .5 * novelty_penalty
        selected.append(quartet[values.argmax()])
    return np.asarray(selected)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--diversity", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["resolution"] != 64 or state["generator_kind"] != "filtered-demod":
        parser.error("Use a 64 px filtered-demod checkpoint for this compact-generator comparison.")
    device = device_name()
    generator = Generator(resolution=64, kind=state["generator_kind"]).to(device).eval()
    generator.load_state_dict(state["ema"])
    net = inception_encoder(device)
    prepared = Path(__file__).resolve().parents[1] / "data/prepared64"
    train = np.load(prepared / "train.npy", mmap_mode="r")
    val = np.load(prepared / "val.npy", mmap_mode="r")
    train_ids = np.random.default_rng(85900).choice(len(train), 1024, replace=False)
    val_ids = np.random.default_rng(85901).choice(len(val), 512, replace=False)
    real = val[val_ids]
    real_features = embed(net, real, device)
    train_features = embed(net, train[train_ids], device)
    z = normal((2048, 64), 85902, device)
    images = np.concatenate([uint8_images(generator(batch)) for batch in z.split(32)])
    proposal_features = embed(net, images, device)
    scores = realism_scores(train_features, proposal_features)
    quartets = np.arange(len(images)).reshape(-1, 4)
    best = quartets[np.arange(len(quartets)), scores[quartets].argmax(axis=1)]
    ids = {"Ordinary draw": quartets[:, 0], "Best of four": best}
    selected = {"selected": np.isin(quartets.ravel(), best)}
    if args.diversity:
        cutoff = 1 - np.quantile(pdist(train_features, metric="cosine"), .01)
        diverse = select_diverse(quartets, scores, unit(proposal_features), cutoff)
        ids["Score and variety"] = diverse
        selected["selected_with_diversity"] = np.isin(quartets.ravel(), diverse)
        print(f"Training similarity cutoff: {cutoff:.6f}", flush=True)
    samples = {name: images[indices] for name, indices in ids.items()}
    features = {name: proposal_features[indices] for name, indices in ids.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    metrics, _ = score_embeddings({"test": real_features, **features})
    for i, name in enumerate(features):
        for col, value in zip(("precision", "recall", "density", "coverage"),
                              manifold_metrics(real_features, features[name])):
            metrics.loc[i, col] = value
    metrics.to_csv(args.out / "metrics.csv", index=False)
    pd.DataFrame({"latent_index": quartets.ravel(), "quartet": np.repeat(np.arange(len(best)), 4),
                  "realism_score": scores, **selected}).to_csv(
        args.out / "proposals.csv", index=False)
    draw_blind_grid(args.out, real, samples, count=24, seed=85904 if args.diversity else 85903, distinct=True)
    draw_grids(args.out / "quartets.png", samples, {}, title="What happens when we keep one of four draws?",
               detail="First eight independent quartets · ordinary row shows the first draw in each quartet")
    review_repetition(args.out, real, samples, {"Real validation": real_features, **features})
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
