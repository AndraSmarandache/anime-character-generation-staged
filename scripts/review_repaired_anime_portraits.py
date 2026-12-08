"""Create a blind source panel and check a repaired portrait batch against training."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.evaluate_anime_diffusion import nearest_training
from scripts.evaluate_anime_research import screen_training_neighbours
from scripts.run_anime_unet_heatmaps import load
from src.portrait_review import draw_blind_grid
from src.portrait_grid import labelled_rows
from src.face_data import difference_hash


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path, help="portraits.npz from the eye and mouth repair")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=32, help="blind source guesses per group")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.portraits, allow_pickle=False) as archive:
        raw, repaired = archive["original"], archive["repaired"]
    if args.count <= 0 or args.count % 4 or args.count * 2 > len(repaired):
        parser.error("--count must be a positive multiple of 4 and at most half the available portraits")
    data = load(Path(__file__).resolve().parents[1])
    val = data["val"][0].numpy()
    train = data["train"][0].numpy()
    reference = val[np.random.default_rng(args.seed).choice(len(val), len(repaired), replace=False)]
    args.out.mkdir(parents=True, exist_ok=False)
    draw_blind_grid(args.out, reference, {"repaired": repaired}, count=args.count, seed=args.seed + 1, distinct=True)
    print(f"Saved blind panel with {args.count * 2} portraits", flush=True)

    groups = {"Real validation": reference, "Raw diffusion": raw, "Repaired diffusion": repaired}
    screen_training_neighbours(args.out, train, groups)
    rows = []
    i, j = np.triu_indices(len(reference), k=1)
    for name, batch in groups.items():
        hashes = np.array([difference_hash(Image.fromarray(image)) for image in batch], dtype=np.uint64)
        nearest, distance = nearest_training(batch, train, "cpu")
        rows.append({"group": name, "images": len(batch), "pairs": len(i),
                     "close_hash_pairs": int((np.bitwise_count(hashes[i] ^ hashes[j]) <= 3).sum()),
                     "median_nearest_train_rgb_rms": np.median(distance), "min_nearest_train_rgb_rms": distance.min()})
        if name == "Repaired diffusion":
            selected = np.argsort(distance)[:8]
            labelled_rows([("Closest repaired\nsamples", batch[selected]),
                           ("Nearest training\nportraits", train[nearest[selected]])], args.out / "nearest-training.png")
    results = pd.DataFrame(rows)
    results.to_csv(args.out / "repetition-and-training-distance.csv", index=False)
    print(results.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
