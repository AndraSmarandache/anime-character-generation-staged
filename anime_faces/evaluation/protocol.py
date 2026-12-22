"""Measure fixed draws from the clean anime GAN and its two matched continuations."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from anime_faces.data.audit import OUT
from anime_faces.paths import available_device, digest
from anime_faces.inference.gan_checkpoints import checkpoint_model
from anime_faces.models.native_gan import (
    DISPLAY_SEEDS, EVALUATION_SEED_BANKS, draw, seed_grid,
)
from anime_faces.structure.geometry import population_bounds
from anime_faces.evaluation.scoring import BLIND_RANDOM, blind_comparison, face_extract, line_clarity, score_batch
from anime_faces.evaluation.distribution import quality


def comparison_grid(banks, output):
    from matplotlib import get_data_path

    before, after = banks["before"], banks["after"]
    tile, label_height, columns = 128, 24, 4
    width, height = columns*(2*tile+16), 42+(len(before)//columns)*(tile+label_height+10)
    grid = Image.new("RGB", (width, height), "#f2efe9")
    labels = ImageDraw.Draw(grid)
    typeface = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(str(typeface), size=17)
    title = "Same 32 seeds  |  Before on the left · After on the right"
    labels.text((8, 8), title, fill="#13151a", font=font)
    for i, (left, right, seed) in enumerate(zip(before, after, DISPLAY_SEEDS, strict=True)):
        x, y = (i%columns)*(2*tile+16), 34+(i//columns)*(tile+label_height+10)
        labels.text((x+4, y+1), str(seed), fill="#13151a", font=font)
        for j, image in enumerate((left, right)):
            grid.paste(Image.fromarray(image).resize((tile,tile), Image.Resampling.NEAREST),
                       (x+j*(tile+2), y+label_height))
    grid.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--device", default=available_device(), choices=("cpu", "mps", "cuda"))
    parser.add_argument("--n", type=int, default=940)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--seed-bank", choices=tuple(EVALUATION_SEED_BANKS), default="primary")
    args = parser.parse_args()
    review_seeds, metric_seeds = EVALUATION_SEED_BANKS[args.seed_bank]
    if not 64 <= args.n <= len(metric_seeds):
        parser.error(f"Use an evaluation sample size between 64 and {len(metric_seeds)}.")
    torch.set_num_threads(4)
    results = args.results or args.out / "evaluation"
    results.mkdir(parents=True, exist_ok=True)
    paths = {"before": args.before}
    if not args.validation_only:
        if not (args.after and args.control):
            parser.error("Final evaluation needs the anatomy and equal-exposure control checkpoints.")
        paths.update(after=args.after, control=args.control)
        signature = {name: digest(path) for name, path in paths.items()}
        display, blind = {}, {}
        branches = {}
        for arm, path in paths.items():
            net, state = checkpoint_model(path, args.device)
            expected = {"before": "baseline", "after": "anatomy", "control": "control"}[arm]
            if state["run"]["arm"] != expected:
                raise ValueError(f"Unexpected checkpoint arm for {path}")
            if arm != "before":
                if state["run"]["source"] != signature["before"]:
                    raise ValueError("The continuation did not start at the supplied baseline.")
                branches[arm] = (state["start"], state["step"], state["config"], state["run"]["lr_scale"])
            display[arm] = draw(net, DISPLAY_SEEDS, args.device)
            blind[arm] = draw(net, review_seeds, args.device)
            seed_grid(display[arm], DISPLAY_SEEDS, arm.capitalize()).save(results / f"{arm}-32.png")
        # Match start, end, model settings, and learning rate scale across arms.
        if branches["after"] != branches["control"]:
            raise ValueError("The continuation arms do not have matched exposure and hyperparameters.")
        comparison_grid(display, results / "before-after-32.png")
        np.savez_compressed(results / "display-32.npz", seeds=np.asarray(DISPLAY_SEEDS), **display)
        validation = np.load(args.out / "val.npy", mmap_mode="r")
        heldout = validation[np.random.default_rng(261215).permutation(len(validation))[:800]]
        observed = face_extract(heldout, args.device)
        valid = observed[2] & (observed[1].min(1).values.numpy() >= .30)
        bounds = population_bounds(observed[0][valid])
        clarity = np.quantile(line_clarity(heldout[valid], observed[0][valid]), [.10,.90])
        calibration = (*bounds, clarity)
        # Interleave samples under randomized opaque slots. The scoring stage sees RGB and
        # validation calibration only. Scores are mapped back to arms after inference.
        all_blind = np.concatenate(list(blind.values()))
        order = np.random.default_rng(BLIND_RANDOM+1).permutation(len(all_blind))
        masked = all_blind[order]
        measured = score_batch(masked, face_extract(masked, args.device), calibration)
        restored = measured.iloc[np.argsort(order)].reset_index(drop=True)
        scores = {arm: restored.iloc[i*len(review_seeds):(i+1)*len(review_seeds)].reset_index(drop=True)
                  for i, arm in enumerate(blind)}
        blind_results = []
        for first in ("before", "control"):
            path = results / f"blind-{first}-after"
            path.mkdir(exist_ok=True)
            blind_results.append(blind_comparison(blind, scores, first, "after", path, review_seeds))
        protocol = {
            "seed_bank": args.seed_bank, "checkpoint_sha256": signature, "fork_step": branches["after"][0], "final_step": branches["after"][1],
            "validation_calibration": int(valid.sum()), "reference_clarity_interval": clarity.tolist(),
            "blind_comparisons": blind_results,
        }
        (results / "blind-summary.json").write_text(json.dumps(protocol, indent=2, allow_nan=False)+"\n")
        print(json.dumps(blind_results, indent=2), flush=True)
    quality(args.out, results, paths, args.device, n=args.n, validation=args.validation_only, metric_seeds=metric_seeds)


if __name__ == "__main__":
    main()
