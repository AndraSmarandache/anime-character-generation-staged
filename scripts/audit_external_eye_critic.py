"""Score matched eye edits with published and adapted native StyleGAN2 critics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from scripts.check_anime_eye_balance import conditions, plot_examples, validation_eyes
from scripts.run_anime_face_balance import EXCLUDED
from scripts.sample_external_anime_stylegan import load_external_checkpoint
from scripts.train_external_anime_transfer import STYLEGAN2_SHA256, normalize


def equalize_edits(images, eye_points, sides):
    variants = conditions(images, eye_points, sides)
    for kind in ("widen", "colour"):
        names = [f"One eye {kind}", f"Both eyes {kind}"]
        residuals = [variants[name] - images for name in names]
        amounts = [np.abs(residual).mean(axis=(1, 2, 3), keepdims=True) for residual in residuals]
        target = np.minimum(*amounts)
        for name, residual, amount in zip(names, residuals, amounts, strict=True):
            weight = np.divide(target, amount, out=np.ones_like(amount), where=amount > 0)
            variants[name] = images + weight * residual
    return variants


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, nargs="*")
    parser.add_argument("--reviewed-exclusions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    root = Path(__file__).resolve().parents[1]
    points, candidates = validation_eyes(root)
    manifest = pd.read_csv(root / "data/prepared/manifest.csv")
    paths = manifest.loc[manifest.split.eq("val"), "path"].to_numpy()
    excluded = set(EXCLUDED)
    for ledger in args.reviewed_exclusions:
        table = pd.read_csv(ledger)
        column = "archive_path" if "archive_path" in table else "path"
        excluded.update(table[column].dropna())
    eligible = candidates[~np.isin(paths[candidates], tuple(excluded))]
    if len(eligible) < 192:
        parser.error("192 screened, open-eye validation crops are required")
    rng = np.random.default_rng(402064)
    indices = rng.choice(eligible, 192, replace=False)
    images = np.load(root / "data/prepared64/val.npy", mmap_mode="r")[indices].astype(np.float32)
    sides = rng.integers(2, size=len(indices))
    variants = equalize_edits(images, points[indices], sides)
    tensors = {label: normalize(torch.from_numpy(data), "cpu") for label, data in variants.items()}
    edit_sizes = {label: np.abs(data - images).mean(axis=(1, 2, 3)) for label, data in variants.items()}

    module, config, source, digest = load_external_checkpoint("StyleGAN2", args.checkpoint, args.vendor)
    if digest != STYLEGAN2_SHA256:
        parser.error("use the pinned WideMax native 64 px checkpoint")
    critic = module.Discriminator(**config["Disc_config"]).eval()
    judges = {"Published critic": source["D"]}
    for path in args.adapted or ():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"]["checkpoint_sha256"] != digest:
            parser.error(f"unexpected source checkpoint for {path}")
        name = state["config"].get("initialization", "published-pair")
        if state["config"].get("frozen_generator_prefixes"):
            name += " with frozen generator blocks"
        if name in judges:
            parser.error("supply at most one result per initialisation")
        judges[name] = state["critic"]

    rows = []
    for name, weights in judges.items():
        critic.load_state_dict(weights)
        scores = {label: torch.cat([critic(batch) for batch in data.split(32)]).flatten().numpy()
                  for label, data in tensors.items()}
        if not all(np.isfinite(values).all() for values in scores.values()):
            raise FloatingPointError(f"non-finite logits in {name}")
        for kind in ("widen", "colour"):
            one, both = f"One eye {kind}", f"Both eyes {kind}"
            if not np.allclose(edit_sizes[one], edit_sizes[both], rtol=0, atol=1e-5):
                raise RuntimeError("unequal RGB edit amounts")
            rows.append(pd.DataFrame({"critic": name, "edit": kind, "archive_path": paths[indices],
                                      "edited_eye": sides, "rgb_mae": edit_sizes[one],
                                      "unedited_logit": scores["Unedited"], "one_eye_logit": scores[one],
                                      "two_eye_logit": scores[both]}))
    detail = pd.concat(rows, ignore_index=True)
    detail["one_eye_penalty"] = detail.two_eye_logit - detail.one_eye_logit
    measured = detail.assign(positive=detail.one_eye_penalty > 1e-6, negative=detail.one_eye_penalty < -1e-6)
    summary = measured.groupby(["critic", "edit"], sort=False).agg(
        portraits=("rgb_mae", "size"), mean_rgb_mae=("rgb_mae", "mean"),
        median_one_eye_penalty=("one_eye_penalty", "median"),
        one_eye_lower=("positive", "sum"), both_eyes_lower=("negative", "sum"))
    summary["two_sided_p"] = [binomtest(a, a + b).pvalue if a + b else 1.
                             for a, b in zip(summary.one_eye_lower, summary.both_eyes_lower, strict=True)]
    args.out.mkdir(parents=True, exist_ok=False)
    detail.to_csv(args.out / "scores.csv", index=False)
    summary.to_csv(args.out / "summary.csv")
    plot_examples(args.out / "eye-edits.png", variants)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
