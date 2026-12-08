"""Learn a paired-eye score from matched edits and test it on native portraits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from scripts.compare_anime_diffusion_checkpoints import feature_review
from scripts.evaluate_anime_faceweight import eye_gaps
from src.portrait_review import blind_pairs
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, pixels, reviewed_exclusions
from src.eye_pair_judge import EyeJudge, crop_eyes, lid_warp, open_frontal
from src.portrait_grid import labelled_rows, to_uint8


def warped(crops, rng, minimum, span):
    strength = minimum + span * torch.rand(len(crops), generator=rng)
    return lid_warp(crops, strength), lid_warp(crops, -strength)


def read_crops(split, ids):
    images, points, _ = split
    return crop_eyes(pixels(images[ids], "cpu"), points[ids])


def fit(train, seed, steps, out):
    rng = torch.Generator().manual_seed(seed)
    candidates = open_frontal(train[1]).nonzero().flatten()
    judges = {}
    for name, joint in (("Separate eyes", False), ("Paired eyes", True)):
        torch.manual_seed(seed)
        judges[name] = EyeJudge(joint=joint)
    optimizers = {name: torch.optim.AdamW(judge.parameters(), lr=1e-3) for name, judge in judges.items()}
    history = []
    for step in range(1, steps + 1):
        ids = candidates[torch.randint(len(candidates), (32,), generator=rng)]
        taller, narrower = warped(read_crops(train, ids), rng, .4, .25)
        for name, judge in judges.items():
            scores = judge.balanced_comparisons(taller, narrower)
            loss = (F.softplus(-scores[:2]).mean() + F.softplus(scores[2:]).mean()) / 2
            optimizers[name].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[name].step()
            if step == 1 or step % 100 == 0 or step == steps:
                history.append({"step": step, "judge": name, "balanced_loss": loss.item()})
        if step == 1 or step % 100 == 0 or step == steps:
            print(history[-2:], flush=True)
    pd.DataFrame(history).to_csv(out / "training.csv", index=False)
    torch.save({name: judge.state_dict() for name, judge in judges.items()}, out / "judges.pt")
    return {name: judge.eval() for name, judge in judges.items()}


@torch.inference_mode()
def test_edits(test, judges, seed, out):
    rng = torch.Generator().manual_seed(seed)
    ids = open_frontal(test[1]).nonzero().flatten()
    ids = ids[torch.randperm(len(ids), generator=rng)[:512]]
    records, examples = [], {}
    for name, strength, span in (("Weaker", .23, .12), ("Training range", .4, .25)):
        taller, narrower = warped(read_crops(test, ids), rng, strength, span)
        for model, judge in judges.items():
            scores = torch.cat([judge.balanced_comparisons(a, b) for a, b in
                                zip(taller.split(64), narrower.split(64), strict=True)], dim=1).numpy()
            positive, negative = scores[:2].ravel(), scores[2:].ravel()
            ranks = rankdata(np.concatenate((positive, negative)))[:len(positive)]
            roc_auc = (ranks.sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))
            margin = scores[:2].mean(0) - scores[2:].mean(0)
            records.append({"severity": name, "judge": model, "portraits": len(ids), "roc_auc": roc_auc,
                            "mean_matched_margin": margin.mean(), "fraction_matched_margin_positive": (margin > 1e-6).mean()})
        if name == "Training range":
            examples = {"Both taller": taller[:8], "Both narrower": narrower[:8],
                        "Different heights": torch.stack((taller[:8, 0], narrower[:8, 1]), dim=1)}
    table = pd.DataFrame(records)
    table.to_csv(out / "synthetic-test.csv", index=False)
    print(table.round(4).to_string(index=False), flush=True)
    labelled_rows([(name, to_uint8(F.pad(torch.cat((eyes[:, 0], eyes[:, 1]), dim=-1), (0, 0, 12, 12), value=1)))
                   for name, eyes in examples.items()], out / "eye-crops.png")


@torch.inference_mode()
def rank_portraits(images, train, val, judge, detector, seed, out):
    rng = np.random.default_rng(seed)
    detector = detector_with_scores(detector / "deps", detector / "model.safetensors")
    points, confidence = detector(images)
    eligible = open_frontal(points, confidence).numpy()
    scores = torch.cat([judge(crop_eyes(pixels(torch.from_numpy(batch), "cpu"), xy))
                        for batch, xy in zip(np.split(images, len(images) // 32), points.split(32), strict=True)]).numpy()
    val_ids = open_frontal(val[1]).nonzero().flatten().numpy()
    val_ids = rng.choice(val_ids, min(len(val_ids), 256), replace=False)
    calibration = torch.cat([judge(read_crops(val, ids)) for ids in torch.from_numpy(val_ids).split(32)]).numpy()
    cutoff = np.quantile(calibration, .05)

    quartets = np.arange(len(images)).reshape(-1, 4)
    before = quartets[:, 0]
    best = quartets[np.arange(len(before)), np.where(eligible[quartets], scores[quartets], -np.inf).argmax(1)]
    after = np.where(eligible[before] & (scores[before] < cutoff) & (scores[best] >= cutoff), best, before)
    changed = np.flatnonzero(after != before)
    pd.DataFrame({"quartet": np.arange(len(before)), "ordinary": before, "reviewed": after,
                  "ordinary_logit": scores[before], "reviewed_logit": scores[after],
                  "ordinary_eligible": eligible[before], "reviewed_eligible": eligible[after]}).to_csv(
                      out / "choices.csv", index=False)
    pd.DataFrame([{"portrait_count": len(before), "eligible_ordinary": int(eligible[before].sum()),
                   "replaced": len(changed), "calibration_count": len(calibration), "cutoff": cutoff}]).to_csv(
                       out / "selection-summary.csv", index=False)
    print(f"Paired-eye screen replaced {len(changed)} of {len(before)} choices", flush=True)
    if len(changed):
        picked = rng.choice(changed, min(24, len(changed)), replace=False)
        blind_pairs(images[before[picked]], images[after[picked]], rng, out, alternative="screened")
        pd.DataFrame({"pair": np.arange(1, len(picked) + 1), "quartet": picked}).to_csv(
            out / "reviewed-quartets.csv", index=False)
    ref = rng.choice(len(val[0]), len(before), replace=False)
    pd.DataFrame({"validation_index": ref, "archive_path": val[2][ref]}).to_csv(out / "reference-indices.csv", index=False)
    generated = {"Ordinary draws": images[before], "Paired-eye screen": images[after]}
    records = []
    for name, ids in (("Ordinary draws", before), ("Paired-eye screen", after)):
        stats = eye_gaps(lambda _: (points[ids], confidence[ids]), images[ids])
        gate = stats.eligible
        records.append({"group": name, "eligible": int(gate.sum()),
                        "iris_gap_flags": int((gate & (stats.chroma_gap > 20)).sum()),
                        "aperture_flags": int((gate & (stats.aperture_gap > .5)).sum())})
    pd.DataFrame(records).to_csv(out / "eye-checks.csv", index=False)
    labelled_rows([(name, batch[:8]) for name, batch in generated.items()], out / "selection.png")
    feature_review(out, val[0][ref].numpy(), train[0].numpy(), generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portraits", type=Path)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    with np.load(args.portraits, allow_pickle=False) as package:
        images = package["images"]
    if args.steps < 1 or images.shape != (256, 64, 64, 3) or images.dtype != np.uint8:
        parser.error("supply 256 native RGB portraits and a positive update count")
    torch.set_num_threads(4)
    split = load(Path(__file__).resolve().parents[1], include_paths=True,
                 exclude_paths=reviewed_exclusions(args.reviewed_exclusions), splits=("train", "val", "test"))
    args.out.mkdir(parents=True, exist_ok=False)
    judges = fit(split["train"], args.seed, args.steps, args.out)
    test_edits(split["test"], judges, args.seed + 1, args.out)
    rank_portraits(images, split["train"], split["val"], judges["Paired eyes"], args.detector, args.seed + 2, args.out)


if __name__ == "__main__":
    main()
