"""Compare an ordinary draw with two rules that choose one of four repaired portraits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import pdist
from torch import nn
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

from scripts.evaluate_anime_faceweight import eye_gaps
from scripts.evaluate_anime_realism_sampling import realism_scores, select_diverse
from scripts.evaluate_anime_research import manifold_metrics, screen_training_neighbours
from src.portrait_review import blind_pairs, draw_blind_grid
from scripts.repair_anime_eyes import detector_with_scores
from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from src.portrait_grid import labelled_rows
from src.evaluation import embed, inception_encoder, polynomial_mmd, unit
from src.face_balance import face_balance, fit_balance
from src.face_data import difference_hash


def screen_eye_mismatches(quartets, scores, vectors, baseline, readings, cutoff):
    """Replace flagged open-eyed frontal choices with close-scoring, diverse candidates."""
    selected = baseline.copy()
    eligible = readings.eligible.to_numpy()
    flagged = ((readings.chroma_gap > 20) | (readings.aperture_gap > .5)).to_numpy()
    for i, winner in enumerate(baseline):
        if not (eligible[winner] and flagged[winner]):
            continue
        candidates = quartets[i]
        candidates = candidates[eligible[candidates] & ~flagged[candidates] & (scores[candidates] >= .9 * scores[winner])]
        rest = vectors[np.delete(selected, i)]
        previous_count = (np.einsum("ij,j->i", rest, vectors[winner]) > cutoff).sum()
        similarities = np.einsum("ij,kj->ik", vectors[candidates], rest)
        allowed = (similarities > cutoff).sum(axis=1) <= previous_count
        candidates = candidates[allowed]
        if len(candidates):
            selected[i] = candidates[scores[candidates].argmax()]
    return selected


def compare_guide_pose(readings, baseline, screened, out):
    original = readings.iloc[baseline].reset_index(drop=True)
    selected = readings.iloc[screened].reset_index(drop=True)
    if not np.array_equal(original.requested_pose, selected.requested_pose):
        raise ValueError("the eye screen changed a requested pose")
    common = original.geometry_confident & selected.geometry_confident
    turned = original.requested_pose.abs() >= .2
    changed = baseline != screened
    rows = []
    for subset, mask in (("All matched", common), ("Turned guide", common & turned), ("Changed choice", common & changed)):
        for label, batch in (("Score with diversity", original), ("With eye-pair screen", selected)):
            rows.append({"subset": subset, "group": label, "n": int(mask.sum()),
                         "median_absolute_pose_error": batch.loc[mask, "requested_pose_error"].median(),
                         "turn_side_matches": int(((batch.loc[mask, "pose_proxy"] * batch.loc[mask, "requested_pose"]) > 0).sum())})
    pd.DataFrame(rows).to_csv(out / "pose-screen.csv", index=False)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals", type=Path, nargs="+", help="portraits.npz files from disjoint draws")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=70319)
    parser.add_argument("--array", choices=("repaired", "images"), default="repaired")
    parser.add_argument("--anatomy", action="store_true", help="test the conservative eye-pair screen")
    parser.add_argument("--group-by-guide", action="store_true", help="rank four portraits drawn from the same pose guide")
    parser.add_argument("--reviewed-exclusions", type=Path, help="exclude reviewed non-faces from the reference banks")
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    pools = []
    guide_paths = []
    guide_points = []
    for path in args.proposals:
        with np.load(path, allow_pickle=False) as batch:
            pools.append(batch[args.array])
            if args.group_by_guide:
                if "guide_paths" not in batch or batch["guide_paths"].shape != (len(pools[-1]),):
                    parser.error("each conditioned proposal needs its pose-guide path")
                if ("guide_points" not in batch or batch["guide_points"].shape != (len(pools[-1]), 28, 2)
                        or not np.isfinite(batch["guide_points"]).all()):
                    parser.error("each conditioned proposal needs 28 finite two-dimensional guide points")
                guide_paths.append(batch["guide_paths"])
                guide_points.append(batch["guide_points"])
    images = np.concatenate(pools)
    if images.ndim != 4 or images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8 or len(images) < 64:
        parser.error("supply at least 64 native 64 px RGB uint8 proposals")
    rng = np.random.default_rng(args.seed)
    count = len(images) // 4
    if args.group_by_guide:
        _, index, sizes = np.unique(np.concatenate(guide_paths), return_inverse=True, return_counts=True)
        if not np.all(sizes == 4):
            parser.error("each guide must have exactly four proposals")
        quartets = np.argsort(index, kind="stable").reshape(count, 4)[rng.permutation(count)]
        points = np.concatenate(guide_points)
        if not np.all(points[quartets] == points[quartets[:, :1]]):
            parser.error("the four proposals for a guide must share identical landmark coordinates")
    else:
        quartets = rng.permutation(len(images))[:count * 4].reshape(count, 4)
    exclusions = reviewed_exclusions(args.reviewed_exclusions)
    data = load(Path(__file__).resolve().parents[1], include_paths=True, exclude_paths=exclusions)
    train, val = (data[split][0].numpy() for split in ("train", "val"))
    train_ids = rng.choice(len(train), 512, replace=False)
    val_ids = rng.choice(len(val), count, replace=False)
    reference = val[val_ids]

    squeeze = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1, progress=False)
    ranker = nn.Sequential(squeeze.features, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten()).eval()
    bank = unit(embed(ranker, train[train_ids], "cpu", size=224))
    proposals = unit(embed(ranker, images, "cpu", size=224))
    scores = realism_scores(bank, proposals)
    cutoff = 1 - np.quantile(pdist(bank, metric="cosine"), .01)
    selected = {"Ordinary draw": quartets[:, 0],
                "Highest score": quartets[np.arange(count), scores[quartets].argmax(axis=1)],
                "Score with diversity": select_diverse(quartets, scores, proposals, cutoff)}
    args.out.mkdir(parents=True, exist_ok=False)
    if args.anatomy:
        estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
        calibration = fit_balance(data["train"][1]) if args.group_by_guide else None
        readings = eye_gaps(estimate, images, calibration)
        if args.group_by_guide:
            requested, _, _ = face_balance(torch.from_numpy(points))
            readings["requested_pose"] = requested.numpy()
            readings["requested_pose_error"] = (readings.pose_proxy - readings.requested_pose).abs()
        readings.to_csv(args.out / "proposal-eye-readings.csv", index=False)
        baseline = selected["Score with diversity"]
        adjusted = screen_eye_mismatches(quartets, scores, proposals, baseline, readings, cutoff)
        selected["With eye-pair screen"] = adjusted
        if args.group_by_guide:
            compare_guide_pose(readings, baseline, adjusted, args.out)
        pd.DataFrame([
            {"group": label, "close_ranker_pairs": int((pdist(proposals[ids], metric="cosine") < 1 - cutoff).sum())}
            for label, ids in (("Score with diversity", baseline), ("With eye-pair screen", adjusted))
        ]).to_csv(args.out / "ranker-repetition.csv", index=False)
        groups = {"Real validation": eye_gaps(estimate, reference),
                  **{label: readings.iloc[ids] for label, ids in selected.items()}}
        rows = []
        for label, stats in groups.items():
            eligible = stats.eligible
            colour = stats.chroma_gap > 20
            aperture = stats.aperture_gap > .5
            rows.append({"group": label, "n": len(stats), "eligible": int(eligible.sum()),
                         "large_colour_gap": int((eligible & colour).sum()),
                         "large_aperture_gap": int((eligible & aperture).sum()),
                         "either_flag": int((eligible & (colour | aperture)).sum())})
        pd.DataFrame(rows).to_csv(args.out / "anatomy.csv", index=False)
        changed = np.flatnonzero(adjusted != baseline)
        pd.DataFrame({"quartet": changed, "previous": baseline[changed], "replacement": adjusted[changed]}).to_csv(
            args.out / "changed.csv", index=False)
        panel_count = min(24, len(changed) // 4 * 4)
        if panel_count:
            chosen = rng.choice(changed, panel_count, replace=False)
            panel = args.out / "eye-screen"
            panel.mkdir()
            blind_pairs(images[baseline[chosen]], images[adjusted[chosen]], rng, panel, alternative="screened")
            pd.DataFrame({"pair": np.arange(1, panel_count + 1), "quartet": chosen}).to_csv(
                panel / "panel-quartets.csv", index=False)
        print(f"Eye screen changed {len(changed)} of {count} selections", flush=True)
    pd.DataFrame({"quartet": np.arange(count), **selected}).to_csv(args.out / "selection.csv", index=False)
    pd.DataFrame({"proposal": quartets.ravel(), "quartet": np.repeat(np.arange(count), 4),
                  "realism_score": scores[quartets.ravel()]}).to_csv(args.out / "proposal-scores.csv", index=False)
    samples = {name: images[indices] for name, indices in selected.items()}
    labelled_rows([(name, group[:8]) for name, group in samples.items()], args.out / "comparison.png")
    pd.DataFrame({"train_index": train_ids, "archive_path": data["train"][2][train_ids]}).to_csv(
        args.out / "ranking-reference.csv", index=False)
    pd.DataFrame({"validation_index": val_ids, "archive_path": data["val"][2][val_ids]}).to_csv(
        args.out / "validation-reference.csv", index=False)
    if count >= 64:
        first_quartets, second_quartets = rng.permutation(count)[:64].reshape(2, 32)
        if args.anatomy:
            first, second = "Score with diversity", "With eye-pair screen"
            first_column, second_column = "baseline_quartet", "screened_quartet"
        else:
            first, second = "Ordinary draw", "Score with diversity"
            first_column, second_column = "ordinary_quartet", "ranked_quartet"
        source_groups = {first: samples[first][first_quartets], second: samples[second][second_quartets]}
        source_out = args.out / "source-screen"
        source_out.mkdir()
        draw_blind_grid(source_out, reference[:32], source_groups, count=32, seed=args.seed + 1)
        pd.DataFrame({"validation_index": val_ids[:32], first_column: first_quartets,
                      second_column: second_quartets}).to_csv(source_out / "source-indices.csv", index=False)
    if not args.anatomy:
        for name in ("Highest score", "Score with diversity"):
            eligible = np.flatnonzero(selected[name] != selected["Ordinary draw"])
            panel_count = min(24, len(eligible) // 4 * 4)
            if panel_count:
                chosen = rng.choice(eligible, panel_count, replace=False)
                panel_out = args.out / name.lower().replace(" ", "-")
                panel_out.mkdir()
                blind_pairs(samples["Ordinary draw"][chosen], samples[name][chosen], rng, panel_out, alternative="selected")
                pd.DataFrame({"pair": np.arange(1, panel_count + 1), "quartet": chosen}).to_csv(
                    panel_out / "panel-quartets.csv", index=False)
    print(f"Ranked {len(images)} proposals in {count} quartets", flush=True)

    encoder = inception_encoder("cpu")
    validation = embed(encoder, reference, "cpu")
    all_features = embed(encoder, images, "cpu")
    rows = []
    groups = {"Real validation": reference, **samples}
    features = {"Real validation": validation, **{name: all_features[indices] for name, indices in selected.items()}}
    close_cutoff = np.quantile(pdist(validation, metric="cosine"), .01)
    i, j = np.triu_indices(count, k=1)
    for name, group in groups.items():
        feature = features[name]
        hashes = np.array([difference_hash(Image.fromarray(image)) for image in group], dtype=np.uint64)
        row = {"group": name, "n": count, "mean_cosine_distance": pdist(feature, metric="cosine").mean(),
               "close_feature_pairs": int((pdist(feature, metric="cosine") <= close_cutoff).sum()),
               "close_hash_pairs": int((np.bitwise_count(hashes[i] ^ hashes[j]) <= 3).sum())}
        if name in selected:
            row.update(mmd2=polynomial_mmd(validation, feature), mean_rank_score=scores[selected[name]].mean())
            row.update(zip(("precision", "recall", "density", "coverage"), manifold_metrics(validation, feature)))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "metrics.csv", index=False)
    screen_training_neighbours(args.out, train, groups)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
