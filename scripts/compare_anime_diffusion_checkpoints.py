"""Review paired diffusion samples across checkpoints, noise settings or landmark conditioning."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from torch.nn import functional as F

from scripts.audit_anime_diffusion_eyes import measure
from scripts.evaluate_anime_research import manifold_metrics, review_repetition, screen_training_neighbours
from src.portrait_review import blind_pairs, draw_blind_grid
from scripts.repair_anime_eyes import LEFT, RIGHT, detector_with_scores
from scripts.run_anime_unet_heatmaps import load
from src.portrait_grid import labelled_rows
from src.evaluation import embed, inception_encoder, polynomial_mmd
from src.face_balance import face_balance, fit_balance
from src.landmarks import LandmarkProbe
from src.unet_heatmaps import eye_aperture


def feature_review(out, reference, training, generated):
    encoder = inception_encoder("cpu")
    groups = {"Real validation": reference, **generated}
    embeddings = {label: embed(encoder, images, "cpu") for label, images in groups.items()}
    target = embeddings["Real validation"]
    rows = []
    for label in generated:
        values = embeddings[label]
        precision, recall, density, coverage = manifold_metrics(target, values)
        rows.append({"group": label, "n": len(values), "mmd2": polynomial_mmd(target, values),
                     "precision": precision, "recall": recall, "density": density, "coverage": coverage})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "features.csv", index=False)
    review_repetition(out, reference, generated, embeddings)
    screen_training_neighbours(out, training, groups)
    print(summary.round(4).to_string(index=False), flush=True)


def paired_eye_review(earlier, later):
    """Count threshold crossings among inputs that pass both eye gates."""
    common = earlier.eligible & later.eligible
    rows = []
    for name, values, limit in (("Iris chroma", "chroma_gap", 20), ("Eye aperture", "aperture_gap", .5)):
        before = (earlier.loc[common, values] > limit).to_numpy()
        after = (later.loc[common, values] > limit).to_numpy()
        fewer = int((before & ~after).sum())
        more = int((~before & after).sum())
        rows.append({"measure": name, "jointly_eligible": int(common.sum()),
                     "earlier_flagged": int(before.sum()), "later_flagged": int(after.sum()),
                     "crossed_below_threshold": fewer, "crossed_above_threshold": more,
                     "two_sided_exact_p": binomtest(fewer, fewer + more).pvalue if fewer + more else 1.})
    return pd.DataFrame(rows)


def layout_error(points, confidence, calibration):
    yaw, residual, valid = face_balance(points)
    pose_bin = (yaw[:, None] >= calibration["edges"]).sum(1)
    error = (residual - calibration["baseline"][pose_bin]).abs().mean(1)
    return yaw, valid & (confidence.mean(1) >= .5), error


def pose_summary(yaw, visible, error):
    result = {}
    for label, subset in (("near_frontal", yaw.abs() <= .2), ("other_angles", yaw.abs() > .2)):
        mask = visible & subset
        result[f"{label}_landmarks"] = int(mask.sum())
        result[f"{label}_shape_error_median"] = error[mask].median().item() if mask.any() else float("nan")
    return result


def lowpass_images(images):
    source = torch.from_numpy(images).permute(0, 3, 1, 2).float()
    small = F.avg_pool2d(source, 2)
    restored = F.interpolate(small, size=(64, 64), mode="bilinear", align_corners=False)
    return restored.round().byte().permute(0, 2, 3, 1).numpy()


def guide_accuracy(target, prediction):
    requested, _, valid_target = face_balance(target)
    common = valid_target & torch.stack([visible for _, _, visible in prediction.values()]).all(dim=0)
    rows = []
    for subset, mask in (("All matched", common), ("Turned guide", common & requested.abs().ge(.2))):
        for label, (points, measured, _) in prediction.items():
            point_error = (points[mask] - target[mask]).norm(dim=-1).mean(1) * 32
            pose_error = (measured[mask] - requested[mask]).abs()
            rows.append({"subset": subset, "group": label, "n": int(mask.sum()),
                         "median_point_error_px": pd.Series(point_error.numpy()).median(),
                         "median_absolute_pose_error": pd.Series(pose_error.numpy()).median(),
                         "turn_side_matches": int((measured[mask] * requested[mask] > 0).sum())})
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=127032)
    parser.add_argument("--exclude-reference", action="append", default=[], metavar="ARCHIVE_PATH",
                        help="exclude a visually verified non-face from this reference draw")
    parser.add_argument("--features", action="store_true", help="add feature, repetition and training-neighbour checks")
    parser.add_argument("--lowpass-layout", action="store_true", help="measure pose geometry after the same low pass on every group")
    parser.add_argument("--secondary-probe", type=Path, help="repeat the geometry check with a separately trained landmark probe")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-churn", action="store_true", help="compare a fixed EMA with and without sampling noise")
    comparison.add_argument("--compare-autoguidance", action="store_true", help="compare an unconditional EMA with and without guidance")
    comparison.add_argument("--compare-guidance-rescale", action="store_true",
                            help="compare the same unconditional autoguidance with and without RGB prediction rescaling")
    comparison.add_argument("--compare-perturbed-attention", action="store_true", help="compare one EMA with and without attention guidance")
    comparison.add_argument("--compare-smoothed-attention", action="store_true", help="compare one EMA with and without smoothed query guidance")
    comparison.add_argument("--compare-flip-average", action="store_true", help="compare one EMA with and without horizontal flip averaging")
    comparison.add_argument("--compare-landmark-adapter", action="store_true", help="compare a fixed EMA with its landmark adapter")
    comparison.add_argument("--compare-landmark-refresh", action="store_true", help="compare a transported adapter with a refit on the same base")
    comparison.add_argument("--compare-landmark-interval", action="store_true", help="compare pose guidance cutoffs with fixed guides and weights")
    comparison.add_argument("--compare-landmark-pool", action="store_true", help="compare full and pooled pose residuals")
    comparison.add_argument("--compare-landmark-strength", action="store_true", help="compare pose guide strengths with fixed guides and weights")
    comparison.add_argument("--compare-landmark-autoguidance", action="store_true",
                            help="compare pose-guided draws with and without same-pose EMA autoguidance")
    comparison.add_argument("--compare-contour-loss", action="store_true", help="compare two matched denoising continuations")
    comparison.add_argument("--compare-signed-edge-loss", action="store_true", help="compare ordinary and signed-edge continuations")
    comparison.add_argument("--compare-p2-loss", action="store_true", help="compare ordinary and P2-weighted training")
    comparison.add_argument("--compare-wavelet-loss", action="store_true", help="compare a uniform and Haar detail continuation")
    comparison.add_argument("--compare-geometry-loss", action="store_true", help="compare a uniform and landmark-feature continuation")
    comparison.add_argument("--compare-perceptual-loss", action="store_true", help="compare a uniform and frozen-feature continuation")
    comparison.add_argument("--compare-adversarial-loss", action="store_true", help="compare a uniform and critic-guided continuation")
    comparison.add_argument("--compare-attention32", action="store_true", help="compare matched continuations with and without the 32 px decoder block")
    comparison.add_argument("--compare-bottleneck", action="store_true", help="compare matched continuations at two bottleneck depths")
    comparison.add_argument("--compare-continuation", action="store_true", help="compare an unconditional EMA with a run started from it")
    comparison.add_argument("--compare-synthetic-mix", action="store_true", help="compare matched real-only and mixed-data continuations")
    comparison.add_argument("--compare-synthetic-noise-routing", action="store_true",
                            help="compare the same synthetic mixture with and without noisiest-slot routing")
    comparison.add_argument("--compare-ema-blend", action="store_true", help="compare a saved EMA with a weight blend that includes it")
    parser.add_argument("--pair-offset", type=int, default=0, help="start the visual pair panel at this sample index")
    parser.add_argument("--source-both", action="store_true", help="blindly mix both generated arms and real drawings")
    parser.add_argument("--source-disjoint", action="store_true", help="reserve both source groups outside the visual pairs")
    parser.add_argument("--detector", type=Path, default=Path("outputs/resolution64/study/landmark-detector-external"))
    args = parser.parse_args()
    loss_variants = ("contour", "geometry", "adversarial", "perceptual", "wavelet", "signed_edge")
    loss_variant = "p2" if args.compare_p2_loss else next(
        (name for name in loss_variants if getattr(args, f"compare_{name}_loss")), None)
    torch.set_num_threads(3)
    target = None
    with np.load(args.earlier, allow_pickle=False) as first, np.load(args.later, allow_pickle=False) as second:
        earlier, later = first["images"], second["images"]
        steps = [int(archive["checkpoint_step"]) for archive in (first, second)]
        if any(int(first[key]) != int(second[key]) for key in ("seed", "heun_steps")):
            parser.error("supply samples with the same seed and solver steps")
        if (not args.compare_landmark_autoguidance
                and bool(first.get("guide_with_landmarks", False)) != bool(second.get("guide_with_landmarks", False))):
            parser.error("keep the conditioning of the comparison denoiser fixed")
        flips = tuple(bool(archive.get("flip_average", False)) for archive in (first, second))
        if not args.compare_flip_average and flips[0] != flips[1]:
            parser.error("keep flip averaging fixed or select --compare-flip-average")
        pools = tuple(int(archive.get("landmark_pool", 1)) for archive in (first, second))
        if not (args.compare_landmark_pool or args.compare_landmark_adapter) and pools[0] != pools[1]:
            parser.error("keep residual pooling fixed or select --compare-landmark-pool")
        depths = tuple(int(archive.get("bottleneck_blocks", 0)) for archive in (first, second))
        if not args.compare_bottleneck and depths[0] != depths[1]:
            parser.error("keep bottleneck depth fixed or select --compare-bottleneck")
        if not args.compare_p2_loss and float(first.get("p2_gamma", 0.)) != float(second.get("p2_gamma", 0.)):
            parser.error("keep P2 priority fixed or select --compare-p2-loss")
        rescales = tuple(float(archive.get("guidance_rescale", 0.)) for archive in (first, second))
        if not args.compare_guidance_rescale and rescales[0] != rescales[1]:
            parser.error("keep guidance rescaling fixed or select --compare-guidance-rescale")
        if args.compare_guidance_rescale:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed")
            if (steps[0] != steps[1] or not 0 < int(first["guide_step"]) < steps[0]
                    or not float(first["guidance"]) > 1. or rescales[0] != 0. or not 0 < rescales[1] <= 1.
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in a or bool(a.get("perturbed_attention", False))
                           or bool(a.get("smoothed_attention", False)) for a in (first, second))):
                parser.error("supply the same unconditional autoguidance with rescaling only in the second batch")
            weight = float(first["guidance"])
            labels = [f"Autoguidance w={weight:g}", f"Rescaled guide φ={rescales[1]:g}"]
            variant = "rescaled"
        elif args.compare_churn:
            if (steps[0] != steps[1] or float(first.get("churn", 0.)) != 0.
                    or float(second.get("churn", 0.)) <= 0.
                    or any(not np.array_equal(first[key], second[key])
                           for key in ("guide_step", "guidance", "guidance_interval"))):
                parser.error("supply the same checkpoint and guidance, adding churn only in the second batch")
            labels = ["Deterministic Heun", "Heun with churn"]
            variant = "churn"
        elif args.compare_autoguidance or args.compare_perturbed_attention or args.compare_smoothed_attention:
            settings = ("churn", "churn_interval", "churn_seed")
            guide_step = int(second["guide_step"])
            perturbed = bool(second.get("perturbed_attention", False))
            smoothed = bool(second.get("smoothed_attention", False))
            valid_guide = guide_step == steps[1] if perturbed or smoothed else 0 < guide_step < steps[1]
            if (steps[0] != steps[1] or float(first["guidance"]) != 1.
                    or perturbed != args.compare_perturbed_attention or smoothed != args.compare_smoothed_attention
                    or not valid_guide or not float(second["guidance"]) > 1.
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("supply one unconditional EMA with an unguided draw and the chosen guidance method")
            weight = float(second["guidance"])
            site = str(second.get("attention_site", "bottleneck"))
            label = f"PAG {site} s={weight - 1:g}" if perturbed else f"Autoguidance w={weight:g}"
            variant = "perturbed" if perturbed else "autoguidance"
            if smoothed:
                blur = float(second.get("query_blur", 0.))
                if site not in ("bottleneck", "decoder") or not blur > 0:
                    parser.error("the smoothed-attention draw needs a valid attention site and query width")
                label, variant = f"SEG {site} blur={blur:g}", "smoothed"
            labels = ["Ordinary Heun", label]
        elif args.compare_flip_average:
            settings = ("guide_step", "guidance", "churn", "churn_interval", "churn_seed")
            if (steps[0] != steps[1] or flips != (False, True) or float(first["guidance"]) != 1.
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("supply one unconditional EMA sampled with and without flip averaging")
            labels = ["Ordinary Heun", "Flip-averaged EDM"]
            variant = "flip"
        elif (args.compare_landmark_adapter or args.compare_landmark_interval or args.compare_landmark_strength
              or args.compare_landmark_pool or args.compare_landmark_autoguidance or args.compare_landmark_refresh):
            settings = ("churn", "churn_interval", "churn_seed")
            if not args.compare_landmark_autoguidance:
                settings += ("guide_step", "guidance", "guidance_interval")
            if steps[0] != steps[1] or any(not np.array_equal(first[key], second[key]) for key in settings):
                parser.error("keep the base checkpoint and solver settings fixed for landmark comparisons")
            if args.compare_landmark_adapter:
                if "training_guides_seed" in first or "training_guides_seed" not in second:
                    parser.error("supply a base EMA and its continuation sampled with training guides")
                guided_label = "Landmark adapter" if pools[1] == 1 else f"Pooled guide ({pools[1]} px)"
                labels = ["Original EMA", guided_label]
                variant = "landmarks"
            else:
                fixed = ("training_guides_seed", "guide_paths", "guide_points")
                if any(key not in first or key not in second or not np.array_equal(first[key], second[key])
                       for key in fixed):
                    parser.error("supply the same pose guides")
                origins = tuple(int(archive.get("adapter_origin_step", step)) for archive, step in zip((first, second), steps))
                updates = tuple(int(archive.get("adapter_steps", -1)) for archive in (first, second))
                if min(updates) < 1 or (not args.compare_landmark_refresh
                                       and (origins[0] != origins[1] or updates[0] != updates[1])):
                    parser.error("supply the same guided checkpoint")
                low, high = (float(archive.get("landmark_min_sigma", 0.)) for archive in (first, second))
                w1, w2 = (float(archive.get("landmark_strength", 1.)) for archive in (first, second))
                if args.compare_landmark_refresh:
                    if (low != high or w1 != w2 or not 0 < origins[0] < origins[1] == steps[1]
                            or int(second.get("adapter_source_step", -1)) != origins[0]
                            or int(second.get("adapter_source_updates", -1)) != updates[0]):
                        parser.error("supply a transported adapter and its refit with fixed landmark settings")
                    labels = ["Transported adapter", "Refitted adapter"]
                    variant = "refit"
                elif args.compare_landmark_interval:
                    if not low < high or w1 != w2:
                        parser.error("increase the noise cutoff with fixed landmark strength")
                    labels = [f"Guide at sigma >= {limit:g}" for limit in (low, high)]
                    variant = "early"
                elif args.compare_landmark_pool:
                    if low != high or w1 != w2 or pools[0] != 1 or pools[1] not in (2, 4, 8):
                        parser.error("pool only the second residual with fixed landmark cutoff and strength")
                    labels = ["Full guide", f"Pooled guide ({pools[1]} px)"]
                    variant = "pool"
                elif args.compare_landmark_autoguidance:
                    if (low != high or w1 != w2 or float(first["guidance"]) != 1.
                            or not 0 < int(second["guide_step"]) < steps[1] or not float(second["guidance"]) > 1.
                            or not bool(second.get("guide_with_landmarks", False))):
                        parser.error("add an earlier EMA with the same pose inputs to the second sample batch")
                    labels = ["Landmark adapter", "Same-pose autoguidance"]
                    variant = "pose-autoguidance"
                else:
                    if low != high or w1 == w2:
                        parser.error("change landmark strength with a fixed noise cutoff")
                    labels = [f"Landmark strength {weight:g}" for weight in (w1, w2)]
                    variant = "strength"
            if "guide_points" not in second or second["guide_points"].shape != (len(later), 28, 2):
                parser.error("the second batch must store 28 two-dimensional points per guide")
            target = torch.from_numpy(second["guide_points"])
        elif loss_variant:
            variant = loss_variant
            weight = "p2_gamma" if args.compare_p2_loss else f"{variant}_weight"
            other_weights = {f"{name}_weight" for name in (*loss_variants, "face")} - {weight}
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed", "training_parent_step")
            if args.compare_p2_loss:
                settings += ("training_setup", "synthetic_per_batch", "synthetic_hash", "synthetic_high_noise")
            if (steps[0] != steps[1] or any(key not in first or key not in second or not np.array_equal(first[key], second[key])
                                            for key in settings)
                    or int(first["training_parent_step"]) <= 0 or float(first.get(weight, 0.)) != 0.
                    or float(second.get(weight, 0.)) <= 0.
                    or any(float(first.get(key, 0.)) != float(second.get(key, 0.)) for key in other_weights)
                    or bool(first.get("attention32", False)) != bool(second.get("attention32", False))
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error(f"supply the uniform and {variant} continuations with the same parent and sampling settings")
            method = "P2" if args.compare_p2_loss else variant.replace("_", " ").capitalize()
            labels = ["Uniform continuation", f"{method} continuation"]
        elif args.compare_attention32:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed",
                        "training_parent_step", "contour_weight")
            if (steps[0] != steps[1] or int(first.get("training_parent_step", -1)) < 1
                    or bool(first.get("attention32", False)) or not bool(second.get("attention32", False))
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("supply matched unconditional continuations with the 32 px block enabled in the second batch")
            labels = ["Ordinary decoder", "32 px decoder attention"]
            variant = "attention32"
        elif args.compare_bottleneck:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed",
                        "training_parent_step", "training_setup", "attention32", "flip_average", "synthetic_per_batch",
                        "synthetic_hash", "synthetic_high_noise",
                        *(f"{name}_weight" for name in (*loss_variants, "face")))
            if (steps[0] != steps[1] or int(first.get("training_parent_step", -1)) < 1 or depths[0] >= depths[1]
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("increase only bottleneck depth in matched unconditional continuations")
            labels = [f"Extra 8 px blocks: {depth}" for depth in depths]
            variant = "bottleneck"
        elif args.compare_synthetic_mix or args.compare_synthetic_noise_routing:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed",
                        "training_parent_step", "training_setup", "attention32", "flip_average",
                        *(f"{name}_weight" for name in (*loss_variants, "face")))
            first_count = int(first.get("synthetic_per_batch", -1))
            second_count = int(second.get("synthetic_per_batch", 0))
            if (steps[0] != steps[1] or int(first.get("training_parent_step", -1)) < 1
                    or second_count < 1 or not str(second.get("synthetic_hash", ""))
                    or any(key not in first or key not in second or not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("supply two matched unconditional continuations")
            high_noise = bool(second.get("synthetic_high_noise", False))
            if args.compare_synthetic_noise_routing:
                if (first_count != second_count or not np.array_equal(first.get("synthetic_hash"), second["synthetic_hash"])
                        or bool(first.get("synthetic_high_noise", False)) or not high_noise):
                    parser.error("use the same synthetic pool and replacement count with noise routing only in the second")
                labels = ["Fixed-slot mixture", "Noisiest-slot mixture"]
                variant = "noise-routing"
            else:
                if first_count != 0:
                    parser.error("the first checkpoint must use only real training data")
                labels = ["Real-only continuation", "Noisiest-slot mixture" if high_noise else "Mixed-data continuation"]
                variant = "synthetic-mix"
        elif args.compare_continuation:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed")
            if (int(first.get("training_parent_step", -1)) != -1
                    or int(second.get("training_parent_step", -1)) != steps[0] or steps[1] < 1
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("supply an unconditional EMA and its continuation with the same sampling settings")
            labels = [f"{steps[0]:,} updates", f"{steps[0]:,} + {steps[1]:,} updates"]
            variant = "continuation"
        elif args.compare_ema_blend:
            settings = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed")
            kind = str(second.get("blend_kind", ""))
            blend_steps = second.get("blend_steps", np.array([]))
            if ("blend_kind" in first or kind not in ("live", "snapshots")
                    or blend_steps.ndim != 1 or len(blend_steps) < 2
                    or steps[0] not in blend_steps or steps[1] != max(blend_steps)
                    or any(not np.array_equal(first[key], second[key]) for key in settings)
                    or any("training_guides_seed" in archive for archive in (first, second))):
                parser.error("use one original EMA and a blend that includes it, with identical sampling settings")
            labels = [f"{steps[0]:,} EMA", "EMA plus live weights" if kind == "live" else "EMA snapshot blend"]
            variant = "blend"
        else:
            if steps[0] >= steps[1]:
                parser.error("supply increasing checkpoints")
            labels = [f"{step:,} updates" for step in steps]
            variant = "later"
            if "training_guides_seed" in first or "training_guides_seed" in second:
                fixed = ("guide_step", "guidance", "guidance_interval", "churn", "churn_interval", "churn_seed",
                         "training_guides_seed", "adapter_steps", "guide_paths", "guide_points")
                if (any(key not in first or key not in second or not np.array_equal(first[key], second[key])
                        for key in fixed)
                        or float(first.get("landmark_min_sigma", 0.)) != float(second.get("landmark_min_sigma", 0.))
                        or float(first.get("landmark_strength", 1.)) != float(second.get("landmark_strength", 1.))
                        or int(first.get("adapter_origin_step", steps[0])) != int(second.get("adapter_origin_step", steps[1]))):
                    parser.error("keep the adapter, guide points and solver settings fixed across base checkpoints")
                if second["guide_points"].shape != (len(later), 28, 2):
                    parser.error("supply 28 two-dimensional points per guide")
                target = torch.from_numpy(second["guide_points"])
    if earlier.shape != later.shape or len(earlier) < 56 or any(
        images.shape[1:] != (64, 64, 3) or images.dtype != np.uint8 for images in (earlier, later)
    ):
        parser.error("supply two equal sets of at least 56 RGB uint8 portraits at 64 px")
    if not 0 <= args.pair_offset <= len(earlier) - 24:
        parser.error("the visual panel needs 24 consecutive samples from the selected offset")
    if args.source_disjoint and not args.source_both:
        parser.error("--source-disjoint requires --source-both")
    if args.source_both and not args.source_disjoint and len(earlier) < 64:
        parser.error("the three-way source panel needs at least 64 samples to use disjoint inputs")

    data = load(Path(__file__).resolve().parents[1], include_paths=True)
    validation, _, paths = data["val"]
    if set(args.exclude_reference) - set(paths):
        parser.error("each excluded path must identify an image in the screened validation split")
    order = np.random.default_rng(args.seed).permutation(len(validation))
    order = order[~np.isin(paths[order], args.exclude_reference)]
    if len(earlier) > len(order):
        parser.error("the sample count exceeds the size of the validation split")
    order = order[:len(earlier)]
    real = validation[order].numpy()
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"validation_index": order, "archive_path": paths[order]}).to_csv(
        args.out / "reference-indices.csv", index=False)
    source_out = args.out / "source"
    source_out.mkdir()
    labelled_rows([("Real validation", real[:8]), (labels[0], earlier[:8]), (labels[1], later[:8])],
                  args.out / "comparison.png")
    paired = slice(args.pair_offset, args.pair_offset + 24)
    blind_pairs(earlier[paired], later[paired], np.random.default_rng(args.seed + 1), args.out, alternative=variant)
    if args.source_both:
        source_ids = np.arange(64)
        if args.source_disjoint:
            source_ids = np.setdiff1d(np.arange(len(earlier)), np.arange(paired.start, paired.stop))[:64]
        count = len(source_ids) // 8 * 4
        before, after = np.split(source_ids[:2 * count], 2)
        draw_blind_grid(source_out, real[:count], {"earlier": earlier[before], variant: later[after]},
                        count=count, seed=args.seed + 2)
        pd.DataFrame({"validation_index": order[:count], "earlier_sample_index": before,
                      "later_sample_index": after}).to_csv(source_out / "source-indices.csv", index=False)
    else:
        draw_blind_grid(source_out, real[24:56], {variant: later[24:56]}, count=32, seed=args.seed + 2)
        pd.DataFrame({"source_index": np.arange(24, 56), "validation_index": order[24:56]}).to_csv(
            source_out / "validation-indices.csv", index=False)
    if args.exclude_reference:
        pd.DataFrame({"path": args.exclude_reference}).to_csv(args.out / "excluded-references.csv", index=False)

    calibration = fit_balance(data["train"][1])
    estimate = detector_with_scores(args.detector / "deps", args.detector / "model.safetensors")
    probe = None
    if args.secondary_probe is not None:
        probe = LandmarkProbe().eval()
        probe.load_state_dict(torch.load(args.secondary_probe, map_location="cpu", weights_only=True))
    rows, lowpass_rows, probe_rows = [], [], []
    readings = {}
    predictions = {}
    for label, images in zip(("Real validation", *labels), (real, earlier, later)):
        points, confidence = estimate(images)
        eyes = measure(images, points, confidence)
        left = eye_aperture(points, LEFT).clamp_min(.02)
        right = eye_aperture(points, RIGHT).clamp_min(.02)
        aperture_gap = (left / right).log().abs()
        readings[label] = eyes.assign(aperture_gap=aperture_gap.numpy())
        yaw, visible, error = layout_error(points, confidence, calibration)
        if target is not None and label in labels:
            predictions[label] = (points, yaw, visible)
        row = {"group": label, "n": len(images), "open_near_frontal_eyes": int(eyes.eligible.sum()),
               "eye_colour_gap_over_20": int((eyes.eligible & (eyes.chroma_gap > 20)).sum()),
               "eye_aperture_log_gap_over_0_5": int((eyes.eligible & (aperture_gap.numpy() > .5)).sum())}
        rows.append({**row, **pose_summary(yaw, visible, error)})
        if args.lowpass_layout:
            blurred_points, blurred_confidence = estimate(lowpass_images(images))
            values = layout_error(blurred_points, blurred_confidence, calibration)
            lowpass_rows.append({"group": label, "n": len(images), **pose_summary(*values)})
        if probe is not None:
            pixels = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(127.5).sub(1)
            probe_points = torch.cat([probe(part) for part in pixels.split(32)])
            values = layout_error(probe_points, torch.ones_like(probe_points[:, :, 0]), calibration)
            probe_rows.append({"group": label, "n": len(images), **pose_summary(*values)})
    pd.DataFrame(rows).to_csv(args.out / "anatomy.csv", index=False)
    if lowpass_rows:
        pd.DataFrame(lowpass_rows).to_csv(args.out / "lowpass-anatomy.csv", index=False)
    if probe_rows:
        pd.DataFrame(probe_rows).to_csv(args.out / "probe-anatomy.csv", index=False)
    paired_eye_review(*(readings[label] for label in labels)).to_csv(args.out / "eye-crossings.csv", index=False)
    if target is not None:
        guide_accuracy(target, predictions).to_csv(args.out / "guide-accuracy.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    if args.features:
        feature_review(args.out, real, data["train"][0].numpy(), dict(zip(labels, (earlier, later))))


if __name__ == "__main__":
    main()
