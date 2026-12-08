"""Redraw the eyes (or other face regions) of generated portraits with the heatmap U-Net.

Pipeline: sample the 36k demo generator or load cached portraits -> read 28 landmarks with the
external HRNet -> pull the eye points towards the training shape distribution with a
PCA shape model (as in active shape models) -> mask both eyes and refill them with the
U-Net, conditioned on the corrected landmarks. Writes paired sheets, a blind review
grid with a closed key, feature metrics and landmark readings for the real, original
and repaired groups.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.evaluate_anime_research import manifold_metrics
from scripts.fit_anime_landmark_probe import load_aligned_splits
from scripts.run_anime_face_balance import EXCLUDED
from scripts.run_anime_unet_heatmaps import fill, load, sheet
from src.portrait_review import draw_blind_grid
from src.portrait_grid import to_uint8
from src.evaluation import embed, inception_encoder, score_embeddings
from src.stylegan import Generator, normal, uint8_images
from src.unet_heatmaps import (REGIONS, box_mask, eye_aperture, eye_colour_difference, heatmaps, load_unet,
                               match_colour)

EYES = REGIONS["both_eyes"]
LEFT, RIGHT = REGIONS["left_eye"], REGIONS["right_eye"]


def normalise(points):
    centre = points.mean(1, keepdim=True)
    scale = (points - centre).square().sum((1, 2), keepdim=True).div(points.shape[1]).sqrt().clamp_min(1.e-4)
    return (points - centre) / scale, centre, scale


class ShapeModel:
    """PCA on centred, scale-normalised training landmarks with clipped coefficients."""

    def __init__(self, points, variance=.98, clip=2.5):
        shapes, _, _ = normalise(points)
        flat = shapes.flatten(1)
        self.mean = flat.mean(0)
        _, s, v = torch.linalg.svd(flat - self.mean, full_matrices=False)
        spread = s.square() / (len(flat) - 1)
        keep = int((spread.cumsum(0) / spread.sum() < variance).sum()) + 1
        self.basis, self.std, self.clip = v[:keep], spread[:keep].sqrt(), clip

    def project(self, points):
        shapes, centre, scale = normalise(points)
        coefficients = (shapes.flatten(1) - self.mean) @ self.basis.T
        coefficients = torch.maximum(torch.minimum(coefficients, self.clip * self.std), -self.clip * self.std)
        rebuilt = (self.mean + coefficients @ self.basis).reshape(points.shape)
        return rebuilt * scale + centre


def readings(estimate, images, label):
    found, score = estimate(images)
    left, right = eye_aperture(found, LEFT), eye_aperture(found, RIGHT)
    asymmetry = (left.clamp_min(.02) / right.clamp_min(.02)).log().abs()
    colour = eye_colour_difference(images, found)
    return found, {
        "group": label,
        "median_eye_confidence": score[:, EYES].mean(1).median().item(),
        "share_low_confidence_eyes": (score[:, EYES].mean(1) < .5).float().mean().item(),
        "median_eye_asymmetry": asymmetry.median().item(),
        "share_eye_asymmetry_above_0.5": (asymmetry > .5).float().mean().item(),
        "median_eye_colour_difference": colour.median().item(),
        "share_eye_colour_difference_above_20": (colour > 20).float().mean().item(),
    }


def detector_with_scores(deps, weights):
    import sys
    sys.path.insert(0, str(deps))
    from anime_face_detector._landmark import load_landmark_model
    model = load_landmark_model(weights)
    box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)

    def estimate(images):
        found = np.stack([model.detect(image[:, :, ::-1].copy(), box)[0] for image in images])
        return torch.from_numpy(found[:, :, :2] / 32 - 1).float(), torch.from_numpy(found[:, :, 2]).float()
    return estimate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unet", type=Path, required=True, help="heatmap-arm weights")
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--generator", type=Path, default=Path("models/native64_selected.pt"))
    source.add_argument("--portraits", type=Path, help="NPZ with a uint8 images array from the diffusion evaluator")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--latent-seed", type=int, default=90101)
    parser.add_argument("--no-shape-model", action="store_true", help="refill at the detected landmarks")
    parser.add_argument("--match-colour", action="store_true",
                        help="move the chroma of each refilled eye to that of the other eye")
    parser.add_argument("--blotch-quantile", type=float, default=.995,
                        help="share of real skin pixels left untouched by the blotch pass")
    parser.add_argument("--passes", default="left_eye,right_eye",
                        help="comma-separated regions refilled in order, e.g. inner_face,left_eye,right_eye")
    parser.add_argument("--detector-deps", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/deps"))
    parser.add_argument("--detector-weights", type=Path,
                        default=Path("outputs/resolution64/study/landmark-detector-external/model.safetensors"))
    args = parser.parse_args()
    if args.count < 72:
        parser.error("the three independent blind groups require --count of at least 72")
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=False)

    source_label = "Demo 36k"
    if args.portraits:
        with np.load(args.portraits, allow_pickle=False) as data:
            original = data["images"][:args.count]
        if original.shape != (args.count, 64, 64, 3) or original.dtype != np.uint8:
            parser.error("the NPZ must supply at least --count 64 px RGB uint8 portraits")
        source_label = "Cached portraits"
    else:
        state = torch.load(args.generator, map_location="cpu", weights_only=True)
        generator = Generator(resolution=64, kind=state["generator_kind"]).eval()
        generator.load_state_dict(state["ema"])
        latent = normal((args.count, 64), args.latent_seed, "cpu")
        original = np.concatenate([uint8_images(generator(z)) for z in latent.split(32)])

    manifest_path = root / "data/prepared/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    train_points, keep = load_aligned_splits(root / "data/raw/anime-faces-v1.zip",
                                             root / "data/prepared64/landmarks-source.npz", manifest_path)["train"]
    excluded = manifest.loc[manifest.split == "train", "path"].isin(EXCLUDED).to_numpy()
    shape_model = ShapeModel(torch.from_numpy(train_points[keep & ~excluded]))

    estimate = detector_with_scores(args.detector_deps, args.detector_weights)
    found, before = readings(estimate, original, source_label)
    val_images, _ = load(root)["val"]
    order = np.random.default_rng(args.latent_seed + 1).permutation(len(val_images))
    # disjoint real sets: one for the feature metrics, one to calibrate the blotch threshold
    reference = val_images.numpy()[order[:args.count]]
    calibration = val_images.numpy()[order[args.count:2 * args.count]]
    _, real = readings(estimate, reference, "Real screened validation")

    # the default repairs one eye at a time, so the visible eye carries the iris colour into the fill;
    # "face_skin" repaints the inner face around both eyes; "blotches" repaints only the parts of it
    # that the U-Net reconstructs very differently, with a threshold calibrated on real portraits
    names = args.passes.split(",")
    regions = [REGIONS["inner_face"] if name in ("face_skin", "blotches") else REGIONS[name] for name in names]
    touched = sorted({i for region in regions for i in region})
    unet = load_unet(args.unet)

    def corrected(points):
        target = points.clone()
        if not args.no_shape_model:
            target[:, touched] = shape_model.project(points)[:, touched]
        return target

    def region_mask(points, target, region, pad=3.):
        return box_mask(torch.cat((points[:, region], target[:, region]), dim=1), pad)

    def skin_mask(points, target):
        return (region_mask(points, target, REGIONS["inner_face"])
                * (1 - region_mask(points, target, LEFT, 2.)) * (1 - region_mask(points, target, RIGHT, 2.)))

    def anomaly(images, points, target):
        skin = skin_mask(points, target)
        repaint = fill(unet, torch.from_numpy(images), skin, heatmaps(target), "cpu", "heatmap")
        difference = (repaint - torch.from_numpy(images).permute(0, 3, 1, 2).float().div(127.5).sub(1)).abs()
        return F.avg_pool2d(difference.mean(1, keepdim=True), 5, stride=1, padding=2) * skin, skin

    target = corrected(found)
    maps = heatmaps(target)
    blotch_rows = []
    if "blotches" in names:
        calibration_points, _ = estimate(calibration)
        score, skin = anomaly(calibration, calibration_points, corrected(calibration_points))
        threshold = score[skin.bool()].quantile(args.blotch_quantile).item()
        for label, images, points in (("Real calibration", calibration, calibration_points),
                                      ("Real screened validation", reference, estimate(reference)[0]),
                                      (source_label, original, found)):
            flagged = anomaly(images, points, corrected(points))[0] > threshold
            blotch_rows.append({"group": label, "threshold": threshold,
                                "share_with_blotch": flagged.flatten(1).any(1).float().mean().item(),
                                "mean_flagged_pixels": flagged.flatten(1).sum(1).float().mean().item()})
        pd.DataFrame(blotch_rows).to_csv(args.out / "blotches.csv", index=False)
        print(pd.DataFrame(blotch_rows).round(4).to_string(index=False), flush=True)

    repaired = original
    for name, region in zip(names, regions):
        if name == "blotches":
            score, _ = anomaly(repaired, found, target)
            mask = F.max_pool2d((score > threshold).float(), 5, stride=1, padding=2)
        else:
            mask = region_mask(found, target, region)
            if name == "face_skin":
                mask = skin_mask(found, target)
        repaired = to_uint8(fill(unet, torch.from_numpy(repaired), mask, maps, "cpu", "heatmap"))
        if args.match_colour and name in ("left_eye", "right_eye"):
            other = RIGHT if name == "left_eye" else LEFT
            repaired = match_colour(repaired, mask, region_mask(found, target, other))
    _, after = readings(estimate, repaired, "Repaired")
    pd.DataFrame([real, before, after]).to_csv(args.out / "landmarks.csv", index=False)

    network = inception_encoder("cpu")
    groups = {"Real screened validation": reference, source_label: original, "Repaired": repaired}
    features = {name: embed(network, group, "cpu") for name, group in groups.items()}
    scores, _ = score_embeddings({"test": features["Real screened validation"],
                                  source_label: features[source_label], "Repaired": features["Repaired"]})
    scores[["precision", "recall", "density", "coverage"]] = [
        manifold_metrics(features["Real screened validation"], features[name]) for name in scores.setting]
    scores.to_csv(args.out / "feature-metrics.csv", index=False)

    np.savez_compressed(args.out / "portraits.npz", original=original, repaired=repaired,
                        detected=found.numpy(), target=target.numpy())
    k = 12
    sheet([original[:k], repaired[:k], original[k:2 * k], repaired[k:2 * k]], args.out / "paired.png")
    draw_blind_grid(args.out, reference, {source_label: original, "Repaired": repaired}, count=24,
                    seed=args.latent_seed + 2, distinct=True)
    print(pd.DataFrame([real, before, after]).round(3).to_string(index=False))
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
