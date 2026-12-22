"""Audit frozen eye scores with balanced interventions and portrait-level resampling."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from anime_faces.data.lfpw import grayscale_hash, lfpw_test
from anime_faces.data.landmark_dataset import load, pixels, reviewed_exclusions
from anime_faces.evaluation.eye_judge import EYE_REGIONS, EyeJudge, crop_eye_centres, lid_warp, open_frontal, standardize_crops

from anime_faces.paths import ARTIFACT_ROOT


SEED = 294033
COFW_MD5 = "e092eeab9d0790674f86047880410e5a"
COFW_TEST_SHA256 = "9410054dde963d3cdcf282e8c81cbe824c93afa4511372fd463a3b1232a2fcc8"
# outer corner, inner corner, upper lid, lower lid in the original COFW order
COFW_EYES = np.array([[8, 10, 12, 13], [9, 11, 14, 15]])
COFW_NOSE = 20


def anime_images(root, ledger):
    images, points = load(root, exclude_paths=reviewed_exclusions(ledger), splits=("test",))["test"]
    eligible = open_frontal(points).nonzero().flatten()
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(SEED))
    chosen = eligible[order[:512]]
    image = pixels(images[chosen], "cpu")
    gray = (image * image.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    centres = torch.stack([points[chosen][:, region].mean(1) for region in EYE_REGIONS], dim=1)
    yield len(eligible), len(images)
    yield from zip(gray.split(1), centres.split(1), strict=True)


def cofw_arrays(archive):
    import h5py

    if archive.suffix == ".mat":
        member_bytes = archive.read_bytes()
    else:
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "md5").hexdigest()
        if digest != COFW_MD5:
            raise ValueError(f"Unexpected COFW archive MD5 {digest}")
        with ZipFile(archive) as source:
            (member,) = [name for name in source.namelist() if Path(name).name == "COFW_test.mat"]
            member_bytes = source.read(member)
    if hashlib.sha256(member_bytes).hexdigest() != COFW_TEST_SHA256:
        raise ValueError("The COFW test member SHA-256 differs from the verified release")
    buffer = io.BytesIO(member_bytes)
    with h5py.File(buffer) as mat:
        labels = mat["phisT"][:].reshape(3, 29, 507).transpose(2, 1, 0)
        references = mat["IsT"][:].ravel()
        if len(references) != len(labels):
            raise ValueError("COFW test image and landmark counts differ")
        yield labels
        yield (np.asarray(mat[ref]).T.copy() for ref in references)


def cofw_images(archive):
    arrays = cofw_arrays(archive)
    labels = next(arrays)
    photos = next(arrays)
    eyes = labels[:, COFW_EYES, :2]
    centres = eyes.mean(2)
    axis = centres[:, 1] - centres[:, 0]
    gap = np.linalg.norm(axis, axis=-1)
    eye_width = np.linalg.norm(eyes[:, :, 0] - eyes[:, :, 1], axis=-1)
    aperture = np.linalg.norm(eyes[:, :, 2] - eyes[:, :, 3], axis=-1) / eye_width.clip(1e-6)
    nose_offset = ((labels[:, COFW_NOSE, :2] - centres.mean(1)) * axis).sum(1) / gap.clip(1e-6)**2
    visible = np.all(labels[:, np.r_[COFW_EYES.ravel(), COFW_NOSE], 2] == 0, axis=1)
    eligible = visible & (axis[:, 0] > 0) & (gap >= 18) & (aperture.min(1) >= .15) & (abs(nose_offset) <= .2)
    yield int(eligible.sum()), len(labels)
    for selected, photo, eye_centres in zip(eligible, photos, centres, strict=True):
        if selected:
            height, width = photo.shape
            coords = (eye_centres - .5) * 2 / [width, height] - 1  # MATLAB uses one-based pixel centres
            image = torch.from_numpy(photo).float().div(127.5).sub(1)[None, None]
            yield image, torch.as_tensor(coords, dtype=image.dtype)[None]


def aligned_crops(records):
    eyes, lower_face = [], []
    for image, centres in records:
        axis = centres[:, 1] - centres[:, 0]
        height, width = image.shape[-2:]
        scale = axis.new_tensor([width, height])
        pixel_axis = axis * scale
        vertical = torch.stack((-pixel_axis[:, 1], pixel_axis[:, 0]), dim=-1) / scale
        # sample rectangular photos with the same physical geometry as square drawings
        eyes.append(crop_eye_centres(image, centres, vertical=vertical))
        lower_face.append(crop_eye_centres(image, centres + .72 * vertical[:, None], vertical=vertical))
    return tuple(torch.cat(crops).expand(-1, -1, 3, -1, -1) for crops in (eyes, lower_face))


def shift(crops, strength):
    size = crops.shape[-1]
    coords = (torch.arange(size, dtype=crops.dtype) + .5) * (2 / size) - 1
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    taper = ((1 - xx.square()) * (1 - yy.square())).square()
    moved = yy + strength[:, None, None] * taper
    grid = torch.stack((xx.expand_as(moved), moved), dim=-1).repeat_interleave(2, dim=0)
    return F.grid_sample(crops.flatten(0, 1), grid, align_corners=False, padding_mode="border").reshape_as(crops)


def grade(crops, strength):
    mean = crops.mean((-2, -1), keepdim=True)
    return mean + (crops - mean) * strength[:, None, None, None, None].exp()


def pair_choices(a, b):
    return torch.stack((a, b, torch.stack((a[:, 0], b[:, 1]), dim=1),
                        torch.stack((b[:, 0], a[:, 1]), dim=1)))


def gradient_profile_score(a, b):
    profile = pair_choices(a, b)[..., 0, :, :].diff(dim=-2).abs().mean(dim=-1)
    profile = F.normalize(profile, dim=-1)
    return -(profile[:, :, 0] - profile[:, :, 1]).norm(dim=-1)


def rank_standardize(crops):
    """Use average pixel ranks to keep the result unchanged under monotone tone curves."""
    gray = crops[:, :, 0].flatten(2)
    ranks = rankdata(gray.numpy(), axis=-1, method="average")
    relative = (ranks - 1) / (gray.shape[-1] - 1)
    return (1.4 * torch.from_numpy(relative).to(crops.dtype) - .7).reshape_as(crops[:, :, :1]).expand_as(crops)


def locally_standardize(crops):
    flat = crops.flatten(0, 1)
    padded = F.pad(flat, (3, 3, 3, 3), mode="reflect")
    mean = F.avg_pool2d(padded, 7, stride=1)
    mean_square = F.avg_pool2d(padded.square(), 7, stride=1)
    deviation = (mean_square - mean.square()).clamp_min(.03**2).sqrt()
    return (.4 * (flat - mean) / deviation).reshape_as(crops)


def remove_smooth_lighting(crops):
    coords = torch.linspace(-1, 1, crops.shape[-1], dtype=crops.dtype)
    x, y = torch.meshgrid(coords, coords, indexing="xy")
    surface = torch.stack((torch.ones_like(x), x, y, x * y, x.square(), y.square()), dim=-1).flatten(0, 1)
    rim = (x.square() + y.square()).flatten() >= .82
    log_signal = ((crops + 1) * .5).flatten(-2).clamp_min(1 / 1024).log()
    coefficients = log_signal[..., rim] @ torch.linalg.pinv(surface[rim]).T
    residual = (log_signal - coefficients @ surface.T).reshape_as(crops)
    return standardize_crops(residual)


def gamma(crops, strength, *, quantize=False):
    intensity = ((crops + 1) * .5).clamp(0, 1).pow(strength.exp()[:, None, None, None, None])
    if quantize:
        intensity = (intensity * 255).round() / 255
    return 2 * intensity - 1


def local_shadow(crops, strength):
    # Build normalized coordinates across each eye crop.
    coords = torch.linspace(-1, 1, crops.shape[-1], dtype=crops.dtype)
    xx, yy = torch.meshgrid(coords, coords, indexing="xy")
    # Make the shadow stronger on one side and softer away from the center row.
    field = (1 + xx) * .5 * (1 - .35 * yy.square())
    # Turn positive shadow strength into a per-pixel brightness multiplier.
    gain = (-strength.clamp_min(0)[:, None, None] * field).exp()
    # Darken the pixels while keeping black at the bottom of the model range.
    return (crops + 1) * gain[:, None, None] - 1


def cast_shadow(crops, strength):
    coords = torch.linspace(-1, 1, crops.shape[-1], dtype=crops.dtype)
    x, y = torch.meshgrid(coords, coords, indexing="xy")
    field = ((x + .3 * y - .18) / .12).sigmoid()
    gain = (-strength.clamp_min(0)[..., None, None] * field).exp()
    return (crops + 1) * gain.unsqueeze(-3) - 1


def warp_in_shade(crops, strength):
    side = F.one_hot(torch.arange(len(crops)) % 2, num_classes=2)
    depth = (.11 + strength.abs() * .5)[:, None] * side
    return cast_shadow(lid_warp(crops, strength), depth)


def summarize(scores, indices):
    # Evaluate rates in double precision before computing intervals.
    scores = scores.double().numpy()
    # Compare the average matched-pair score against the mixed-pair average.
    margins = scores[:2].mean(0) - scores[2:].mean(0)
    # Also make all four matched-versus-mixed score comparisons.
    comparisons = scores[:2, None] - scores[None, 2:]
    # Count ties as half a win so identical scores give a rate of 0.5.
    wins = (comparisons > 1e-6) + .5 * (abs(comparisons) <= 1e-6)
    # Reduce the four comparisons to one ranking rate per portrait.
    ranking = wins.mean((0, 1))
    # Check whether the mean matched score beats the mean mixed score.
    balance = (margins > 1e-6) + .5 * (abs(margins) <= 1e-6)
    # Resample whole portraits so each portrait's comparisons stay together.
    low, high = np.quantile(ranking[indices].mean(1), [.025, .975])
    return {"ranking_rate": ranking.mean(), "ci_low": low, "ci_high": high,
            "margin_win_rate": balance.mean(), "max_abs_margin": abs(margins).max()}, ranking


@torch.inference_mode()
def test_domain(domain, records, judges, *, tone_extension):
    # Read eligibility counts, then align the crops for the eligible portraits.
    eligible, total = next(records)
    eyes, lower_face = aligned_crops(records)
    rng = torch.Generator().manual_seed(SEED)
    # Reuse the same 5000 bootstrap resamples across checks and scorers.
    indices = np.random.default_rng(SEED).integers(len(eyes), size=(5000, len(eyes)))
    # Separate shape changes from contrast changes and a lower-face control.
    cases = (("Lid warp", eyes, lid_warp, .23, .35), ("Interior shift", eyes, shift, .10, .18),
             ("Contrast only", eyes, grade, .25, .40), ("Lower-face warp", lower_face, lid_warp, .23, .35))
    if tone_extension:
        def camera_gamma(crops, strength):
            return gamma(crops, strength, quantize=True)

        cases += (("Gamma only", eyes, gamma, .25, .55), ("Gamma then 8-bit", eyes, camera_gamma, .25, .55),
                  ("Local shadow", eyes, local_shadow, .25, .55),
                  ("Cast shadow", eyes, lambda x, s: cast_shadow(x, s[:, None]), .25, .55),
                  ("Lid warp in shade", eyes, warp_in_shade, .23, .35))
    rows = []
    for edit_name, crops, edit, low, high in cases:
        # Sample an edit strength for each portrait within this case's range.
        strengths = low + (high - low) * torch.rand(len(crops), generator=rng)
        # Compare opposing edits applied to the same original crop.
        a, b = edit(crops, strengths), edit(crops, -strengths)
        # Include the hand-built gradient profile as a reference scorer.
        scores = {"Gradient profile": gradient_profile_score(a, b)}
        for label, judge in judges.items():
            # Use standardized inputs only for methods that expect them.
            inputs = (standardize_crops(a), standardize_crops(b)) if label.startswith("Standardized ") else (a, b)
            # Batch the comparisons and join results in original portrait order.
            scores[label] = torch.cat([judge.balanced_comparisons(aa, bb)
                                       for aa, bb in zip(*(values.split(64) for values in inputs), strict=True)], dim=1)
        joint = judges["Paired eyes"]
        scores["Standardized paired eyes"] = torch.cat([
            joint.balanced_comparisons(standardize_crops(aa), standardize_crops(bb))
            for aa, bb in zip(a.split(64), b.split(64), strict=True)], dim=1)
        if tone_extension:
            for label, normalize in (("Rank-standardized paired eyes", rank_standardize),
                                     ("Locally standardized paired eyes", locally_standardize),
                                     ("Smooth field corrected paired eyes", remove_smooth_lighting)):
                scores[label] = torch.cat([joint.balanced_comparisons(normalize(aa), normalize(bb))
                                           for aa, bb in zip(a.split(64), b.split(64), strict=True)], dim=1)
            for label, adapted in judges.items():
                if label.startswith("Shadow augmentation "):
                    seed = label.removeprefix("Shadow augmentation ")
                    for transform, normalize in (("standardization", standardize_crops), ("rank normalization", rank_standardize)):
                        method_name = f"Augmentation with {transform} {seed}"
                        scores[method_name] = torch.cat([adapted.balanced_comparisons(normalize(aa), normalize(bb))
                                                         for aa, bb in zip(a.split(64), b.split(64), strict=True)], dim=1)
        # Summarize each method with paired intervals based on the same portraits.
        checks = {label: summarize(values, indices) for label, values in scores.items()}
        profile = checks["Gradient profile"][1]
        for label, (summary, ranking) in checks.items():
            gains = {}
            baselines = {"gradient": profile, "original_joint": checks["Paired eyes"][1]}
            replay = f"Replay {label.rsplit(' ', 1)[-1]}"
            if label.startswith(("Shadow augmentation ", "Augmentation with ")) and replay in checks:
                baselines["matched_replay"] = checks[replay][1]
            if label.startswith("Standardized shadow augmentation "):
                baselines["matched_replay"] = checks[f"Standardized {replay.lower()}"][1]
            for baseline_name, baseline in baselines.items():
                # Subtract scores within each portrait before bootstrapping the gain.
                difference = ranking - baseline
                lower, upper = np.quantile(difference[indices].mean(1), [.025, .975])
                gains.update({f"gain_vs_{baseline_name}": difference.mean(),
                              f"gain_vs_{baseline_name}_ci_low": lower, f"gain_vs_{baseline_name}_ci_high": upper})
            rows.append(dict(domain=domain, edit=edit_name, score=label, total=total, eligible=eligible,
                             tested=len(eyes), **summary, **gains))
    return rows


def plot_results(table, path, *, confirm=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colours = {"Paired eyes": "#965342", "Standardized paired eyes": "#246978", "Gradient profile": "#4B537C"}
    edits = ["Lid warp", "Interior shift", "Contrast only", "Lower-face warp"]
    title = "Contrast normalization removes the photometric shortcut"
    if table.score.eq("Rank-standardized paired eyes").any():
        colours["Rank-standardized paired eyes"] = "#427840"
        edits = ["Lid warp", "Interior shift", "Contrast only", "Gamma then 8-bit", "Local shadow"]
        title = "Testing tone curves and local lighting"
    if confirm:
        colours = {"Paired eyes": "#965342", "Gradient profile": "#4B537C"}
        seeds = sorted(label for label in table.score.unique() if label.startswith("Augmentation with standardization "))
        palette = ("#246978", "#427840")
        colours.update({label: palette[index % len(palette)] for index, label in enumerate(seeds)})
        edits = ["Contrast only", "Local shadow", "Cast shadow", "Interior shift", "Lid warp in shade"]
        title = "Photometric shortcuts across drawings and human photographs"
    domains = table.domain.nunique()
    fig, axes = plt.subplots(1, domains, figsize=(5.5 * domains, 4.7), sharey=True, squeeze=False)
    for ax, (source, subset) in zip(axes.flat, table.groupby("domain", sort=False), strict=True):
        for i, (method, colour) in enumerate(colours.items()):
            rows = subset[subset.score.eq(method)].set_index("edit").loc[edits]
            y = rows.ranking_rate.to_numpy()
            error = np.stack((y - rows.ci_low, rows.ci_high - y)).clip(0)
            ax.errorbar(np.arange(len(edits)) + (i - (len(colours) - 1) / 2) * .12, y, yerr=error,
                        color=colour, marker="o", linestyle="none", capsize=3, label=method)
        ax.axhline(.5, linestyle="--", linewidth=1, color="#7A8284")
        ax.set_title(f"{source} · {subset.tested.iloc[0]} portraits")
        ax.set_xticks(np.arange(len(edits)), edits, rotation=18, ha="right")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(.43 if confirm else .45, 1.01)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("Correct within-portrait rankings")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(path, facecolor="white", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judges", type=Path)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--cofw", type=Path)
    parser.add_argument("--lfpw", type=Path, help="optional ZIP or Dlib archive containing the public LFPW test subset")
    parser.add_argument("--adapted-judges", type=Path, help="optional matched replay and nuisance-augmented scorers")
    parser.add_argument("--tone-extension", action="store_true", help="include an exploratory gamma and quantization audit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.lfpw and not args.cofw:
        parser.error("The LFPW audit needs the COFW test inputs for duplicate checking")
    torch.set_num_threads(3)
    checkpoints = torch.load(args.judges, map_location="cpu", weights_only=True)
    adapted_hash = None
    if args.adapted_judges:
        additions = torch.load(args.adapted_judges, map_location="cpu", weights_only=True)
        if checkpoints.keys() & additions.keys():
            raise ValueError("Adapted score names must differ from the original frozen scores")
        checkpoints.update(additions)
        with args.adapted_judges.open("rb") as stream:
            adapted_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    judges = {label: EyeJudge(joint="pair.0.weight" in weights).eval() for label, weights in checkpoints.items()}
    for label, judge in judges.items():
        judge.load_state_dict(checkpoints[label])

    root = ARTIFACT_ROOT
    sources = {"Anime grayscale": anime_images(root, args.reviewed_exclusions)}
    if args.cofw is not None:
        sources["COFW grayscale"] = cofw_images(args.cofw)
    if args.lfpw is not None:
        with args.lfpw.open("rb") as stream:
            lfpw_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        arrays = cofw_arrays(args.cofw)
        next(arrays)  # discard coordinates while scanning for duplicate photographs
        cofw_hashes = {grayscale_hash(photo) for photo in next(arrays)}
        arrays.close()
        sources["LFPW test grayscale"] = lfpw_test(args.lfpw, cofw_hashes)
    else:
        lfpw_hash = None
    rows = [row for source, records in sources.items()
            for row in test_domain(source, records, judges, tone_extension=args.tone_extension)]
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / "eye-transfer.csv", index=False)
    plot_results(table, args.out / "eye-transfer.png")
    if args.lfpw and table.score.str.startswith("Augmentation with standardization ").sum():
        plot_results(table, args.out / "holdout-replication.png", confirm=True)
    with args.judges.open("rb") as stream:
        weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {"seed": SEED, "judge_weights_sha256": weights_hash, "bootstrap_draws": 5000,
              "tone_extension": args.tone_extension,
              "adapted_weights_sha256": adapted_hash,
              "lfpw_test_archive_sha256": lfpw_hash,
              "cofw_archive_md5": COFW_MD5 if args.cofw and args.cofw.suffix == ".zip" else None,
              "cofw_test_member_sha256": COFW_TEST_SHA256 if args.cofw else None}
    (args.out / "eye-transfer-config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(table[["domain", "edit", "score", "tested", "ranking_rate", "ci_low", "ci_high"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
