"""Measure the 64 px variants and inspect what their discriminators score as real."""
import argparse
from hashlib import sha256
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata
import torch

from src.evaluation import embed, inception_encoder, score_embeddings
from src.face_data import difference_hash
from src.portrait_review import draw_blind_grid
from src.stylegan import Discriminator, Generator, device_name, normal, uint8_images
from src.stylegan_reference import ReferenceJudge, reference_latents, reference_models
from src.gan_features import (
    feature_net, features, layout_projection, pack_features, pair_distances, portrait_decoder, portrait_vectors,
    projected_classifier,
)


def manifold_metrics(real, fake, k=3):
    """Measure precision, recall, density and coverage with neighbour balls."""
    def radii(points):
        distances = cdist(points, points, metric="sqeuclidean")
        np.fill_diagonal(distances, np.inf)
        return np.partition(distances, k - 1, axis=1)[:, k - 1]

    cross = cdist(real, fake, metric="sqeuclidean")
    inside_real = cross <= radii(real)[:, None]
    precision = inside_real.any(axis=0).mean()
    recall = (cross <= radii(fake)[None, :]).any(axis=1).mean()
    density = inside_real.sum(axis=0).mean() / k
    coverage = inside_real.any(axis=1).mean()
    return precision, recall, density, coverage


def real_auc(real, fake):
    """Return P(real score > fake score), with half credit for ties."""
    n = len(real)
    ranks = rankdata(np.concatenate([real, fake]))
    return (ranks[:n].sum() - n * (n + 1) / 2) / (n * len(fake))


def figure_label(label):
    names = {"layout-pretrained-": "Control", "adaptive-contiguous-": "Augmentation",
             "transport-": "Transport", "reference-": "StyleGAN2", "ffhq-prefix-": "FFHQ transfer",
             "posterior-": "Reconstruction"}
    for prefix, title in names.items():
        step = label.removeprefix(prefix)
        if step != label and step.isdigit():
            return f"{title}\n{int(step):,} steps"
    return label.replace(" (seed ", "\n(seed ").replace(" live", "\nlive")


def draw_grids(out, images, scored, *, detail=None, title=None):
    columns = 8
    fig = Figure(figsize=(11.5, 1.65 * len(images) + 1.35), facecolor="white")
    axes = fig.subplots(len(images), columns, squeeze=False)
    for row, (label, sample) in zip(axes, images.items()):
        order = np.argsort(scored[label])[-columns:][::-1] if scored else np.arange(columns)
        for axis, index in zip(row, order):
            axis.imshow(sample[index], interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
            if scored:
                axis.set_xlabel(f"D: {scored[label][index]:+.2f}", fontsize=8)
        display_label = figure_label(label)
        row[0].set_ylabel(display_label, rotation=0, ha="right", va="center", fontsize=9)
    if title is None:
        title = "Generated faces with the highest discriminator logits" if scored else "Same eight latents across models"
    if detail is None:
        detail = ("Selected by each model's discriminator · positive = classified as real" if scored
                  else "First eight of 512 fixed random inputs · ψ = 1")
    fig.suptitle(title, y=.98, fontsize=17, fontweight="bold")
    fig.text(.5, .9, detail, ha="center", fontsize=9)
    fig.subplots_adjust(left=.14, right=.98, bottom=.10, top=.83, hspace=.32, wspace=.08)
    fig.savefig(out, dpi=150)


def power_fractions(images):
    frequencies = np.fft.fftfreq(64)
    bins = np.rint(64 * np.hypot(frequencies[:, None], frequencies)).astype(int)
    window = np.outer(np.hanning(64), np.hanning(64))
    luminance = images @ np.array([.299, .587, .114])
    centered = luminance - luminance.mean(axis=(1, 2), keepdims=True)
    power = np.abs(np.fft.fft2(centered * window, axes=(1, 2))) ** 2
    totals = np.stack([np.bincount(bins.ravel(), weights=image.ravel())[1:33] for image in power])
    return totals / np.maximum(totals.sum(axis=1, keepdims=True), 1e-12)


def draw_spectra(out, groups):
    fig = Figure(figsize=(8.5, 4.2), layout="constrained", facecolor="white")
    axis = fig.subplots()
    rows = []
    for label, sample in groups.items():
        distribution = power_fractions(sample).mean(axis=0)
        band = np.arange(1, 33) / 64
        axis.semilogy(band, distribution, label=label)
        rows.extend(zip([label] * len(band), band, distribution))
    counts = {len(images) for images in groups.values()}
    title = f"Luminance spectra of {counts.pop()} images per group" if len(counts) == 1 else "Luminance spectra by group"
    axis.set(xlabel="Spatial frequency (cycles per pixel)", ylabel="Mean fraction of power per bin", title=title)
    axis.legend(frameon=False, fontsize=8)
    fig.savefig(out / "luminance-spectra.png", dpi=150)
    pd.DataFrame(rows, columns=["setting", "cycles_per_pixel", "mean_power_fraction"]).to_csv(
        out / "luminance-spectra.csv", index=False
    )


def review_repetition(out, reference, samples, features_by_group):
    groups = {"Real validation": reference, **samples}
    rows = []
    fig = Figure(figsize=(10, 1.65 * len(samples) + 1.25), facecolor="white")
    axes = iter(fig.subplots(len(samples), 8, squeeze=False))
    a, b = np.triu_indices(len(reference), k=1)
    validation_distances = pdist(features_by_group["Real validation"], metric="cosine")
    feature_cutoff = np.quantile(validation_distances, .01)
    for label, images in groups.items():
        hashes = np.array([difference_hash(Image.fromarray(image)) for image in images], dtype=np.uint64)
        distances = np.bitwise_count(hashes[a] ^ hashes[b])
        feature_distances = pdist(features_by_group[label], metric="cosine")
        close_feature = feature_distances <= feature_cutoff
        close_hash = distances <= 3
        rows.append({
            "setting": label, "images": len(images), "pairs": len(distances),
            "exact_pixel_duplicates": len(images) - len(np.unique(images.reshape(len(images), -1), axis=0)),
            "pairs_dhash_at_most_3": close_hash.sum(),
            "inception_cosine_cutoff": feature_cutoff,
            "pairs_inception_within_validation_p01": close_feature.sum(),
            "pairs_inception_and_dhash_close": (close_feature & close_hash).sum(),
        })
        if label == "Real validation":
            continue
        row = next(axes)
        used = set()
        for index in np.lexsort((feature_distances, distances)):
            left, right = a[index], b[index]
            if left in used or right in used:
                continue
            offset = len(used)
            for axis, item in zip(row[offset:offset + 2], (left, right)):
                axis.imshow(images[item], interpolation="nearest")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.spines[:].set_visible(False)
            row[offset].set_xlabel(f"{distances[index]} bits", fontsize=8)
            used.update((left, right))
            if len(used) == len(row):
                break
        display_label = figure_label(label)
        row[0].set_ylabel(display_label, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Closest generated pairs by difference hash", y=.98, fontsize=16, fontweight="bold")
    fig.text(.5, .89, "Four disjoint pairs per model · selected for inspection", ha="center", fontsize=9)
    fig.subplots_adjust(left=.15, right=.98, top=.81, bottom=.10, hspace=.25, wspace=.09)
    fig.savefig(out / "closest-generated-pairs.png", dpi=150)
    pd.DataFrame(rows).to_csv(out / "repetition.csv", index=False)


def review_close_pair_features(out, groups, encoder, device, reference):
    margin, train_deficit = reference
    fig = Figure(figsize=(8.5, 4.2), layout="constrained", facecolor="white")
    axis = fig.subplots()
    rows = []
    for label, sample in groups.items():
        vectors = []
        for batch in np.array_split(sample, 16):
            images = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.)
            vectors.append(portrait_vectors(features(encoder, images)).cpu())
        vectors = torch.cat(vectors)
        pairs = torch.triu_indices(len(vectors), len(vectors), offset=1)
        distances = pair_distances(vectors, pairs).numpy()
        below = distances < margin
        deficit = np.maximum(margin - distances, 0).mean()
        rows.append((label, len(distances), margin, train_deficit, below.sum(), below.mean(), deficit))
        order = np.sort(distances)
        indices = np.linspace(0, len(order) - 1, 1500).astype(int)
        axis.plot(order[indices], (indices + 1) / len(order), label=label)
    axis.axvline(margin, color="0.4", linestyle="--", label="Training 5th percentile")
    axis.set(xlabel="Pooled SqueezeNet cosine distance", ylabel="Fraction of pairs at or below distance",
             title="Distance between portraits in each group", xlim=(0, 3 * margin))
    axis.legend(frameon=False, fontsize=8)
    fig.savefig(out / "close-pair-distances.png", dpi=150)
    columns = ["setting", "pairs", "training_margin", "training_mean_deficit",
               "pairs_below_margin", "fraction_below_margin", "mean_deficit"]
    pd.DataFrame(rows, columns=columns).to_csv(out / "close-pair-distances.csv", index=False)


def review_decoder(out, label, discriminator, decoder, val_batches, train_batches):
    pool = torch.nn.functional.avg_pool2d
    # use contiguous input because mps can misread channels-last tensors in average pooling
    targets = torch.cat([pool(batch.contiguous(), 4) for batch in val_batches])
    maps = [discriminator.features(batch) for batch in val_batches]
    reconstructed = torch.cat([decoder(batch) for batch in maps])
    shifted = reconstructed.roll(1, dims=0)
    train_targets = torch.cat([pool(batch.contiguous(), 4) for batch in train_batches])
    median = train_targets.cpu().median(dim=0).values.to(targets.device)
    fig = Figure(figsize=(9, 3.4), facecolor="white", layout="constrained")
    for row, name, batch in zip(fig.subplots(2, 8), ("Target", "Decoder"), (targets, reconstructed)):
        for index, (axis, img) in enumerate(zip(row, uint8_images(batch[:8]))):
            axis.imshow(img, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
            if index == 0:
                axis.set_ylabel(name)
    fig.suptitle("Real validation portraits at 16 px", fontsize=14)
    fig.savefig(out / f"decoder-{label}.png", dpi=150)
    return {
        "setting": label, "validation_images": len(targets),
        "reconstruction_mae": (targets - reconstructed).abs().mean().item(),
        "shifted_reconstruction_mae": (targets - shifted).abs().mean().item(),
        "constant_training_median_mae": (targets - median).abs().mean().item(),
    }


def screen_training_neighbours(out, train, groups):
    train_hash = np.array([difference_hash(Image.fromarray(image)) for image in train], dtype=np.uint64)
    train_pixels = {sha256(image.tobytes()).digest() for image in train}
    rows = []
    for label, images in groups.items():
        for index, image in enumerate(images):
            hashed = np.uint64(difference_hash(Image.fromarray(image)))
            distances = np.bitwise_count(train_hash ^ hashed)
            neighbour = int(np.argmin(distances))
            rgb_mae = np.abs(image.astype(np.int16) - train[neighbour]).mean()
            rows.append((label, index, neighbour, distances[neighbour], rgb_mae,
                         sha256(image.tobytes()).digest() in train_pixels))
    columns = ["setting", "sample_index", "train_index", "dhash_bits", "rgb_mae", "exact_rgb_match"]
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(out / "training-neighbours.csv", index=False)
    by_setting = table.assign(close_hash=table.dhash_bits <= 3).groupby("setting", sort=False)
    by_setting[["close_hash", "exact_rgb_match"]].sum().to_csv(out / "training-neighbour-summary.csv")


def cross_discriminator_scores(discriminators, generators, validation):
    rows = []
    for judge, model in discriminators.items():
        real_maps = [model.features(batch) for batch in validation]
        real = torch.cat([model.score_features(batch) for batch in real_maps]).cpu().numpy()
        for source, batches in generators.items():
            fake_maps = [model.features(batch) for batch in batches]
            fake = torch.cat([model.score_features(batch) for batch in fake_maps]).cpu().numpy()
            mixed = [torch.stack(model.score_balanced(r, f)) for r, f in zip(real_maps, fake_maps)]
            mixed_real, mixed_fake = torch.cat(mixed, dim=1).cpu().numpy()
            for context, authentic, generated in (("separate", real, fake), ("mixed", mixed_real, mixed_fake)):
                rows.append({
                    "discriminator": judge, "generator": source, "context": context,
                    "real_positive": int((authentic > 0).sum()), "fake_positive": int((generated > 0).sum()),
                    "samples_per_class": len(authentic), "auc": real_auc(authentic, generated),
                })
    return pd.DataFrame(rows)


@torch.inference_mode()
def evaluate(root, paths, out, *, blind=False, review_count=16, review_seed=1621,
             include_live_samples=False, seed_labels=False, balanced_mixture=False, cross_discriminators=False):
    if balanced_mixture and len(paths) != 2:
        raise ValueError("A balanced mixture needs two generator checkpoints.")
    n = 512
    device = device_name()
    rng = np.random.default_rng(173)
    prepared = root / "data/prepared64"
    val_array = np.load(prepared / "val.npy", mmap_mode="r")
    train_array = np.load(prepared / "train.npy", mmap_mode="r")
    val = val_array[rng.choice(len(val_array), n, replace=False)]
    train = train_array[rng.choice(len(train_array), n, replace=False)]
    z = normal((n, 64), 1028, device)
    encoder = inception_encoder(device)
    ref = embed(encoder, val, device)
    embeddings = {"test": ref}
    samples, scored, rows, manifold = {}, {}, [], {}
    live_samples, live_scores, live_embeddings = {}, {}, {"test": ref}
    mixed_batch_rows = []
    auxiliary_scores = {"projected": [], "packed": [], "patch": [], "layout": []}
    projected_encoder = None
    close_pair_references = set()
    decoder_rows = []
    judges, generated_batches = {}, {}
    grid_options = {}

    def real_batches(images):
        pixels = torch.from_numpy(images).to(device).permute(0, 3, 1, 2)
        return pixels.float().div_(127.5).sub_(1.).split(32)

    val_batches, train_batches = real_batches(val), real_batches(train)
    out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "diversity_reference" in checkpoint:
            close_pair_references.add(tuple(checkpoint["diversity_reference"]))
        kind = checkpoint.get("generator_kind", "compact")
        label = f"{kind}-{checkpoint['step']}" if kind != "compact" and path.stem.startswith(
            ("baseline-", "warmup-")
        ) else path.stem
        if seed_labels:
            label = f"{label} (seed {checkpoint['seed']})"
        if label in samples:
            raise ValueError(f"Duplicate checkpoint label {label!r}. Use --seed-labels for different seeds.")
        if kind == "nvidia-stylegan2":
            transfer = bool(checkpoint["options"].get("ffhq_source_sha256"))
            g, raw_discriminator = reference_models(device, ffhq_prefix=transfer)
            reference_z = reference_latents(n, g.z_dim, 1028, device)
            if transfer:
                grid_options = dict(title="Eight native 64 px draws per model",
                                    detail="First 64 latent coordinates shared · FFHQ uses 448 additional coordinates")
            raw_discriminator.load_state_dict(checkpoint["discriminator"])
            discriminator = ReferenceJudge(raw_discriminator).eval()
        else:
            g = Generator(resolution=64, kind=kind).to(device)
            discriminator = Discriminator(resolution=64, fixed_spread=checkpoint.get("fixed_batch_spread")).to(device).eval()
            discriminator.load_state_dict(checkpoint["discriminator"])
        g.eval()
        if "portrait_decoder" in checkpoint:
            decoder = portrait_decoder().to(device).eval()
            decoder.load_state_dict(checkpoint["portrait_decoder"])
            decoder_rows.append(review_decoder(out, label, discriminator, decoder, val_batches, train_batches))
        conditions = checkpoint.get("geometry_samples")
        geometry_batches = (None,) * (n // 32)
        if getattr(g, "geometry_encoder", None) is not None:
            if conditions is None or conditions.shape != (n, 28, 2):
                raise ValueError("The geometry checkpoint must provide one condition per evaluation latent.")
            geometry_batches = conditions.to(device).split(32)

        def logits(batches):
            return torch.cat([discriminator(batch) for batch in batches]).cpu().numpy()

        def mixed_batch_logits(fake_batches):
            groups = [
                discriminator(torch.cat((real, fake))).reshape(2, -1)
                for val_batch, fake_batch in zip(val_batches, fake_batches)
                for real, fake in zip(val_batch.split(16), fake_batch.split(16))
            ]
            return torch.cat(groups, dim=1).cpu().numpy()

        def sample_batches(weights):
            g.load_state_dict(weights)
            if kind == "nvidia-stylegan2":
                return [g(batch, None, noise_mode="const", fused_modconv=False) for batch in reference_z.split(32)]
            return [g(batch, geometry=shape) for batch, shape in zip(z.split(32), geometry_batches)]

        live_batches = sample_batches(checkpoint["generator"])
        live = logits(live_batches)
        live_scores[label] = live
        live_samples[label] = np.concatenate([uint8_images(batch) for batch in live_batches])
        generated = sample_batches(checkpoint["ema"])
        if cross_discriminators:
            judges[label] = discriminator
            generated_batches[label] = generated
        samples[label] = np.concatenate([uint8_images(batch) for batch in generated])
        scored[label] = logits(generated)
        val_logits = logits(val_batches)
        train_logits = logits(train_batches)
        fake_logits = scored[label]
        rows.append({
            "setting": label,
            "train_mean_logit": train_logits.mean(), "val_mean_logit": val_logits.mean(),
            "ema_fake_mean_logit": fake_logits.mean(),
            "train_real_positive": (train_logits > 0).mean(),
            "val_real_positive": (val_logits > 0).mean(),
            "ema_fake_positive": (fake_logits > 0).mean(),
            "live_fake_positive": (live > 0).mean(),
            "auc_val_vs_ema_fake": real_auc(val_logits, fake_logits),
            "auc_val_vs_live_fake": real_auc(val_logits, live),
        })
        embeddings[label] = embed(encoder, samples[label], device)
        live_embeddings[label] = embed(encoder, live_samples[label], device)
        manifold[label] = manifold_metrics(ref, embeddings[label])
        for weights, batches in (("live", live_batches), ("ema", generated)):
            real_mixed, fake_mixed = mixed_batch_logits(batches)
            mixed_batch_rows.append({
                "setting": label, "weights": weights,
                "real_positive": (real_mixed > 0).mean(), "fake_positive": (fake_mixed > 0).mean(),
                "auc": real_auc(real_mixed, fake_mixed),
            })
        for auxiliary_kind, pack_size in (("projected", 1), ("packed", 2), ("patch", 1), ("layout", 1)):
            key = f"{auxiliary_kind}_discriminator"
            if key not in checkpoint:
                continue
            if projected_encoder is None:
                projected_encoder = feature_net(device)
            layout_encoder = None
            if auxiliary_kind == "layout":
                layout_encoder = layout_projection(device, checkpoint["layout_head"], checkpoint["seed"])
            projected_head = projected_classifier(device, pack_size, spatial=auxiliary_kind == "patch",
                                                  channels=256 if layout_encoder is not None else 128).eval()
            projected_head.load_state_dict(checkpoint[key])

            def projected_logits(batches):
                scores = []
                for batch in batches:
                    maps = features(projected_encoder, batch)
                    if layout_encoder is not None:
                        maps = layout_encoder(maps)
                    scores.append(projected_head(pack_features(maps, pack_size)).flatten())
                return torch.cat(scores).cpu().numpy()

            projected_real = projected_logits(val_batches)
            for weights, batches in (("live", live_batches), ("ema", generated)):
                projected_fake = projected_logits(batches)
                auxiliary_scores[auxiliary_kind].append({
                    "setting": label, "weights": weights,
                    "decision_unit": {"projected": "image", "packed": "pair", "patch": "patch", "layout": "image"}[auxiliary_kind],
                    "images_per_score": pack_size, "scores_per_group": len(projected_real),
                    "real_positive": (projected_real > 0).mean(), "fake_positive": (projected_fake > 0).mean(),
                    "auc": real_auc(projected_real, projected_fake),
                })
        print(f"Evaluated {label}", flush=True)

    summary_samples = samples.copy()
    if balanced_mixture:
        first, second = samples
        choose_first = np.random.default_rng(2189).permutation(n) < n // 2
        label = "Balanced mixture"
        summary_samples[label] = np.where(choose_first[:, None, None, None], samples[first], samples[second])
        embeddings[label] = np.where(choose_first[:, None], embeddings[first], embeddings[second])
        manifold[label] = manifold_metrics(ref, embeddings[label])
        assignments = pd.DataFrame({"latent_index": np.arange(n), "checkpoint": np.where(choose_first, first, second)})
        assignments.to_csv(out / "mixture-sources.csv", index=False)

    metrics, blocks = score_embeddings(embeddings)
    metric_names = ["precision_k3", "recall_k3", "density_k3", "coverage_k3"]
    metrics[metric_names] = [manifold[label] for label in metrics.setting]
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "discriminator.csv", index=False)
    if cross_discriminators:
        cross_discriminator_scores(judges, generated_batches, val_batches).to_csv(
            out / "cross-discriminator.csv", index=False,
        )
    if decoder_rows:
        pd.DataFrame(decoder_rows).to_csv(out / "discriminator-reconstruction.csv", index=False)
    pd.DataFrame(mixed_batch_rows).to_csv(out / "discriminator-mixed-batches.csv", index=False)
    for auxiliary_kind, rows_for_head in auxiliary_scores.items():
        if rows_for_head:
            pd.DataFrame(rows_for_head).to_csv(out / f"discriminator-{auxiliary_kind}.csv", index=False)
    metrics.rename(columns={"MMD2": "MMD2_to_validation"}).to_csv(out / "metrics.csv", index=False)
    live_metrics, _ = score_embeddings(live_embeddings)
    if include_live_samples:
        live_metrics[metric_names] = [manifold_metrics(ref, live_embeddings[label]) for label in live_metrics.setting]
    live_metrics.rename(columns={"MMD2": "MMD2_to_validation"}).to_csv(out / "live-metrics.csv", index=False)
    blocks.to_csv(out / "blocks.csv", index=False)
    draw_grids(out / "fixed-latents.png", summary_samples, {}, **grid_options)
    draw_grids(out / "highest-discriminator-scores.png", samples, scored)
    draw_grids(out / "highest-live-discriminator-scores.png", live_samples, live_scores)
    draw_spectra(out, {"Real validation": val, **summary_samples})
    review_samples = summary_samples.copy()
    review_features = {"Real validation": ref, **{label: embeddings[label] for label in summary_samples}}
    if include_live_samples:
        review_samples.update({f"{label} live": images for label, images in live_samples.items()})
        review_features.update({f"{label} live": live_embeddings[label] for label in live_samples})
        draw_grids(out / "fixed-live-and-ema.png", review_samples, {}, **grid_options)
    review_repetition(out, val, review_samples, review_features)
    if close_pair_references:
        if len(close_pair_references) != 1:
            raise ValueError("The close-pair comparison requires a common training calibration.")
        review_close_pair_features(out, {"Real validation": val, **review_samples}, projected_encoder,
                                   device, next(iter(close_pair_references)))
    if blind:
        draw_blind_grid(out, val, review_samples, count=review_count, seed=review_seed,
                        distinct=balanced_mixture)
        screen_training_neighbours(out, train_array, {"Real validation": val, **review_samples})
    print(scores.to_string(index=False), flush=True)
    print(metrics.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--tag", default="")
    parser.add_argument("--blind-grid", action="store_true")
    parser.add_argument("--seed-labels", action="store_true", help="include training seeds in checkpoint labels")
    parser.add_argument("--balanced-mixture", action="store_true", help="also evaluate an equal mixture of two EMA generators")
    parser.add_argument("--include-live-samples", action="store_true", help="review live weights alongside EMA weights")
    parser.add_argument("--cross-discriminators", action="store_true", help="score each EMA generator with every supplied discriminator")
    parser.add_argument("--review-count", type=int, default=16, help="portraits per group in the blind grid")
    parser.add_argument("--review-seed", type=int, default=1621, help="seed for choosing and shuffling review tiles")
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    if not 8 <= args.review_count <= 512 or args.review_count % 8:
        parser.error("The review count must be a multiple of eight from 8 to 512.")
    if args.balanced_mixture and len(args.checkpoints) != 2:
        parser.error("The balanced mixture takes exactly two checkpoints.")
    if args.balanced_mixture and args.blind_grid and args.review_count * (6 if args.include_live_samples else 4) > 512:
        parser.error("The mixture blind review needs distinct latent indices across all groups.")
    root = Path(__file__).resolve().parents[1]
    runs = root / "runs/style64-study"
    suffix = f"-{args.tag}" if args.tag else ""
    out = root / "outputs/resolution64/study" / f"seed{args.seed}{suffix}"
    checkpoints = [Path(name) for name in args.checkpoints]
    paths = [runs / (f"seed{args.seed}" if len(name.parts) == 1 else "") / name for name in checkpoints]
    evaluate(root, paths, out, blind=args.blind_grid, review_count=args.review_count,
             review_seed=args.review_seed, include_live_samples=args.include_live_samples,
             seed_labels=args.seed_labels, balanced_mixture=args.balanced_mixture,
             cross_discriminators=args.cross_discriminators)


if __name__ == "__main__":
    main()
