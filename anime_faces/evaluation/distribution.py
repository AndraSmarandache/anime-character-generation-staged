"""Distribution quality, diversity, and repetition on fixed evaluation banks."""

import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy import linalg
from scipy.spatial.distance import cdist, pdist, squareform
import torch

from anime_faces.data.splits import difference_hash
from anime_faces.evaluation.features import polynomial_mmd
from anime_faces.inference.gan_checkpoints import checkpoint_model
from anime_faces.models.native_gan import METRIC_SEEDS, draw


def repetition_metrics(real, samples, embeddings):
    # Use the closest one percent of real pairs to set the feature threshold.
    threshold = np.quantile(pdist(real, metric="cosine"), .01)
    rows = []
    for name, portraits in samples.items():
        # Encode each portrait as a 64-bit brightness pattern.
        hashes = np.array([difference_hash(Image.fromarray(image)) for image in portraits], dtype=np.uint64)
        # Count each pair of different draws once.
        left, right = np.triu_indices(len(hashes), 1)
        # Count embedding pairs at least as close as the fixed real-data threshold.
        feature_close = pdist(embeddings[name], metric="cosine") <= threshold
        # Count near hashes when at most three positions differ.
        hash_close = np.bitwise_count(hashes[left] ^ hashes[right]) <= 3
        # Compare whole pixel arrays as rows when counting exact duplicates.
        flat = portraits.reshape(len(portraits), -1)
        # Save both individual counts and the intersection of the two tests.
        rows.append({"setting": name, "draws": len(hashes), "pairs": len(left),
                     "exact_duplicates": len(portraits) - len(np.unique(flat, axis=0)),
                     "close_by_features": int(feature_close.sum()), "close_by_hash": int(hash_close.sum()),
                     "close_by_both": int((feature_close & hash_close).sum()), "feature_threshold": threshold})
    return pd.DataFrame(rows)


def manifold_metrics(real, fake, k=3):
    """Measure precision, recall, density and coverage with neighbour balls."""
    def radii(points):
        # Use squared distances consistently for both radii and membership.
        distances = cdist(points, points, metric="sqeuclidean")
        # A point does not count as its own neighbor.
        np.fill_diagonal(distances, np.inf)
        # Pick the kth nearest neighbor after excluding the point itself.
        return np.partition(distances, k - 1, axis=1)[:, k - 1]

    # Rows are real points and columns are generated points.
    cross = cdist(real, fake, metric="sqeuclidean")
    # A true entry means the generated point lies inside that real point's ball.
    inside_real = cross <= radii(real)[:, None]
    # Precision counts generated points inside at least one real ball.
    precision = inside_real.any(axis=0).mean()
    # Recall asks whether each real point falls in any generated neighborhood.
    recall = (cross <= radii(fake)[None, :]).any(axis=1).mean()
    # Density counts all covering real balls per generated point, scaled by k.
    density = inside_real.sum(axis=0).mean() / k
    # Coverage asks whether each real neighborhood contains a generated point.
    coverage = inside_real.any(axis=1).mean()
    return precision, recall, density, coverage


@torch.inference_mode()
def inception_features(model, images, device, batch=24):
    chunks = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start:start+batch].copy()).to(device).permute(0, 3, 1, 2).float().div_(255)
        chunks.append(model(x)[0].flatten(1).cpu().numpy())
    features = np.concatenate(chunks)
    if not np.isfinite(features).all():
        raise ArithmeticError("Nonfinite Inception features.")
    return features


def fid(real, generated):
    """Exact empirical FID trace in sample space, also valid for rank-deficient covariance."""
    # Use double precision for the covariance calculation.
    x = real.astype(np.float64)
    y = generated.astype(np.float64)
    # Keep the mean feature vectors for the location part of FID.
    mean_x, mean_y = x.mean(0), y.mean(0)
    # Center each set and scale it so its Gram matrix represents covariance.
    x = (x-mean_x) / np.sqrt(len(x)-1)
    y = (y-mean_y) / np.sqrt(len(y)-1)
    # Singular values of this sample matrix give the covariance overlap.
    product = linalg.blas.dgemm(1., x, y, trans_b=True)
    overlap = linalg.svdvals(product).sum()
    # Add squared mean distance and covariance traces, then subtract overlap twice.
    return max(0., float(np.square(mean_x-mean_y).sum()+np.square(x).sum()+np.square(y).sum()-2*overlap))


def paired_pair_difference(first, second):
    """Compare the same latents, deleting one seed and all its pairs for each replicate."""
    # Encode every pair's change as -1, 0, or 1.
    difference = second.astype(np.int8)-first.astype(np.int8)
    n = len(difference)
    total = difference.sum()
    # The full symmetric matrix counts each off-diagonal pair twice.
    change = float(total/(n*(n-1)))
    # Remove all pairs that contain the held-out latent seed.
    deleted = (total-2*difference.sum(axis=0))/((n-1)*(n-2))
    # Use the variation across leave-one-seed-out estimates for the standard error.
    standard_error = float(np.sqrt((n-1)*np.square(deleted-deleted.mean()).mean()))
    # Report the normal-approximation 95 percent interval.
    lower, upper = change-1.96*standard_error, change+1.96*standard_error
    return {"difference": change, "ci95_lower": lower, "ci95_upper": upper,
            "method": "paired latent-seed jackknife"}


def paired_near_rate(first, second, threshold):
    a = squareform(pdist(first, metric="cosine") <= threshold)
    b = squareform(pdist(second, metric="cosine") <= threshold)
    return paired_pair_difference(a, b)


def hash_neighborhood(portraits):
    hashes = np.array([difference_hash(Image.fromarray(image)) for image in portraits], dtype=np.uint64)
    nearby = np.bitwise_count(hashes[:, None] ^ hashes[None, :]) <= 3
    np.fill_diagonal(nearby, False)
    return nearby


def quality(out, results, checkpoints, device, *, n, validation, metric_seeds=METRIC_SEEDS):
    from pytorch_fid.inception import InceptionV3

    model = InceptionV3([3]).eval().to(device)
    def reference(split):
        all_images = np.load(out / f"{split}.npy", mmap_mode="r")
        if n > len(all_images):
            raise ValueError(f"Too few reference images in {split}.")
        # Draw a fixed subset without replacement from the requested split.
        order = np.random.default_rng(4110 if split == "test" else 4111).permutation(len(all_images))[:n]
        return all_images[order]

    # Calibrate on validation. Use the fixed approved test subset for final scoring.
    base = reference("val" if validation else "test")
    real = inception_features(model, base, device)
    banks = {}
    if not validation:
        banks["validation_reference"] = reference("val")
    for label, path in checkpoints.items():
        # Load each EMA and use the same latent seeds across checkpoints.
        generator, _ = checkpoint_model(path, device)
        banks[label] = draw(generator, metric_seeds[:n], device)
    embeddings = {arm: inception_features(model, images, device) for arm, images in banks.items()}
    duplicates = repetition_metrics(real, banks, embeddings).set_index("setting")
    records = []
    for arm, features in embeddings.items():
        precision, recall, density, coverage = manifold_metrics(real, features)
        repeat = duplicates.loc[arm]
        records.append({
            "arm": arm, "n": n, "FID_pool3": fid(real, features), "KID": polynomial_mmd(real, features),
            "coverage_k3": coverage, "precision_k3": precision, "recall_k3": recall, "density_k3": density,
            "exact_duplicate_images": int(repeat.exact_duplicates),
            "feature_near_pair_fraction": repeat.close_by_features/repeat.pairs,
            "dhash_near_pair_fraction": repeat.close_by_hash/repeat.pairs,
            "close_by_both_pair_fraction": repeat.close_by_both/repeat.pairs,
            "real_cosine_threshold": repeat.feature_threshold,
        })
    table = pd.DataFrame(records)
    table.to_csv(results / "quality.csv", index=False)
    if not validation:
        threshold = float(duplicates.loc["after", "feature_threshold"])
        contrasts = {f"{arm}_to_after": paired_near_rate(embeddings[arm], embeddings["after"], threshold)
                     for arm in ("before", "control")}
        (results / "repetition-comparisons.json").write_text(json.dumps(contrasts, indent=2)+"\n")
        after_hashes = hash_neighborhood(banks["after"])
        hash_contrasts = {f"{arm}_to_after": paired_pair_difference(hash_neighborhood(banks[arm]), after_hashes)
                          for arm in ("before", "control")}
        (results / "dhash-comparisons.json").write_text(json.dumps(hash_contrasts, indent=2)+"\n")
    print(table.round(5).to_string(index=False), flush=True)
