"""Inspect the outer Kaggle folder and prepare leakage-aware image splits."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import laplace


def read_image(archive, name):
    with Image.open(BytesIO(archive.read(name))) as image:
        return image.copy()


def difference_hash(image):
    # Encode horizontal brightness changes as 64 bits.
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    # Each row has eight comparisons of the right pixel against its left neighbor.
    bits = np.packbits(small[:, 1:] > small[:, :-1])
    # Pack the eight bytes into one integer for fast comparisons.
    return int.from_bytes(bits.tobytes(), "big")


def near_groups(hashes, max_distance=3):
    """Group connected 64-bit dHashes at distance 0 to 3 via four exact bands."""
    if not 0 <= max_distance <= 3:
        raise ValueError("Four bands cover Hamming distances up to three.")
    # Start with every hash in its own group.
    parent = list(range(len(hashes)))
    # Index previously seen image IDs by band position and band value.
    buckets = defaultdict(list)

    def root(i):
        # Follow parent links until reaching the group's representative.
        while parent[i] != i:
            # Shorten the path so later lookups take fewer hops.
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, value in enumerate(hashes):
        # Up to three bit changes leave at least one of the four bands intact.
        bands = [(j, (value >> (16 * j)) & 65535) for j in range(4)]
        # Only check earlier hashes that share at least one band exactly.
        candidates = {k for band in bands for k in buckets[band]}
        for k in candidates:
            # XOR marks the differing bits. Count them to get the distance.
            if (hashes[k] ^ value).bit_count() <= max_distance:
                # Merge linked near-duplicates into one group.
                parent[root(i)] = root(k)
        for band in bands:
            # Add this image to the four band buckets for later lookups.
            buckets[band].append(i)
    # Resolve each group after all near-duplicate links have been processed.
    return [root(i) for i in range(len(hashes))]


def prepare(archive_path, files, out, size=32, seed=28):
    """Decode every outer file, keep exact RGB representatives and group similar images."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, clean, hashes, corrupt = [], [], [], []
    seen = {}
    histogram = np.zeros((3, 256), dtype=np.int64)
    with ZipFile(archive_path) as archive:
        # Process file names in a fixed order so representatives are repeatable.
        for name in sorted(files):
            try:
                image = read_image(archive, name)
            except (OSError, ValueError) as error:
                # Record unreadable files in the audit and move to the next file.
                corrupt.append((name, type(error).__name__))
                continue
            # Use canonical RGB pixels for exact identity and gray for diagnostics.
            rgb = image.convert("RGB")
            a = np.asarray(rgb)
            gray = np.asarray(rgb.convert("L"), dtype=np.float32)
            # Deduplicate decoded pixels before cropping or resizing.
            key = sha256(f"{rgb.size}:".encode() + a.tobytes()).hexdigest()
            if key not in seen:
                # Assign a new ID only to the first file with these exact pixels.
                seen[key] = len(clean)
                # Keep the resized portrait and its hash in the same ID order.
                clean.append(np.asarray(ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS)))
                hashes.append(difference_hash(rgb))
            for c in range(3):
                # Count the original pixel intensities separately for R, G, and B.
                histogram[c] += np.bincount(a[:, :, c].ravel(), minlength=256)
            # Record path, identity, brightness, and a simple sharpness measure.
            rows.append((name, image.width, image.height, image.mode, key, seen[key],
                         float(gray.mean()), float(laplace(gray, mode="reflect").var())))
    audit = pd.DataFrame(rows, columns=["path", "width", "height", "mode", "rgb_sha256",
                                        "image_id", "luminance", "laplacian_variance"])
    # Keep one row per exact image in the manifest used for splitting.
    manifest = audit.drop_duplicates("image_id").copy().reset_index(drop=True)
    # Give linked near-copies the RGB fingerprint of their group representative.
    group_roots = near_groups(hashes)
    manifest["group"] = [manifest.at[i, "rgb_sha256"] for i in group_roots]
    # Shuffle whole groups so near-duplicates stay in the same split.
    groups = sorted(set(manifest.group))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    # Set cutoffs for about 80 percent train and 10 percent each validation and test.
    a, b = int(.8 * len(groups)), int(.9 * len(groups))
    split = {g: s for s, group_list in zip(("train", "val", "test"),
                                            (groups[:a], groups[a:b], groups[b:])) for g in group_list}
    # Map the group assignment back to every image in that group.
    manifest["split"] = manifest.group.map(split)
    images = np.stack(clean)
    for label, part in manifest.groupby("split", sort=True):
        # Select rows by ID so the array order matches the manifest.
        np.save(out / f"{label}.npy", images[part.image_id.to_numpy()])
    audit.to_csv(out / "audit.csv", index=False)
    manifest.to_csv(out / "manifest.csv", index=False)
    errors = pd.DataFrame(corrupt, columns=["path", "error"])
    errors.to_csv(out / "corrupt.csv", index=False)
    return audit, manifest, histogram, errors


def restore_native_splits(archive_path, prepared, out):
    """Recover 64 px RGB images in the exact order of the saved 32 px splits."""
    prepared = Path(prepared)
    out = Path(out)
    # Reuse the original manifest so native crops inherit the same split labels.
    manifest = pd.read_csv(prepared / "manifest.csv")
    if (
        set(manifest.split) != {"train", "val", "test"}
        or not manifest.image_id.is_unique
        or manifest.groupby("group").split.nunique().max() != 1
    ):
        raise ValueError("The manifest must have unique images and disjoint split groups.")

    splits = {}
    with ZipFile(archive_path) as archive:
        for label, part in manifest.groupby("split", sort=True):
            # Read the saved 32 px split as the reference for row-by-row checks.
            previous = np.load(prepared / f"{label}.npy", mmap_mode="r")
            if previous.shape != (len(part), 32, 32, 3):
                raise ValueError(f"The saved {label} split does not match the manifest.")
            native = np.empty((len(part), 64, 64, 3), dtype=np.uint8)
            for i, row in enumerate(part.itertuples(index=False)):
                # Recover the exact source crop named by this manifest row.
                image = read_image(archive, row.path).convert("RGB")
                digest = sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest()
                # Both the native dimensions and identity must match.
                if image.size != (64, 64) or digest != row.rgb_sha256:
                    raise ValueError(f"Archive image does not match the manifest: {row.path}")
                # Verify that this 64 px crop reproduces the saved 32 px row.
                reduced = ImageOps.fit(image, (32, 32), method=Image.Resampling.LANCZOS)
                if not np.array_equal(reduced, previous[i]):
                    raise ValueError(f"Archive image does not match saved {label} row {i}.")
                # Save the original 64 px pixels at the verified row index.
                native[i] = np.asarray(image)
            splits[label] = native

    out.mkdir(parents=True, exist_ok=True)
    for label, images in splits.items():
        np.save(out / f"{label}.npy", images)
    return {label: len(images) for label, images in splits.items()}
