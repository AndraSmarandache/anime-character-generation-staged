"""Audit the full native anime archive population and export the clean GAN splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

from anime_faces.paths import ARTIFACT_ROOT

from hashlib import sha256
from anime_faces.data.detectors import BOXES, DETECTOR, REGIONS, detect, parse_regions
from anime_faces.paths import available_device, digest


ROOT = ARTIFACT_ROOT
OUT = ROOT / "runs/clean-gan-anatomy"
PREP = ROOT / "data/prepared64"
OLD = ROOT / "runs/direct-anatomy64"
RATINGS = ROOT / "runs/anatomy64/dataset-screen-full-reviewed.csv"
SPLITS = ("train", "val", "test")


def read_pinned(path, fingerprint):
    if digest(path) != fingerprint:
        raise ValueError(f"Unexpected data fingerprint for {path}")
    return pd.read_csv(path)


def pixels_for(rows, arrays):
    return np.stack([arrays[row.split][row.split_index] for row in rows.itertuples()])


def draw_examples(out, table, arrays):
    accepted = table.query('split == "train" and keep')
    random = accepted.sample(48, random_state=8616)
    borderline = accepted.sort_values("body_fraction", ascending=False).head(32)
    borderline = pd.concat([borderline, accepted.nsmallest(16, "face")]).drop_duplicates("rgb_sha256")
    for name, pack in (("random", random), ("framing-boundary", borderline)):
        tile, columns = 106, 8
        sheet = Image.new("RGB", (columns * tile, ((len(pack)+columns-1)//columns)*(tile+18)), "#f0eee9")
        labels = ImageDraw.Draw(sheet)
        for i, row in enumerate(pack.itertuples(index=False)):
            x, y = (i % columns)*tile, (i // columns)*(tile+18)
            labels.text((x+4, y+1), f"{row.split_index}  {row.body_fraction:.2f}", fill="#17181a")
            crop = Image.fromarray(arrays[row.split][row.split_index]).resize((tile,tile), Image.Resampling.NEAREST)
            sheet.paste(crop, (x, y+17))
        sheet.save(out / f"audit-{name}.png")
        pack[["split", "split_index", "path", "rgb_sha256"]].to_csv(out / f"audit-{name}.csv", index=False)


def prepare(out):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    # Start from the shared native split and its frozen duplicate groups.
    manifest = pd.read_csv(ROOT / "data/prepared/manifest.csv")
    if len(manifest) != 17029 or not manifest.rgb_sha256.is_unique or manifest.groupby("group").split.nunique().max() != 1:
        raise ValueError("Expected 17,029 unique native images in disjoint duplicate groups.")
    # Keep original array positions so filtering preserves split order.
    manifest["split_index"] = manifest.groupby("split").cumcount()
    keys = ["path", "split", "group", "rgb_sha256", "split_index"]
    # Load the pinned content table and verify that it covers those exact rows.
    ratings = read_pinned(RATINGS, "cbce78de61d529f17d382ff976fe328846fa3484a7f5cb2ff02ddce7fd22449f")
    if set(map(tuple, manifest[keys].to_numpy())) != set(map(tuple, ratings[keys].to_numpy())):
        raise ValueError("Cached content ratings do not cover the complete native manifest.")
    arrays = {}
    for split in SPLITS:
        # Check the on-disk RGB array against the manifest in its saved order.
        images = np.load(PREP / f"{split}.npy", mmap_mode="r", allow_pickle=False)
        rows = manifest.loc[manifest.split.eq(split)]
        if images.shape != (len(rows), 64, 64, 3) or images.dtype != np.uint8:
            raise ValueError(f"Unexpected native RGB array for {split}")
        if [sha256(b"(64, 64):" + crop.tobytes()).hexdigest() for crop in images] != rows.rgb_sha256.tolist():
            raise ValueError(f"RGB fingerprints failed for {split}")
        arrays[split] = images

    reviewed = read_pinned(OLD / "tight-framing-reviewed/all-crop-visual-review.csv",
                           "d89b92f5f67f598ae960853c68dc075418633289568267933be151a96c40fdaf")
    table = ratings[keys+["safe", "r15", "r18", "previous_exclusion", "manual_exclusion"]].copy()
    # Combine recorded exclusions and the prior visual-review decisions.
    table["known_exclusion"] = table.previous_exclusion | table.manual_exclusion | table.rgb_sha256.isin(
        reviewed.loc[~reviewed.approved, "rgb_sha256"]
    )
    # Screen content before asking whether the face is well framed.
    table["content_ok"] = table.safe.ge(.85) & table.r18.le(.06)
    wants_boxes = table.content_ok & ~table.known_exclusion
    old_boxes = read_pinned(OLD / "face-crop-candidates.csv",
                            "6691fab43ede8470cca3df72401ac4254fa70671012ce7331ca5a603621db6c8")
    # Match cached detections by pixel identity and score only eligible gaps.
    table = table.join(old_boxes.set_index("rgb_sha256")[BOXES], on="rgb_sha256", validate="one_to_one")
    pending = wants_boxes & table.faces.isna()
    print(f"Content pass: {table.content_ok.sum()}/{len(table)}; new detections: {pending.sum()}", flush=True)
    device = available_device()
    if pending.any():
        path = out / "new-detector-scores.csv"
        # Preserve the identity order used to build the detector batch.
        ids = table.loc[pending, "rgb_sha256"].to_numpy()
        if path.exists():
            boxes = pd.read_csv(path)
        else:
            if digest(DETECTOR / "yolov3.safetensors") != "23bbc708146bcbc1c910f00fe152adbc70d7658d875a0121eaf4ee61d978b2c4":
                raise ValueError("Unexpected face detector weights")
            # Score only the missing crops with the pinned face detector weights.
            boxes = detect(pixels_for(table.loc[pending], arrays), device).assign(rgb_sha256=ids)
            boxes.to_csv(path, index=False)
        if not np.array_equal(boxes.rgb_sha256, ids):
            raise ValueError(f"New detector cache does not match pending identities: {path}")
        table.loc[pending, BOXES] = boxes[BOXES].to_numpy()
    # Compute face box centers to check placement in the 64 px crop.
    cx, cy = (table.x0+table.x1)*.5, (table.y0+table.y1)*.5
    # Require one confident face of sufficient size near the center.
    table["face_ok"] = (table.faces.eq(1) & table.face_score.ge(.82) &
                        (table.x1-table.x0).ge(29) & (table.y1-table.y0).ge(29) &
                        cx.between(16,48) & cy.between(16,49) & table.y1.ge(43))

    segments = read_pinned(OLD / "parsed-framing-scores.csv",
                           "f3dc68bb9b64a2ae8534c898c5e0f6a073edb32fd953a91ca088cbd22f38e00b")
    table = table.join(segments.set_index("rgb_sha256")[REGIONS], on="rgb_sha256", validate="one_to_one")
    # Run new segmentation only after the content and single-face checks pass.
    pending = wants_boxes & table.face_ok & table.face.isna()
    print(f"Face pass: {(wants_boxes & table.face_ok).sum()}; new segmentations: {pending.sum()}", flush=True)
    if pending.any():
        path = out / "new-segmentation-scores.csv"
        ids = table.loc[pending, "rgb_sha256"].to_numpy()
        if path.exists():
            regions = pd.read_csv(path)
        else:
            regions = parse_regions(pixels_for(table.loc[pending], arrays), device).assign(rgb_sha256=ids)
            regions.to_csv(path, index=False)
        if not np.array_equal(regions.rgb_sha256, ids):
            raise ValueError(f"New segmentation cache does not match pending identities: {path}")
        table.loc[pending, REGIONS] = regions[REGIONS].to_numpy()
    # Use clothing and lower-frame skin as indicators of body-dominant crops.
    table["body_fraction"] = table.clothing + table.lower_skin
    # Keep crops with enough face area and limited body or skin area.
    table["framing_ok"] = (table.face.ge(.12) & table.skin.le(.11) &
                           table.lower_skin.le(.10) & table.body_fraction.le(.27))
    # A portrait must pass content, exclusion, box, and segmentation checks.
    table["keep"] = wants_boxes & table.face_ok & table.framing_ok
    # Record the first reason a crop was excluded.
    table["decision"] = np.select(
        [table.known_exclusion, ~table.content_ok, ~table.face_ok, ~table.framing_ok],
        ["reviewed exclusion", "content", "single-face framing", "body or weak face segmentation"], default="keep")
    for split in SPLITS:
        # Keep each accepted portrait in its original split and row order.
        selected = table.query("split == @split and keep")
        np.save(out / f"{split}.npy", arrays[split][selected.split_index.to_numpy()], allow_pickle=False)
    table.to_csv(out / "dataset-audit.csv", index=False)
    # Count kept and rejected crops by split and reason.
    counts = pd.crosstab(table.split, table.decision)
    counts.to_csv(out / "dataset-counts.csv")
    print(counts.to_string(), flush=True)
    draw_examples(out, table, arrays)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    prepare(cli.parse_args().out)


if __name__ == "__main__":
    main()
