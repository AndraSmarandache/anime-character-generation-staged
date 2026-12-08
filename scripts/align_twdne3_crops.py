"""Frame full-resolution TWDNEv3 portraits using landmark ranges from training crops."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from scripts.run_anime_unet_heatmaps import load, reviewed_exclusions
from scripts.sample_twdne3 import resize_batch, square_content
from src.face_balance import eye_aligned, face_balance
from src.portrait_grid import labelled_rows


YOLO_SHA256 = "23bbc708146bcbc1c910f00fe152adbc70d7658d875a0121eaf4ee61d978b2c4"
LANDMARK_SHA256 = "e71271376406a743c01528a0460637fcc06e72aeeea583f85007cc72dc8b7a4a"
FACE_CONFIDENCE = .30
EYE_CONFIDENCE = .50


def eye_geometry(points):
    _, (centre, distance, _, _) = eye_aligned(points)
    return torch.cat((centre, distance[:, None]), dim=1)


def fit_ranges(points):
    _, _, valid = face_balance(points)
    unit_points = (points[valid] + 1) / 2
    ranges = torch.quantile(eye_geometry(unit_points), torch.tensor([.1, .9]), dim=0)
    return ranges.numpy(), int(valid.sum())


def reframe(rgb, border, box, points, limits):
    side = rgb.shape[0]
    baseline = border.shape[0]
    origin = (side - baseline) // 2
    eye_geom = eye_geometry(torch.from_numpy(points[None, :, :2].copy()))[0].numpy()
    centre, distance = eye_geom[:2], eye_geom[2]
    before = np.r_[(centre - origin) / baseline, distance / baseline]
    target = np.clip(before, limits[0], limits[1])
    if np.array_equal(before, target):
        return border, (origin, origin, baseline), "In range"
    face_min, face_max = np.clip(box[:4], 0, side).reshape(2, 2)
    minimum = min(side, int(np.ceil(1.15 * (face_max - face_min).max())))
    width = int(np.clip(np.rint(distance / target[2]), max(side // 2, minimum), side))
    lower = np.maximum(0, np.ceil(face_max - width))
    upper = np.minimum(side - width, np.floor(face_min))
    x, y = np.clip(np.rint(centre - target[:2] * width), lower, upper).astype(int)
    label = "Unchanged after limits" if (x, y, width) == (origin, origin, baseline) else "Reframed"
    return rgb[y:y + width, x:x + width], (int(x), int(y), width), label


def decide_crop(rgb, border, detector, landmarks, limits):
    origin = (len(rgb) - len(border)) // 2
    fallback = (origin, origin, len(border))
    bgr = rgb[:, :, ::-1].copy()
    boxes = detector.detect(bgr)
    confident = boxes[np.isfinite(boxes).all(1) & (boxes[:, 4] >= FACE_CONFIDENCE)]
    score = float(boxes[0, 4]) if len(boxes) else 0.
    if len(confident) != 1:
        reason = "Multiple confident faces" if len(confident) else "No confident box"
        return border, fallback, reason, score, np.nan
    box = confident[0]
    points = landmarks.detect(bgr, box)[0]
    eyes = float(points[11:23, 2].mean())
    if not np.isfinite(points).all() or eyes < EYE_CONFIDENCE:
        return border, fallback, "Uncertain landmarks", float(box[4]), eyes
    _, _, valid = face_balance(torch.from_numpy(points[None, :, :2].copy()) * (2 / len(border)))
    if not valid.item():
        return border, fallback, "Invalid point layout", float(box[4]), eyes
    crop, bounds, reason = reframe(rgb, border, box, points, limits)
    return crop, bounds, reason, float(box[4]), eyes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--reviewed-exclusions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for name, digest in (("yolov3.safetensors", YOLO_SHA256), ("model.safetensors", LANDMARK_SHA256)):
        with (args.detector / name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != digest:
                parser.error(f"unexpected detector hash for {name}")
    sys.path.insert(0, str(args.detector / "deps"))
    from anime_face_detector._face import load_face_detector
    from anime_face_detector._landmark import load_landmark_model

    root = Path(__file__).resolve().parents[1]
    _, train_points = load(root, exclude_paths=reviewed_exclusions(args.reviewed_exclusions), splits=("train",))["train"]
    limits, training_count = fit_ranges(train_points)
    detector = load_face_detector("yolov3", args.detector / "yolov3.safetensors", args.device)
    landmarks = load_landmark_model(args.detector / "model.safetensors", args.device)
    with np.load(args.native, allow_pickle=False) as source:
        portraits, seed = source["images"], int(source["seed"])
    if portraits.dtype != np.uint8 or portraits.shape[1:] != (512, 512, 3) or len(portraits) < 8:
        parser.error("expected at least eight 512 px uint8 RGB source portraits")

    border = [square_content(rgb) for rgb in portraits]
    rows, crops = [], []
    for index, (rgb, initial) in enumerate(zip(portraits, border, strict=True)):
        crop, (x, y, width), reason, score, eyes = decide_crop(rgb, initial, detector, landmarks, limits)
        crops.append(crop)
        rows.append((index, reason, len(initial), x, y, width, score, eyes))
    before, after = resize_batch(border), resize_batch(crops)
    table = pd.DataFrame(rows, columns=["index", "outcome", "border_width", "x", "y", "width", "box_score", "eye_score"])
    table["changed"] = np.any(before != after, axis=(1, 2, 3))
    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / "crops.csv", index=False)
    info = {"source_seed": seed, "device": args.device, "training_count": training_count, "quantiles": [.1, .9],
            "eye_geometry": ["centre_x", "centre_y", "distance"], "ranges": limits.tolist(),
            "face_confidence": FACE_CONFIDENCE, "eye_confidence": EYE_CONFIDENCE,
            "yolo_sha256": YOLO_SHA256, "landmark_sha256": LANDMARK_SHA256}
    (args.out / "geometry.json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez_compressed(args.out / "portraits.npz", images=after, seed=seed)
    labelled_rows([("Border crop", before[:8]), ("Learned crop range", after[:8])], args.out / "comparison.png", scale=2)
    print(table.outcome.value_counts().to_string())


if __name__ == "__main__":
    main()
