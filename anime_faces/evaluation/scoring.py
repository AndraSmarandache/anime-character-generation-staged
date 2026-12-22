"""Landmark extraction, local clarity, and automated paired comparisons."""

import sys

import numpy as np
import pandas as pd
import torch

from anime_faces.data.detectors import DETECTOR, detect
from anime_faces.models.native_gan import BLIND_SEEDS
from anime_faces.paths import digest
from anime_faces.structure.geometry import excess, measure_geometry

LANDMARKS_SHA = "e71271376406a743c01528a0460637fcc06e72aeeea583f85007cc72dc8b7a4a"
BLIND_RANDOM = 26120255


@torch.inference_mode()
def hrnet_measure(images, device, boxes, batch=8):
    sys.path.insert(0, str(DETECTOR / "deps"))
    import cv2
    from anime_face_detector import _landmark as hrnet

    weights = DETECTOR / "model.safetensors"
    if digest(weights) != LANDMARKS_SHA:
        raise ValueError("Unexpected independent landmark model weights.")
    model = hrnet.load_landmark_model(weights, device=device)
    records = []
    means = torch.tensor(hrnet.IMAGE_MEAN)[None, :, None, None]
    stds = torch.tensor(hrnet.IMAGE_STD)[None, :, None, None]
    for start in range(0, len(images), batch):
        centers, scales, crops = [], [], []
        for image, box in zip(images[start:start+batch], boxes[start:start+batch], strict=True):
            if not np.isfinite(box).all():
                box = np.array([6.4, 6.4, 57.6, 57.6], dtype=np.float32)
            center, scale = hrnet.bbox_xywh2cs(hrnet.bbox_xyxy2xywh(box[None])[0], aspect_ratio=1.,
                                               padding=hrnet.BBOX_PADDING)
            transform = hrnet.get_affine_transform(center, scale, 0, hrnet.IMAGE_SIZE)
            centers.append(center)
            scales.append(scale)
            crops.append(cv2.warpAffine(image, transform, hrnet.IMAGE_SIZE, flags=cv2.INTER_LINEAR))
        pixels = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div_(255)
        maps = model._heatmaps(((pixels-means)/stds).to(device), True)
        points, conf = hrnet.keypoints_from_heatmaps(maps, np.asarray(centers), np.asarray(scales),
                                                      post_process=hrnet.HEAD_TEST_CFG["post_process"],
                                                      kernel=hrnet.HEAD_TEST_CFG["modulate_kernel"])
        records.append(np.concatenate((points, conf), axis=-1))
    data = torch.from_numpy(np.concatenate(records)).float()
    return data[:, :, :2].div(32).sub(1), data[:, :, 2]


def face_extract(images, device):
    boxes = detect(images, device)
    corners = boxes[["x0", "y0", "x1", "y1"]].to_numpy(dtype=np.float32)
    points, confidence = hrnet_measure(images, device, corners)
    strong = (boxes.faces.eq(1) & boxes.face_score.ge(.82) &
              (boxes.x1-boxes.x0).ge(29) & (boxes.y1-boxes.y0).ge(29)).to_numpy()
    confidence = confidence.clamp(0, 1)
    groups = torch.stack((confidence[:, 0:5].mean(1), confidence[:, 11:17].mean(1),
                          confidence[:, 17:23].mean(1), confidence[:, 24:28].mean(1)), dim=1)
    return points, groups, strong, boxes.face_score.to_numpy()


def line_clarity(images, points):
    """Measure contrast-normalized local gradient energy in the eyes and mouth."""
    gray = torch.from_numpy(images.astype(np.float32)) @ torch.tensor([.299, .587, .114])
    centers = ((points[:, [11, 13, 17, 19, 24, 26]].reshape(-1, 3, 2, 2).mean(2)+1)*.5*64)
    centers = centers.round().long().clamp(6, 57)
    delta = torch.arange(-6, 7)
    i = torch.arange(len(gray))[:, None, None, None]
    patches = gray[i, centers[..., 1, None, None]+delta[None, None, :, None],
                   centers[..., 0, None, None]+delta[None, None, None, :]]
    sd = patches.std((-2,-1), correction=0).clamp_min(3.)
    horizontal = torch.diff(patches, dim=-1).square().mean((-2,-1))
    vertical = torch.diff(patches, dim=-2).square().mean((-2,-1))
    return ((horizontal+vertical).sqrt()/sd).mean(1).numpy()


def score_batch(images, observations, calibration):
    points, conf, single, face_score = observations
    yaw, geometry, eye, valid, opened = measure_geometry(points)
    edges, face_bounds, eye_bounds, clarity_bounds = calibration
    bins = torch.bucketize(yaw, edges)
    face_error = excess(geometry, face_bounds[bins]).numpy()
    eye_low, eye_high = eye_bounds[bins].unbind(dim=1)
    eye_components = (eye-eye.clamp(min=eye_low,max=eye_high)).abs().numpy()
    eye_error = eye_components.mean(1)
    clarity = line_clarity(images, points)
    lo, hi = clarity_bounds
    clarity_error = (np.maximum(lo-clarity, 0) + np.maximum(clarity-hi, 0)) / max(hi-lo, 1e-4)
    confidence = conf.mean(1).numpy()
    usable = single & valid.numpy() & (conf.min(1).values.numpy() >= .30)
    # Distinct geometry, component-detection confidence and local line measures.
    # This ordinal score only ranks the inputs to the frozen blind evaluator.
    score = confidence - 2*face_error - .15*clarity_error
    return pd.DataFrame(dict(
        single_face=single, face_score=face_score, usable=usable, yaw=yaw.numpy(),
        geometry_excess=face_error, eyes_open=opened.numpy(), eye_excess=eye_error, confidence=confidence,
        eye_width_excess=eye_components[:,0], eye_aperture_excess=eye_components[:,1],
        eye_left_confidence=conf[:, 1].numpy(), eye_right_confidence=conf[:, 2].numpy(),
        mouth_confidence=conf[:, 3].numpy(), clarity=clarity, clarity_deviation=clarity_error, score=score,
    ))


def bootstrap(delta, seed=261218):
    if not len(delta):
        return [None, None, None]
    random = np.random.default_rng(seed)
    means = delta[random.integers(len(delta), size=(5000, len(delta)))].mean(1)
    return [float(delta.mean()), *map(float, np.quantile(means, [.025,.975]))]


def blind_comparison(banks, scores, first, second, destination, seeds=BLIND_SEEDS):
    rng = np.random.default_rng(BLIND_RANDOM)
    order = rng.permutation(len(seeds))
    second_on_left = rng.permutation(np.repeat([True, False], len(order)//2))
    names = np.where(second_on_left[:, None], [second, first], [first, second])
    blinded = np.stack([
        [banks[label][i] for label in pair]
        for i, pair in zip(order, names, strict=True)
    ])
    np.save(destination / "blind-pairs.npy", blinded, allow_pickle=False)
    left = pd.DataFrame([scores[pair[0]].iloc[i] for i, pair in zip(order, names, strict=True)])
    right = pd.DataFrame([scores[pair[1]].iloc[i] for i, pair in zip(order, names, strict=True)])
    left.reset_index(drop=True, inplace=True)
    right.reset_index(drop=True, inplace=True)
    margin = .025
    a, b = left.usable.to_numpy(), right.usable.to_numpy()
    change = right.score.to_numpy()-left.score.to_numpy()
    outcome = np.select(
        [a & ~b, b & ~a, a & b & (change < -margin), a & b & (change > margin)],
        ["A", "B", "A", "B"], default="equal",
    )
    manifest = pd.concat([left.add_prefix("A_"), right.add_prefix("B_")], axis=1)
    manifest.insert(0, "blind_id", np.arange(1, len(order)+1))
    manifest["winner"] = outcome
    manifest.to_csv(destination / "blind-scores.csv", index=False)
    pd.DataFrame({"blind_id": manifest.blind_id, "seed": np.asarray(seeds)[order],
                  "A": names[:, 0], "B": names[:, 1]}).to_csv(destination / "blind-key.csv", index=False)
    decoded = np.where(outcome == "equal", "equal", np.where(outcome == "A", names[:, 0], names[:, 1]))
    a, b = scores[first], scores[second]
    matched = a.usable & b.usable
    frontal = matched & a.yaw.abs().le(.15) & b.yaw.abs().le(.15)
    matched_pose = matched & (b.yaw-a.yaw).abs().le(.06)
    eyes = frontal & a.eyes_open & b.eyes_open
    return dict(
        first=first, second=second, n=len(order),
        first_wins=int((decoded == first).sum()), second_wins=int((decoded == second).sum()),
        equal=int((decoded == "equal").sum()), both_usable=int(matched.sum()),
        first_usable=int(a.usable.sum()), second_usable=int(b.usable.sum()),
        first_mean_abs_yaw=float(a.yaw[a.usable].abs().mean()) if a.usable.any() else None,
        second_mean_abs_yaw=float(b.yaw[b.usable].abs().mean()) if b.usable.any() else None,
        first_mean_geometry=float(a.geometry_excess[a.usable].mean()) if a.usable.any() else None,
        second_mean_geometry=float(b.geometry_excess[b.usable].mean()) if b.usable.any() else None,
        geometry_delta_and_ci95=bootstrap((b.geometry_excess-a.geometry_excess)[matched].to_numpy()),
        similar_yaw_pairs=int(matched_pose.sum()),
        similar_yaw_geometry_delta_and_ci95=bootstrap((b.geometry_excess-a.geometry_excess)[matched_pose].to_numpy()),
        near_frontal_pairs=int(frontal.sum()),
        near_frontal_geometry_delta_and_ci95=bootstrap((b.geometry_excess-a.geometry_excess)[frontal].to_numpy()),
        confidence_delta_and_ci95=bootstrap((b.confidence-a.confidence)[matched].to_numpy()),
        clarity_deviation_delta_and_ci95=bootstrap((b.clarity_deviation-a.clarity_deviation)[matched].to_numpy()),
        near_frontal_open_eyes=int(eyes.sum()),
        eye_delta_and_ci95=bootstrap((b.eye_excess-a.eye_excess)[eyes].to_numpy()),
        eye_width_delta_and_ci95=bootstrap((b.eye_width_excess-a.eye_width_excess)[eyes].to_numpy()),
        eye_aperture_delta_and_ci95=bootstrap((b.eye_aperture_excess-a.eye_aperture_excess)[eyes].to_numpy()),
        win_fraction_delta_and_ci95=bootstrap((decoded == second).astype(float)-(decoded == first)),
    )
