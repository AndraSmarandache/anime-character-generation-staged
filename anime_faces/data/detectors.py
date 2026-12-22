"""Pinned anime face detection and semantic segmentation adapters."""

from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from anime_faces.paths import ARTIFACT_ROOT, digest

DETECTOR = ARTIFACT_ROOT / "outputs/resolution64/study/landmark-detector-external"
RUNTIME = ARTIFACT_ROOT / ".runtime/direct-anatomy64"
BOXES = ["faces", "face_score", "x0", "y0", "x1", "y1"]
REGIONS = ["face", "skin", "clothing", "lower_skin"]


@torch.inference_mode()
def detect(images, device, batch=24):
    sys.path.insert(0, str(DETECTOR / "deps"))
    from anime_face_detector._face import load_face_detector

    model = load_face_detector("yolov3", str(DETECTOR / "yolov3.safetensors"), device=device)
    canvas = 192
    meta = {"scale_factor": np.full(4, canvas / 64, dtype=np.float32)}
    records = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start:start+batch].copy()).to(device).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, (canvas, canvas), mode="bilinear", align_corners=False)
        logits = model.bbox_head(model.neck(model.backbone(x)))[0]
        for boxes, _ in model.bbox_head.get_bboxes([x.cpu() for x in logits], [meta] * len(x), rescale=True):
            confident = boxes[boxes[:, 4] >= .65]
            if len(confident):
                x0, y0, x1, y1, score = confident[0].tolist()
                records.append((len(confident), score, x0, y0, x1, y1))
            else:
                records.append((0, 0., np.nan, np.nan, np.nan, np.nan))
        if start % 600 == 0:
            print(f"Detector {min(start+batch, len(images))}/{len(images)}", flush=True)
    return pd.DataFrame(records, columns=BOXES)


def segmentation_model(device):
    source = "https://raw.githubusercontent.com/siyeong0/Anime-Face-Segmentation/7107bfc64610cec5b9e64a2c16a4f011b5f513e5/"
    local = RUNTIME / "anime-segmentation"
    local.mkdir(parents=True, exist_ok=True)
    assets = {
        "network.py": "6fdb6278788156000a24e69f963eee2926698421c031479ae465704a4033412a",
        "model/UNet.pth": "96c2a509b3eb1b2083b5384bbc30808dc205f370c513ee930e644edc0ea4688d",
    }
    for remote, fingerprint in assets.items():
        path = local / Path(remote).name
        if not path.exists():
            with urlopen(source + remote, timeout=30) as response:
                data = response.read()
            if sha256(data).hexdigest() != fingerprint:
                raise ValueError(f"Unexpected download for {remote}")
            path.write_bytes(data)
        if digest(path) != fingerprint:
            raise ValueError(f"Unexpected parser input: {path}")
    network = local / "network.py"
    modules = {}
    # The complete checkpoint supplies the MobileNet encoder weights.
    architecture = network.read_text().replace("weights=MobileNet_V2_Weights.IMAGENET1K_V1", "weights=None")
    exec(compile(architecture, str(network), "exec"), modules)
    model = modules["UNet"]()
    model.load_state_dict(torch.load(local / "UNet.pth", map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def parse_regions(images, device, batch=24):
    parser = segmentation_model(device)
    parts = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start:start+batch].copy()).to(device).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False)
        mask = F.avg_pool2d(parser(x), 4).argmax(1).cpu().byte().numpy()
        # Pinned parser classes 2–4 are the facial skin, eyes and mouth.
        parts.append(pd.DataFrame(dict(
            face=np.isin(mask, [2,3,4]).mean((1,2)), skin=(mask == 5).mean((1,2)),
            clothing=(mask == 6).mean((1,2)), lower_skin=(mask[:, 42:, :] == 5).sum((1,2))/4096,
        )))
        if start % 600 == 0:
            print(f"Parser {min(start+batch, len(images))}/{len(images)}", flush=True)
    return pd.concat(parts, ignore_index=True)[REGIONS]
