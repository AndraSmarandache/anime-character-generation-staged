"""Read an independently sourced LFPW test subset for the structural audit."""
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from tarfile import open as open_tar
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch


EYES = np.arange(36, 48).reshape(2, 6)
NOSE = 30


def grayscale_hash(photo):
    shape = np.asarray(photo.shape, dtype="<i8")
    digest = sha256(shape.tobytes())
    digest.update(photo.tobytes())
    return digest.digest()


def eye_geometry(points):
    eyes = points[EYES]
    centres = eyes.mean(1)
    axis = centres[1] - centres[0]
    gap = np.linalg.norm(axis)
    upper = eyes[:, 1:3].mean(1)
    lower = eyes[:, 4:6].mean(1)
    width = np.linalg.norm(eyes[:, 0] - eyes[:, 3], axis=1)
    aperture = np.linalg.norm(upper - lower, axis=1) / width.clip(1e-6)
    turn = np.dot(points[NOSE] - centres.mean(0), axis) / max(gap, 1e-6)**2
    eligible = axis[0] > 0 and gap >= 18 and aperture.min() >= .15 and abs(turn) <= .2
    return eligible, centres


def test_files(archive):
    if archive.suffix == ".zip":
        with ZipFile(archive) as source:
            return {PurePosixPath(item.filename): source.read(item) for item in source.infolist() if not item.is_dir()}
    files = {}
    with open_tar(archive, "r|gz") as source:
        for item in source:
            name = PurePosixPath(item.name)
            in_test_split = name.parent.parts[-2:] == ("lfpw", "testset")
            if files and not in_test_split:
                break
            if in_test_split and item.isfile() and not name.stem.endswith("_mirror"):
                files[PurePosixPath(name.name)] = source.extractfile(item).read()
    return files


def lfpw_test(archive, excluded_hashes):
    eligible, duplicates = [], 0
    files = test_files(archive)
    annotations = sorted(name for name in files if name.suffix == ".pts" and not name.stem.endswith("_mirror"))
    originals = {name.with_suffix(""): name for name in files if name.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if len(annotations) != 224 or any(name.with_suffix("") not in originals for name in annotations):
        raise ValueError("Expected the 224 annotated original LFPW test images from the Dlib distribution")
    for label in annotations:
        text = files[label].decode("ascii")
        payload = text.split("{", 1)[1].split("}", 1)[0]
        points = np.fromstring(payload, sep=" ").reshape(-1, 2)
        if points.shape != (68, 2) or not np.isfinite(points).all():
            raise ValueError(f"Invalid 68-point annotation in {label.name}")
        with Image.open(BytesIO(files[originals[label.with_suffix("")]])) as image:
            photo = np.array(image.convert("L"))
        if grayscale_hash(photo) in excluded_hashes:
            duplicates += 1
            continue
        accepted, centres = eye_geometry(points)
        height, width = photo.shape
        if accepted and np.all((centres >= .5) & (centres <= [width + .5, height + .5])):
            coords = (centres - .5) * 2 / [width, height] - 1  # 300-W stores one-based pixel centres
            eligible.append((photo, coords))

    print(f"LFPW test: {len(eligible)}/{len(annotations)} eligible, {duplicates} identical COFW images excluded.", flush=True)
    yield len(eligible), len(annotations)
    for photo, coords in eligible:
        image = torch.from_numpy(photo).float().div(127.5).sub(1)[None, None]
        yield image, torch.as_tensor(coords, dtype=image.dtype)[None]
