"""Draw from the published 512 px TWDNEv3 ONNX generator and resize to 64 px."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.portrait_grid import labelled_rows


TWDNE3_SHA256 = "0bbb5db55f2010bf76f74075f53a9db979a921276faa589731ee9d61c6e77713"


def square_content(image):
    """Trim paired black padding, then take a centred square."""
    dark = (image <= 8).all(axis=2)
    rows = dark.mean(axis=1) >= .98
    columns = dark.mean(axis=0) >= .98
    margin = [int(np.flatnonzero(~edge)[0]) if not edge.all() else 0
              for edge in (rows, rows[::-1], columns, columns[::-1])]
    top, bottom, left, right = margin
    trim_y, trim_x = min(top, bottom, 128), min(left, right, 128)
    if max(trim_y, trim_x) < 4:
        return image
    trim = max(trim_y, trim_x)
    return image[trim:-trim, trim:-trim]


def resize_batch(images):
    return np.stack([np.asarray(Image.fromarray(rgb).resize((64, 64), Image.Resampling.LANCZOS)) for rgb in images])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--psi", type=float, default=1.)
    parser.add_argument("--omit-native", action="store_true", help="save just the 64 px arrays for a larger pool")
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.psi <= 1:
        parser.error("use a positive count and psi between 0 and 1")

    with args.checkpoint.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != TWDNE3_SHA256:
        parser.error("expected the published TWDNEv3 ONNX checkpoint")

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(args.checkpoint), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(args.seed)
    latents = rng.standard_normal((args.count, 1, 512), dtype=np.float32)
    psi = np.array(args.psi, dtype=np.float32)
    native = []
    for latent in latents:
        rgb, = session.run(["images"], {"latents": latent, "truncation": psi})
        if rgb.shape != (1, 3, 512, 512) or not np.isfinite(rgb).all():
            raise ValueError("expected one finite 512 px NCHW RGB portrait")
        rgb = ((rgb[0].transpose(1, 2, 0) + 1) * 127.5).round()  # map -1 to 0 and 1 to 255
        native.append(rgb.clip(0, 255).astype(np.uint8))
    images = resize_batch(native)
    cropped = [square_content(rgb) for rgb in native]
    close_crops = resize_batch(cropped)

    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "portraits.npz", images=images, seed=args.seed)
    np.savez_compressed(args.out / "cropped-portraits.npz", images=close_crops, seed=args.seed)
    if not args.omit_native:
        np.savez_compressed(args.out / "native-portraits.npz", images=np.stack(native), seed=args.seed)
    labelled_rows([("TWDNEv3 resized", images[:8]), ("TWDNEv3 cropped", close_crops[:8])],
                  args.out / "preview.png", scale=2)
    details = {"model": "TWDNEv3 StyleGAN2", "checkpoint_sha256": digest, "runtime": ort.__version__,
               "seed": args.seed, "count": len(images), "native_resolution": 512, "shape": list(images.shape),
               "psi": args.psi, "resize": "Pillow Lanczos", "crops_changed": sum(len(rgb) < 512 for rgb in cropped)}
    (args.out / "provenance.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details, flush=True)


if __name__ == "__main__":
    main()
