"""Compare the 64 px RGB skip with the finished pretrained TWDNEv3 rendering."""
import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sample_twdne3 import TWDNE3_SHA256, resize_batch
from src.portrait_grid import labelled_rows


def as_rgb(image):
    return ((image[0].transpose(1, 2, 0) + 1) * 127.5).round().clip(0, 255).astype(np.uint8)


def source_session(checkpoint, outputs, *, keep_full=True):
    with checkpoint.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != TWDNE3_SHA256:
            raise ValueError("use the published TWDNEv3 ONNX conversion")

    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    model = onnx.load(checkpoint)
    for name, shape in outputs.items():
        if not any(name in node.output for node in model.graph.node):
            raise ValueError(f"the ONNX trace has no tensor named {name}")
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    if not keep_full:
        inputs = [item.name for item in model.graph.input]
        model = onnx.utils.Extractor(model).extract_model(inputs, list(outputs))
        onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=359056)
    args = parser.parse_args()
    skip_name = "2236"  # the 64 px skip sum in this particular export
    session = source_session(args.checkpoint, {skip_name: [1, 3, 64, 64]})

    latents = np.random.default_rng(args.seed).standard_normal((8, 1, 512), dtype=np.float32)
    truncation = np.array(1., dtype=np.float32)
    prefix, full = [], []
    for latent in latents:
        image, coarse = session.run(["images", skip_name], {"latents": latent, "truncation": truncation})
        if image.shape != (1, 3, 512, 512) or coarse.shape != (1, 3, 64, 64):
            raise ValueError("expected one 512 px output and one 64 px RGB skip")
        if not np.isfinite(image).all() or not np.isfinite(coarse).all():
            raise FloatingPointError("non-finite pixels in a generator output")
        full.append(as_rgb(image))
        prefix.append(as_rgb(coarse))

    prefix, resized = np.stack(prefix), resize_batch(full)
    error = np.abs(prefix.astype(np.float32) - resized).mean((1, 2, 3))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "portraits.npz", seed=args.seed, prefix=prefix, resized_full=resized)
    pd.DataFrame({"index": np.arange(len(prefix)), "rgb_mae": error,
                  "prefix_rgb_std": prefix.std((1, 2, 3)), "resized_rgb_std": resized.std((1, 2, 3))}).to_csv(
                      args.out / "measurements.csv", index=False)
    labelled_rows([("64 px RGB stage", prefix), ("512 px resized", resized)], args.out / "comparison.png", label_width=280)
    print(f"Median RGB MAE: {np.median(error):.2f}")


if __name__ == "__main__":
    main()
