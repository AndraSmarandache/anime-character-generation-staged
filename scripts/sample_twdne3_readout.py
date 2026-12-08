"""Sample a trained decoder using only the pretrained generator's 64 px features."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.probe_twdne3_prefix import source_session
from scripts.sample_twdne3 import TWDNE3_SHA256
from src.portrait_grid import labelled_rows, to_uint8
from src.twdne3_readout import StyleDecoder, decoder, predict, project_hidden, readout_outputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("readout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--decoder", choices=("pointwise", "spatial", "style", "rgb-control"), default="spatial")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("use a positive count")
    torch.set_num_threads(3)
    weights = torch.load(args.readout, map_location="cpu", weights_only=True)
    if weights["config"]["teacher_sha256"] != TWDNE3_SHA256:
        parser.error("the decoder uses a different teacher")
    label = "RGB control" if args.decoder == "rgb-control" else f"{args.decoder.capitalize()} decoder"
    trained = weights["readouts"].get(label)
    if trained is None:
        parser.error(f"the checkpoint has no {label.lower()}")
    conditioned = args.decoder in ("style", "rgb-control")
    model = StyleDecoder() if conditioned else decoder(1 if args.decoder == "pointwise" else 3)
    model.load_state_dict(trained)
    model.eval()
    projection = weights["projection"].numpy()
    outputs = readout_outputs(conditioned)
    session = source_session(args.checkpoint, outputs, keep_full=False)
    latents = np.random.default_rng(args.seed).standard_normal((args.count, 1, 512), dtype=np.float32)
    truncation = np.array(1., dtype=np.float32)
    portraits = []
    start = perf_counter()
    for latent in latents:
        hidden, *mapped = session.run(list(outputs), {"latents": latent, "truncation": truncation})
        features = torch.from_numpy(project_hidden(hidden, projection)).unsqueeze(0).float()
        w = torch.from_numpy(mapped[0]) if conditioned else None
        portraits.append(to_uint8(predict(model, features, w))[0])
    seconds = perf_counter() - start
    images = np.stack(portraits)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "portraits.npz", images=images, seed=args.seed, seconds=seconds)
    labelled_rows([(label, images[:8])], args.out / "preview.png", label_width=280)
    print(f"Drew {len(images)} native 64 px portraits in {seconds:.2f}s after model load")


if __name__ == "__main__":
    main()
