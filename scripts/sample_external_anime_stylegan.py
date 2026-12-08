"""Sample the published WideMax 64 px weights with the author's model code."""
import argparse
from hashlib import file_digest
from importlib import import_module
import json
from pathlib import Path
from subprocess import check_output
import sys

import numpy as np
import torch

from src.portrait_grid import labelled_rows


CONFIGS = {"StyleGAN": "StyleGAN_64.json", "StyleGAN2": "StyleGAN2.json"}
VENDOR_REVISION = "72205ec3bdccae69e6347ed586fbd75a897dab40"


def load_external_checkpoint(architecture, checkpoint, vendor):
    revision = check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if revision != VENDOR_REVISION:
        raise ValueError(f"check out vendor revision {VENDOR_REVISION}")
    sys.path.insert(0, str(vendor.resolve()))
    config = json.loads((vendor / "configs" / CONFIGS[architecture]).read_text())
    module = import_module(f"models.{architecture}")
    with checkpoint.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
        file.seek(0)
        weights = torch.load(file, map_location="cpu", weights_only=True)
    for key in ("G", "D"):
        if key in weights:
            weights[key] = {name.removeprefix("module."): value for name, value in weights[key].items()}
    return module, config, weights, digest


def display_rgb(prediction):
    return prediction.permute(0, 2, 3, 1).mul(.375).add(.5)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=CONFIGS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(4)
    try:
        vendor, config, state, digest = load_external_checkpoint(args.architecture, args.checkpoint, args.vendor)
    except ValueError as error:
        parser.error(str(error))
    model = vendor.Generator(**config["Gen_config"]).eval()
    model.load_state_dict(state["G"])

    latents = torch.randn(args.count, config["z_dim"], generator=torch.Generator().manual_seed(args.seed))
    torch.manual_seed(args.seed + 1)
    rgb = display_rgb(torch.cat([model(z) for z in latents.split(8)]))  # use the author's display mean and standard deviation
    clipped = float(((rgb < 0) | (rgb > 1)).float().mean())
    images = rgb.clamp(0, 1).mul(255).byte().numpy()  # saturate values that fall outside RGB

    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "portraits.npz", images=images, seed=args.seed)
    labelled_rows([(args.architecture, images[:8])], args.out / "preview.png", scale=2)
    details = {"architecture": args.architecture, "parameters": sum(p.numel() for p in model.parameters()),
               "seed": args.seed, "count": len(images), "shape": list(images.shape),
               "rgb_clip_fraction": clipped, "vendor_revision": VENDOR_REVISION, "checkpoint_sha256": digest}
    (args.out / "provenance.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details)


if __name__ == "__main__":
    main()
