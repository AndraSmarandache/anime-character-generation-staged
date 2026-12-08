"""Test whether a frozen anime diffusion prior can redraw a native portrait."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.portrait_grid import labelled_rows


PROMPT = ("solo, original character, rating: general, close-up, face portrait, "
          "anime coloring, clean lineart, simple background, high quality")
NEGATIVE = "multiple people, text, watermark, blurry, low quality, worst quality"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="native 64 px portrait NPZ")
    parser.add_argument("--weights", type=Path, required=True, help="local Diffusers SDXL snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True, help="zero-based archive indices")
    parser.add_argument("--strength", type=float, nargs="+", default=[.25, .45])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    if args.size < 64 or args.size % 8 or args.steps < 1:
        parser.error("use a size divisible by eight and at least one scheduler step")
    if len(set(args.strength)) != len(args.strength) or any(
        not 0 < value <= 1 or int(value * args.steps) < 1 for value in args.strength
    ):
        parser.error("use distinct strengths that each run at least one step")
    with np.load(args.archive, allow_pickle=False) as archive:
        images = archive["images"]
        source_seed = int(archive["seed"])
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (64, 64, 3):
        parser.error("the source archive must contain 64 px uint8 RGB images")
    if len(set(args.indices)) != len(args.indices) or any(not 0 <= i < len(images) for i in args.indices):
        parser.error("use distinct indices present in the archive")
    if not (args.weights / "model_index.json").is_file():
        parser.error("supply a downloaded Diffusers snapshot directory")
    if args.out.exists():
        parser.error("use a new output directory")

    from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline

    torch.set_num_threads(4)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        args.weights, torch_dtype=dtype, local_files_only=True, use_safetensors=True
    ).to(args.device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    args.out.mkdir(parents=True, exist_ok=False)
    original = images[args.indices]
    enlarged = [Image.fromarray(image).resize((args.size, args.size), Image.Resampling.BICUBIC)
                for image in original]
    roundtrip = np.stack([np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS)) for image in enlarged])

    rows = [("Native 64 px", original), ("Resize control", roundtrip)]
    for strength in args.strength:
        redraws = []
        for index, image in zip(args.indices, enlarged, strict=True):
            generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
            result = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=image, strength=strength,
                          num_inference_steps=args.steps, guidance_scale=5., generator=generator).images[0]
            result.save(args.out / f"portrait-{index:03d}-strength-{strength:g}.png")
            redraws.append(np.asarray(result.resize((64, 64), Image.Resampling.LANCZOS)))
        rows.append((f"Redraw {strength:g}", np.stack(redraws)))
    labelled_rows(rows, args.out / "comparison.png")
    np.savez_compressed(args.out / "portraits.npz", native=original, resize_control=roundtrip,
                        redraws=np.stack([batch for _, batch in rows[2:]]), indices=args.indices,
                        strengths=args.strength, source_seed=source_seed, seed=args.seed)
    settings = vars(args) | {"source_seed": source_seed, "prompt": PROMPT, "negative_prompt": NEGATIVE,
                            "scheduler": type(pipe.scheduler).__name__, "guidance": 5.}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
