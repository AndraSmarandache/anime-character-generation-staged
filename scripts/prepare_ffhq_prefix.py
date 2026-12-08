"""Extract and verify the native 64 px prefix of NVIDIA's FFHQ-256 generator."""
import argparse
from hashlib import file_digest
from pathlib import Path
import pickle

import pandas as pd
import torch
from torch.nn import functional as F

from scripts.evaluate_anime_research import draw_grids
from src.stylegan import normal, uint8_images
from src.stylegan_reference import FFHQ_SHA256, reference_models


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prefix, _ = reference_models("cpu", ffhq_prefix=True)
    with args.source.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != FFHQ_SHA256:
            parser.error("Use the exact NVIDIA FFHQ-256 source checkpoint documented in the study.")
        f.seek(0)
        official = pickle.load(f)["G_ema"].eval()
    state = official.state_dict()
    prefix.load_state_dict({name: state[name] for name in prefix.state_dict()})
    prefix.eval()
    z = normal((8, 512), 85701, "cpu")
    saved = []
    hook = official.synthesis.b64.register_forward_hook(lambda module, inp, out: saved.append(out))
    options = dict(force_fp32=True, noise_mode="const", fused_modconv=False)
    full = official(z, None, **options)
    native = prefix(z, None, **options)
    max_error = (native - saved.pop()[1]).abs().max().item()
    if max_error > 1e-5:
        raise RuntimeError(f"Prefix disagrees with the original block by {max_error}.")
    full64 = F.interpolate(full, size=(64, 64), mode="area")
    difference = (native.clamp(-1, 1) - full64.clamp(-1, 1)).abs().mean().item() * 127.5
    rgb = prefix.synthesis.b64.torgb
    designs, targets = [], []
    pixels = torch.Generator().manual_seed(85703)
    for batch in normal((128, 512), 85702, "cpu").split(4):
        ws = official.mapping(batch, None)
        teacher = F.avg_pool2d(official.synthesis(ws, **options), 4)
        hidden, current = saved.pop()
        style = rgb.affine(ws[:, prefix.synthesis.num_ws - 1]) * rgb.weight_gain
        channels = (hidden * style[:, :, None, None]).flatten(2).transpose(1, 2)
        indices = torch.randperm(64 * 64, generator=pixels)[:256]
        design = channels[:, indices].reshape(-1, channels.shape[-1]).double()
        designs.append(F.pad(design, (0, 1), value=1))
        targets.append((teacher - current).flatten(2).transpose(1, 2)[:, indices].reshape(-1, 3).double())
    hook.remove()
    design = torch.cat(designs)
    gram = design.T @ design
    ridge = .0001 * gram.diag()[:-1].mean()
    gram.diagonal()[:-1].add_(ridge)
    delta = torch.linalg.solve(gram, design.T @ torch.cat(targets)).float()
    rgb.weight.add_(delta[:-1].T[:, :, None, None])
    rgb.bias.add_(delta[-1])
    restored = prefix(z, None, **options)
    after = (restored.clamp(-1, 1) - full64.clamp(-1, 1)).abs().mean().item() * 127.5
    if after >= difference:
        raise RuntimeError("The fitted readout did not recover more of the omitted RGB signal on fresh codes.")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "ffhq-prefix.pt"
    pending = dest.with_suffix(".pt.part")
    torch.save(dict(generator=prefix.state_dict(), source_sha256=FFHQ_SHA256, readout="ridge-128"), pending)
    pending.replace(dest)
    pd.DataFrame([dict(inputs=len(z), prefix_max_abs_error=max_error, unadapted_rgb_mae_255=difference,
                       fitted_rgb_mae_255=after)]).to_csv(
        args.out / "prefix-check.csv", index=False)
    draw_grids(args.out / "prefix-check.png", {"Full at 256\nreduced to 64": uint8_images(full64),
                                              "Native prefix\nat 64": uint8_images(native),
                                              "Fitted RGB\nat 64": uint8_images(restored)}, {},
               title="What does the pretrained 64 px block already draw?",
               detail="Same eight random codes · FFHQ source generator before exposure to anime")
    print(f"Native-prefix error {max_error:.8f}, RGB MAE before {difference:.2f}/255, after {after:.2f}/255")


if __name__ == "__main__":
    main()
