"""Draw label-hidden portrait panels and save their answer keys."""
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def draw_blind_grid(out, reference, samples, *, count, seed, distinct=False):
    rng = np.random.default_rng(seed)
    groups = samples if reference is None else {"real-validation": reference, **samples}
    size = len(reference) if reference is not None else min(map(len, samples.values()))
    if distinct:
        draw = rng.choice(size, (len(groups), count), replace=False)
    else:
        draw = [rng.choice(size, count, replace=False)] * len(groups)
    items = [(label, index) for label, indexes in zip(groups, draw) for index in indexes]
    rng.shuffle(items)
    rows = (len(items) + 7) // 8
    fig = Figure(figsize=(11, 1.3 * rows + 1.), facecolor="white")
    axes = fig.subplots(rows, 8, squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for number, (axis, (label, index)) in enumerate(zip(axes.flat, items), 1):
        axis.imshow(groups[label][index], interpolation="nearest")
        axis.set_title(f"{number:02d}", fontsize=8, pad=2)
    fig.suptitle("64 px anime portraits · blind review", y=.98, fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.92, wspace=.08, hspace=.22)
    fig.savefig(out / "blind-review.png", dpi=150)
    key = pd.DataFrame(items, columns=["group", "sample_index"])
    key.insert(0, "tile", np.arange(1, len(key) + 1))
    key.to_csv(out / "blind-review-key.csv", index=False)


def blind_pairs(before, after, rng, out, *, alternative="refined"):
    if not len(before) or len(before) != len(after):
        raise ValueError("supply two equal, non-empty batches")
    left_refined = rng.integers(0, 2, len(before), dtype=bool)
    tile, gap, label = 192, 8, 26
    columns = min(4, len(before))
    rows = (len(before) + columns - 1) // columns
    panel = Image.new("RGB", (columns * (2 * tile + 3 * gap), rows * (tile + label)), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=17)
    for i, refined_on_left in enumerate(left_refined):
        x = (i % columns) * (2 * tile + 3 * gap) + gap
        y = (i // columns) * (tile + label)
        pair = (after[i], before[i]) if refined_on_left else (before[i], after[i])
        for j, (letter, image) in enumerate(zip("AB", pair)):
            left = x + j * (tile + gap)
            draw.text((left + 4, y + 3), f"{i + 1:02d} {letter}", fill="black", font=font)
            panel.paste(Image.fromarray(image).resize((tile, tile), Image.Resampling.NEAREST), (left, y + label))
    panel.save(out / "blind-pairs.png")
    pd.DataFrame({"pair": np.arange(1, len(before) + 1), f"{alternative}_side": np.where(left_refined, "A", "B")}).to_csv(
        out / "blind-key.csv", index=False)
