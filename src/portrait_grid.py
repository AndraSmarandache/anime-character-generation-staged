"""Convert and display native-resolution portrait batches."""
from PIL import Image, ImageDraw, ImageFont


def to_uint8(x):
    return x.add(1).mul(127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def labelled_rows(rows, path, scale=3, gap=6, label_width=250):
    """Rows of portraits with a text label on the left, nearest-neighbour zoom."""
    count = len(rows[0][1])
    tile = 64 * scale
    canvas = Image.new("RGB", (label_width + count * (tile + gap) - gap, len(rows) * (tile + gap) - gap), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    except OSError:
        font = ImageFont.load_default()
    for r, (name, images) in enumerate(rows):
        y = r * (tile + gap)
        draw.multiline_text((10, y + tile // 2 - 26), name, fill="black", font=font)
        for c, image in enumerate(images):
            canvas.paste(Image.fromarray(image).resize((tile, tile), Image.NEAREST), (label_width + c * (tile + gap), y))
    canvas.save(path)
