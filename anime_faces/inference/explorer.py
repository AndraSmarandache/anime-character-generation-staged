"""Display the course model's seed and truncation controls in Jupyter."""

from io import BytesIO

import torch

from anime_faces.models.stylegan import Generator, generate, normal, uint8_images
from anime_faces.paths import ARTIFACT_ROOT
from anime_faces.visuals.grids import sheet


def explore(checkpoints=None):
    """Return a live widget backed by the saved 32 px course checkpoints."""
    # Import Jupyter widgets only when someone opens the Explorer.
    import ipywidgets as widgets

    # Use the two course branches when no paths were supplied.
    if checkpoints is None:
        checkpoints = {arm: ARTIFACT_ROOT / "models" / f"{arm}.pt" for arm in ("baseline", "perceptual")}
    # Keep a model and mean style for each selector option.
    models, centres = {}, {}
    with torch.inference_mode():
        for arm, path in checkpoints.items():
            # Rebuild the 32 px architecture in evaluation mode on CPU.
            model = Generator(resolution=32).eval()
            # Load the saved weights directly into this model.
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            # Estimate each model's mean style once from fixed latent draws.
            centres[arm] = model.mapping(normal((2048, 64), 828, "cpu")).mean(0, keepdim=True)
            # Keep the loaded model available for every slider update.
            models[arm] = model

    # Build the model selector from the checkpoints we loaded.
    arm = widgets.ToggleButtons(options=list(models), description="Model")
    # The seed determines the latent vector drawn for a portrait.
    seed = widgets.IntSlider(value=28, min=0, max=999, description="Seed")
    # Start with the untruncated mapped style at psi one.
    truncation = widgets.FloatSlider(value=1., min=0., max=1.5, step=.05, description="Truncation")
    # Give the output its own widget to update in place.
    preview = widgets.Image(format="png", layout=widgets.Layout(width="160px"))

    def render(_=None):
        # The same seed gives the same latent when changing model or truncation.
        z = normal((1, 64), seed.value, "cpu")
        # Render the selected model with its own mean style and current psi.
        image = generate(models[arm.value], z, truncation.value, centres[arm.value])
        # Update the image widget from memory so slider moves write no files.
        buffer = BytesIO()
        # Enlarge the raw 32 px image to 160 px and encode it as PNG.
        sheet(uint8_images(image), columns=1, scale=5).save(buffer, format="PNG")
        # Changing the PNG bytes refreshes the displayed portrait.
        preview.value = buffer.getvalue()

    for control in (arm, seed, truncation):
        # Redraw whenever a model, seed, or truncation value changes.
        control.observe(render, "value")
    # Fill the preview before returning the control panel.
    render()
    return widgets.VBox([arm, seed, truncation, preview])
