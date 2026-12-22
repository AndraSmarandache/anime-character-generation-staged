"""Frozen SqueezeNet features for the course perceptual loss."""
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1


def feature_net(device, *, start=0, stop=5, pretrained=True):
    # Use ImageNet weights for the perceptual comparison by default.
    weights = SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None
    # Keep only the selected early feature layers of SqueezeNet.
    model = squeezenet1_1(weights=weights).features[start:stop]
    # Freeze parameter updates while allowing gradients back to input images.
    return model.to(device).eval().requires_grad_(False)


def features(model, x):
    # Store one ImageNet mean per RGB channel and broadcast it over pixels.
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    # Store the ImageNet standard deviations with the same broadcast shape.
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    # Convert pixels from [-1, 1] to [0, 1], then normalize for SqueezeNet.
    return model(((x + 1) / 2 - mean) / std)
