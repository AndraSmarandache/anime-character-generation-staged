"""Project native TWDNEv3 features and decode RGB with optional mapped style."""
import numpy as np
import torch
from torch import nn


FEATURES = "2072"  # the 64 px activations immediately before ToRGB
STYLE = "247"  # the mapped style before it is broadcast across the synthesis blocks


def project_hidden(hidden, projection):
    return (projection @ hidden.reshape(512, -1)).reshape(64, 64, 64).astype(np.float16)


def readout_outputs(style):
    outputs = {FEATURES: [1, 512, 64, 64]}
    if style:
        outputs[STYLE] = [1, 512]
    return outputs


def decoder(kernel):
    return nn.Sequential(nn.Conv2d(64, 48, 1), nn.SiLU(),
                         nn.Conv2d(48, 32, kernel, padding=kernel // 2), nn.SiLU(), nn.Conv2d(32, 3, 1), nn.Tanh())


class StyleDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = decoder(3)
        self.modulation = nn.Sequential(nn.Linear(512, 32), nn.SiLU(), nn.Linear(32, 96))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.register_buffer("style_mean", torch.zeros(512))
        self.register_buffer("style_scale", torch.ones(512))

    def forward(self, features, style):
        scale, bias = self.modulation((style - self.style_mean) / self.style_scale).chunk(2, dim=1)
        layers = iter(self.image)
        hidden = next(layers)(features)
        hidden = hidden * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
        for layer in layers:
            hidden = layer(hidden)
        return hidden


def predict(model, features, style):
    return model(features, style) if isinstance(model, StyleDecoder) else model(features)
