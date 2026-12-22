"""A small regressor for 28 anime face landmarks at 64 px."""
from torch import nn


class LandmarkProbe(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inp, out in ((3, 16), (16, 32), (32, 48)):
            layers.extend((nn.Conv2d(inp, out, 3, stride=2, padding=1), nn.GroupNorm(4, out), nn.SiLU()))
        self.features = nn.Sequential(*layers)
        self.coordinates = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 8, 128), nn.SiLU(), nn.Linear(128, 56))

    def forward(self, images):
        return self.coordinates(self.features(images)).reshape(-1, 28, 2)
