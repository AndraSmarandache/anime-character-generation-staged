"""Frozen whole-face structural critic trained with balanced bilateral deformations."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

from anime_faces.paths import digest
from anime_faces.structure.geometry import normalized_views

from anime_faces.structure.provenance import source_digest


class FaceStructureJudge(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for source,target in ((2,16),(16,28),(28,40),(40,56)):
            layers.extend((nn.Conv2d(source,target,3,stride=2,padding=1),nn.GroupNorm(4,target),nn.SiLU()))
        self.features = nn.Sequential(*layers)
        self.score = nn.Sequential(nn.Flatten(),nn.Linear(56*4*4,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self, portraits):
        luma = (portraits*portraits.new_tensor((.299,.587,.114))[None,:,None,None]).sum(1,keepdim=True)
        a,b = normalized_views(luma)
        return self.score(self.features(torch.cat((a,b),dim=1))).flatten()


class WholeFaceStructure(nn.Module):
    def __init__(self, anatomy, judge, threshold):
        super().__init__()
        self.anatomy = anatomy
        self.judge = judge.eval().requires_grad_(False)
        self.register_buffer("threshold", torch.as_tensor(threshold,dtype=torch.float32))

    def forward(self, portraits):
        score = self.judge(portraits)
        return (self.threshold-score).relu().mean() + .2*self.anatomy(portraits)


def with_face_judge(anatomy, version, path, device):
    record = torch.load(path, map_location="cpu", weights_only=True)
    judge = FaceStructureJudge()
    judge.load_state_dict(record["state"])
    fingerprint = sha256(f"{version}:{digest(path)}:{source_digest(Path(__file__))}".encode()).hexdigest()
    return WholeFaceStructure(anatomy,judge,record["threshold"]).to(device),fingerprint
