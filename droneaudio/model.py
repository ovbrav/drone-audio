"""A small CNN over log-mel spectrograms (about 120k parameters)."""
from __future__ import annotations

import torch
from torch import nn


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class DroneNet(nn.Module):
    """Input (B, 1, 64 mels, 97 frames) log-mel, output (B,) drone logit.

    `mean` and `std` are stored in the model so the exported ONNX file takes
    raw log-mel input and nothing else needs to be shipped.
    """

    def __init__(self, width: int = 24, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        w = width
        self.features = nn.Sequential(
            block(1, w), nn.MaxPool2d(2),
            block(w, 2 * w), nn.MaxPool2d(2),
            block(2 * w, 2 * w), nn.MaxPool2d(2),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1, bias=False), nn.BatchNorm2d(4 * w), nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        x = self.features(x)
        x = x.mean(dim=(2, 3))           # global average pool: works for any length
        return self.head(self.drop(x)).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def load_run(run, map_location="cpu") -> tuple[DroneNet, dict]:
    """Load a trained run directory (best.pt + config.json), ready for inference."""
    import json
    from pathlib import Path

    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    net = DroneNet(cfg["width"])
    net.load_state_dict(torch.load(run / "best.pt", map_location=map_location))
    return net.eval(), cfg
