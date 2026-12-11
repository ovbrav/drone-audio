"""Export a trained run to ONNX (input: raw log-mel (B, 1, 64, 97); output: drone probability)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .features import N_FRAMES, N_MELS
from .model import DroneNet


class WithSigmoid(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def export(run: str | Path, dest: str | Path) -> Path:
    run, dest = Path(run), Path(dest)
    cfg = json.loads((run / "config.json").read_text())
    net = DroneNet(cfg["width"])
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    m = WithSigmoid(net).eval()
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, (torch.zeros(1, 1, N_MELS, N_FRAMES),), str(dest), input_names=["logmel"],
                      output_names=["prob"], dynamic_axes={"logmel": {0: "batch"}, "prob": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return dest
