"""Load the cached windows and serve augmented training batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import logmel, mix_at_snr

SOURCES = ["itu", "esc50"]


def load_cache(cache: str | Path, sources=SOURCES) -> tuple[np.ndarray, pd.DataFrame]:
    """All windows as float32 (N, 16000) plus one metadata row per window."""
    cache = Path(cache)
    waves, metas = [], []
    for s in sources:
        if not (cache / f"{s}.npz").exists():
            continue
        waves.append(np.load(cache / f"{s}.npz")["wave"].astype(np.float32) / 32767)
        metas.append(pd.read_csv(cache / f"{s}.csv"))
    if not waves:
        raise FileNotFoundError(f"no cached data in {cache}; run scripts/prepare_data.py")
    return np.concatenate(waves), pd.concat(metas, ignore_index=True)


class AugmentedWindows(torch.utils.data.Dataset):
    """Training windows with the augmentations that matter for this task.

    - random gain, so loudness is not a shortcut (distant drones are quiet)
    - drones mixed under real negative sounds at -5..20 dB SNR, so the model
      must find the rotor hum *inside* birdsong, wind or traffic
    - negatives mixed with other negatives, so a busy scene is not "drone"
    - random circular time shift
    """

    def __init__(self, waves: np.ndarray, labels: np.ndarray, seed: int = 0, augment: bool = True):
        self.w, self.y = waves, labels.astype(np.float32)
        self.neg = np.flatnonzero(labels == 0)
        self.rng = np.random.default_rng(seed)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.w)

    def __getitem__(self, i: int):
        x, y = self.w[i], self.y[i]
        if self.augment:
            r = self.rng
            x = np.roll(x, r.integers(0, len(x)))
            if y == 1 and r.random() < 0.5:
                x = mix_at_snr(x, self.w[r.choice(self.neg)], r.uniform(-5, 20))
            elif y == 0 and r.random() < 0.3:
                x = mix_at_snr(x, self.w[r.choice(self.neg)], r.uniform(-5, 10))
            x = x * 10 ** (r.uniform(-20, 6) / 20)
            x = np.clip(x, -1, 1)
        return torch.from_numpy(logmel(x))[None], torch.tensor(y)


def features(waves: np.ndarray, batch: int = 512) -> np.ndarray:
    return np.concatenate([logmel(waves[i:i + batch]) for i in range(0, len(waves), batch)])[:, None]
