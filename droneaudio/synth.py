"""A crude synthetic rotor hum, used only for tests and smoke runs (never for metrics)."""
import numpy as np

from .features import SR, WIN


def fake_drone(rng: np.random.Generator, n: int = WIN) -> np.ndarray:
    t = np.arange(n) / SR
    f0 = rng.uniform(120, 300)
    wobble = 1 + 0.01 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t)
    y = sum(np.sin(2 * np.pi * k * f0 * wobble * t + rng.uniform(0, 6.3)) / k for k in range(1, 12))
    y = y + 0.3 * rng.standard_normal(n)
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)
