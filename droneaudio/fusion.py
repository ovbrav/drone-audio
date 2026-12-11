"""Late fusion of the acoustic detector with the camera tracker (ovbrav/drone-tracker).

Each sensor covers the other's blind spot:
  - the camera sees *where* a drone is, but misses it when it is tiny, behind
    trees, against clutter or at night;
  - the microphone hears a drone out of frame and in the dark, but can't say where
    it is, and steady motor-like sounds can fool it.

Per time step we combine the two probabilities in log-odds (treating the sensors
as independent given drone / no drone), and attach a plain-language status an
operator can act on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class FusionConfig:
    audio_threshold: float = 0.5   # replaced by the model's own threshold when known
    vision_threshold: float = 0.25  # drone-detector confidence that counts as a sighting
    prior: float = 0.1              # base rate of "drone present" per time step
    audio_weight: float = 1.0       # <1 trusts the sensor less (e.g. a windy day)
    vision_weight: float = 1.0


STATUS = {
    (True, True): "CONFIRMED",     # heard and seen: high confidence, position known
    (True, False): "HEARD",        # heard, not seen: drone likely out of frame -> slew/zoom camera
    (False, True): "SEEN",         # seen, not heard: far away or loud surroundings
    (False, False): "CLEAR",
}


def fuse(p_audio: float | None, p_vision: float | None, cfg: FusionConfig | None = None) -> tuple[float, str]:
    """Return (fused probability, status). A missing sensor (None) adds no evidence."""
    cfg = cfg or FusionConfig()
    base = logit(cfg.prior)
    z = base
    if p_audio is not None:
        z += cfg.audio_weight * (logit(p_audio) - base)
    if p_vision is not None:
        z += cfg.vision_weight * (logit(p_vision) - base)
    heard = p_audio is not None and p_audio >= cfg.audio_threshold
    seen = p_vision is not None and p_vision >= cfg.vision_threshold
    return sigmoid(z), STATUS[(heard, seen)]


def timeline(audio: dict[float, float], vision: dict[float, float], step: float = 0.5,
             cfg: FusionConfig | None = None) -> list[dict]:
    """audio/vision: {time_s: probability}. Vision steps with no detection count as p = 0.01
    only inside the video's time range (the camera was looking and saw nothing)."""
    ts = sorted(set(audio) | set(vision))
    if not ts:
        return []
    v_range = (min(vision), max(vision)) if vision else None
    rows = []
    t = ts[0]
    while t <= ts[-1] + 1e-9:
        key = round(t / step) * step
        pa = audio.get(key)
        pv = vision.get(key)
        if pv is None and v_range and v_range[0] <= key <= v_range[1]:
            pv = 0.01
        p, status = fuse(pa, pv, cfg)
        rows.append({"t": key, "p_audio": pa, "p_vision": pv, "p_fused": p, "status": status})
        t += step
    return rows
