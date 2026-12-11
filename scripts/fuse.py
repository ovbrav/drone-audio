"""Fuse the acoustic detector with drone-tracker output for one video.

    # 1. camera: run ovbrav/drone-tracker on the video (writes tracks.csv)
    python -m dronetrack run clip.mp4 --out-dir out/clip
    # 2. microphone: score the video's own soundtrack with this repo's model
    python scripts/fuse.py clip.mp4 --tracks out/clip/tracks.csv --out results/fusion/clip.csv

Without --tracks it just prints the audio timeline (useful for any recording).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from droneaudio.features import SR, WIN, load_audio, logmel, windows
from droneaudio.fusion import FusionConfig, timeline
from droneaudio.model import DroneNet

STEP = 0.5


def audio_scores(path, run):
    cfg = json.loads((run / "config.json").read_text())
    net = DroneNet(cfg["width"])
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    net.eval()
    w = windows(load_audio(str(path)), hop=int(STEP * SR))
    with torch.no_grad():
        p = torch.sigmoid(net(torch.from_numpy(logmel(w))[:, None])).numpy()
    # label each window by its centre time
    return {round((i * STEP + WIN / SR / 2) / STEP) * STEP: float(x) for i, x in enumerate(p)}, cfg["threshold"]


def vision_scores(tracks_csv):
    best = defaultdict(float)
    with open(tracks_csv) as f:
        for r in csv.DictReader(f):
            k = round(float(r["t"]) / STEP) * STEP
            best[k] = max(best[k], float(r["conf"]))
    return dict(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("media", help="audio or video file")
    ap.add_argument("--tracks", help="drone-tracker tracks.csv for the same video")
    ap.add_argument("--run", default="models/v1")
    ap.add_argument("--out", help="write the fused timeline as CSV")
    a = ap.parse_args()
    audio, thr = audio_scores(a.media, ROOT / a.run)
    vision = vision_scores(a.tracks) if a.tracks else {}
    rows = timeline(audio, vision, STEP, FusionConfig(audio_threshold=thr))
    counts = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    for r in rows:
        fmt = lambda v: "  -  " if v is None else f"{v:.2f}"
        print(f"{r['t']:7.1f}s  audio {fmt(r['p_audio'])}  vision {fmt(r['p_vision'])}  "
              f"fused {r['p_fused']:.2f}  {r['status']}")
    print({k: f"{v * STEP:.1f} s" for k, v in counts.items()})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    np.set_printoptions(precision=2)
    main()
