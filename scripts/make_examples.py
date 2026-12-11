"""Write the demo clips in web/examples/ from the prepared cache.

Only openly licensed audio is shipped: ITU ARIS (CC BY 4.0) and ESC-10 clips
(the CC BY subset of ESC-50). All clips come from the TEST split.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from droneaudio.dataset import load_cache
from droneaudio.features import SR

OUT = ROOT / "web" / "examples"


def itu_run(meta, W, group, seconds):
    """Consecutive odd-numbered ITU segments tile the recording with no overlap."""
    rows = meta[(meta.group == group)].copy()
    rows["n"] = rows.file.str.extract(r"(\d+)\.wav")[0].astype(int)
    rows = rows.sort_values("n").iloc[::2].head(seconds)
    return np.concatenate([W[i] for i in rows.index])


def esc_clip(meta, W, category, pick=0):
    rows = meta[(meta.source == "esc50") & (meta.category == category) & (meta.split == "test")]
    f = sorted(rows.file.unique())[pick]
    rows = rows[rows.file == f].sort_values("offset_s").iloc[::2]
    return np.concatenate([W[i] for i in rows.index]), f


def fade(x, ms=60):
    n = int(SR * ms / 1000)
    r = np.linspace(0, 1, n, dtype=np.float32)
    x = x.copy()
    x[:n] *= r
    x[-n:] *= r[::-1]
    return x


def norm(x, db=-20):
    return x * 10 ** (db / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def main():
    W, meta = load_cache(ROOT / "data" / "cache")
    test = meta[meta.split == "test"]
    flights = test[test.label == 1].group.value_counts()
    flight = flights.index[0]
    bg_group = test[test.category == "itu_background"].group.iloc[0]
    OUT.mkdir(parents=True, exist_ok=True)
    drone = itu_run(meta, W, flight, 12)
    bg = itu_run(meta, W, bg_group, 8)
    heli, heli_f = esc_clip(meta, W, "helicopter")
    saw, saw_f = esc_clip(meta, W, "chainsaw")
    clips = {
        "drone_flight.wav": drone,
        "helicopter.wav": heli,
        "chainsaw.wav": saw,
        # one scene for the GIF: quiet field, helicopter, drone pass, chainsaw, quiet field
        "scene.wav": np.concatenate([fade(norm(c)) for c in (bg[:5 * SR], heli, drone[:10 * SR], saw, bg[5 * SR:])]),
    }
    for name, x in clips.items():
        sf.write(OUT / name, np.clip(x, -1, 1).astype(np.float32), SR, subtype="PCM_16")
    credits = (f"ITU ARIS drone flight '{flight}' and background '{bg_group}' (test split), CC BY 4.0; "
               f"ESC-50 {heli_f} and {saw_f} (ESC-10 subset, CC BY).")
    (OUT / "CREDITS.txt").write_text(credits + "\n")
    print(credits)


if __name__ == "__main__":
    main()
