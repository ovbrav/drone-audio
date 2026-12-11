"""ESC-50 hard negatives: every class is a non-drone sound.

ESC-50 (Piczak 2015) is CC BY-NC 3.0, so it is downloaded by the user, never
committed. Folds 1-3 train, fold 4 validation, fold 5 test (official folds keep
clips from the same source recording together).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import WIN, load_audio, rms_db, windows

SPLIT_OF_FOLD = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}

# The classes most likely to fool an acoustic drone detector, reported separately.
HARD = ["airplane", "helicopter", "engine", "chainsaw", "vacuum_cleaner", "hand_saw",
        "insects", "crickets", "wind", "rain", "chirping_birds", "train", "washing_machine", "siren"]

SILENT_DB = -55.0   # ESC-50 pads short clips with digital silence: drop those windows


def prepare(root: str | Path, out: str | Path) -> Path:
    root, out = Path(root), Path(out)
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    waves, rows = [], []
    for r in meta.itertuples():
        y = load_audio(str(root / "audio" / r.filename))
        w = windows(y, hop=WIN // 2)
        keep = rms_db(w) > SILENT_DB
        for i in np.flatnonzero(keep):
            waves.append((w[i] * 32767).astype(np.int16))
            rows.append({"source": "esc50", "file": r.filename, "category": r.category,
                         "split": SPLIT_OF_FOLD[r.fold], "group": f"esc-{r.src_file}", "offset_s": i * 0.5, "label": 0})
    df = pd.DataFrame(rows)
    # Two freesound sources appear in two folds under different labels; keep only their test copies.
    mixed = df.groupby("group").split.transform("nunique") > 1
    keep = ~(mixed & (df.split != "test"))
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "esc50.npz"
    np.savez_compressed(dst, wave=np.stack(waves)[keep.values])
    df[keep].to_csv(out / "esc50.csv", index=False)
    return dst
