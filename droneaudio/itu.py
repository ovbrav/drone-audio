"""ITU ARIS Lab. Acoustic Drone Dataset (Muhacıroğlu & Akgül 2026, CC BY 4.0).

One outdoor session, three drone models, 5 m to ~2 km. 1 s segments that
overlap by 50 %, so we only ever split by source interval, using the dataset's
own `split_interval_disjoint.json` (and keep the temporal split as a second view).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import WIN, load_audio


def _root(path: str | Path) -> Path:
    p = Path(path)
    return p if (p / "groups.json").exists() else next(p.glob("*/groups.json")).parent


def prepare(root: str | Path, out: str | Path) -> Path:
    root, out = _root(root), Path(out)
    groups = {s["file"]: s["group"] for s in json.loads((root / "groups.json").read_text())["segments"]}
    disjoint = json.loads((root / "splits" / "split_interval_disjoint.json").read_text())["assignment"]
    temporal = json.loads((root / "splits" / "split_temporal.json").read_text())["assignment"]
    waves, rows = [], []
    for rel in sorted(disjoint):
        y = load_audio(str(root / rel))
        y = np.pad(y, (0, max(0, WIN - len(y))))[:WIN]
        waves.append((np.clip(y, -1, 1) * 32767).astype(np.int16))
        label = int("/drone/" in rel)
        rows.append({"source": "itu", "file": rel, "category": "drone" if label else "itu_background",
                     "split": disjoint[rel], "split_temporal": temporal[rel], "group": groups[rel],
                     "offset_s": 0.0, "label": label})
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "itu.npz", wave=np.stack(waves))
    pd.DataFrame(rows).to_csv(out / "itu.csv", index=False)
    return out / "itu.npz"
