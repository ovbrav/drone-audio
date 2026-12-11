"""Held-out evaluation. Writes results/<name>/metrics.json, plots and a markdown table.

    python scripts/evaluate.py --run models/v2

Everything here is on the *test* split, which training and threshold selection
never touch:
  - ITU ARIS test intervals (10 drone flights + background blocks, interval-disjoint)
  - ESC-50 fold 5 (all 50 non-drone classes, hard negatives reported one by one)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneaudio.dataset import features, load_cache
from droneaudio.esc50 import HARD
from droneaudio.features import mix_at_snr
from droneaudio.model import load_run

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="models/v2")
ap.add_argument("--name", default=None)
ap.add_argument("--cache", default="data/cache")
ap.add_argument("--split-col", default=None, help="defaults to the column the run was trained with")
a = ap.parse_args()

run = Path(a.run)
cfg = json.loads((run / "config.json").read_text())
split_col = a.split_col or cfg["args"].get("split_col", "split")
out = Path("results") / (a.name or run.name)
out.mkdir(parents=True, exist_ok=True)
model, _ = load_run(run)
thr = cfg["threshold"]

W, meta = load_cache(a.cache)
split = meta[split_col].fillna(meta.split) if split_col in meta else meta.split
te = meta[split == "test"].copy()
Wte = W[te.index.values]


@torch.no_grad()
def predict(waves):
    X = torch.from_numpy(features(waves))
    return np.concatenate([torch.sigmoid(model(X[i:i + 1024])).numpy() for i in range(0, len(X), 1024)])


t0 = time.time()
te["p"] = predict(Wte)
ms_per_window = 1000 * (time.time() - t0) / len(te)
te["alarm"] = te.p >= thr
y = te.label.values


def rate(mask):
    return float(te.alarm[mask].mean()) if mask.any() else None


drone = te.label == 1
itu_bg = te.category == "itu_background"
esc = te.source == "esc50"
tp, fp = int((te.alarm & drone).sum()), int((te.alarm & ~drone).sum())
m = {
    "threshold": thr,
    "split": split_col,
    "n_test_windows": {"drone": int(drone.sum()), "itu_background": int(itu_bg.sum()), "esc50": int(esc.sum())},
    "window": {
        "recall": rate(drone),
        "precision": tp / max(tp + fp, 1),
        "false_alarm_rate_all_negatives": rate(~drone),
        "false_alarm_rate_itu_background": rate(itu_bg),
        "false_alarm_rate_esc50": rate(esc),
        "roc_auc": float(roc_auc_score(y, te.p)),
        "pr_auc": float(average_precision_score(y, te.p)),
    },
    "cpu_ms_per_window_pytorch": ms_per_window,
}

# Per hard-negative class (ESC-50 fold 5, 8 clips x up to 9 windows each).
m["false_alarm_by_class"] = {c: rate(te.category == c) for c in sorted(te[esc].category.unique())}

# Smoothed decision: mean score over 3 consecutive half-overlapping windows (2 s of audio),
# computed inside each recording only.
te["order"] = np.where(esc, te.offset_s, te.file.str.extract(r"(\d+)\.wav")[0].astype(float))
te["rec"] = np.where(esc, te.file, te.group)
te = te.sort_values(["rec", "order"])
te["p_smooth"] = te.groupby("rec").p.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
te["alarm_smooth"] = te.p_smooth >= thr
d2 = te.label == 1
m["smoothed_2s"] = {
    "recall": float(te.alarm_smooth[d2].mean()),
    "false_alarm_rate_itu_background": float(te.alarm_smooth[te.category == "itu_background"].mean()),
    "false_alarm_rate_esc50": float(te.alarm_smooth[te.source == "esc50"].mean()),
}

# Per drone flight (interval): share of its windows detected.
per = te[d2].groupby("group").agg(windows=("p", "size"), recall=("alarm", "mean"), mean_p=("p", "mean"))
m["per_flight_recall"] = per.round(3).reset_index().to_dict("records")

# Recall vs SNR: test drone windows buried under ESC-50 *test* noises at a fixed SNR.
rng = np.random.default_rng(0)
dw = W[te[d2].index.values]
nw = W[te[te.source == "esc50"].index.values]
snrs = [-20, -15, -10, -5, 0, 5, 10, 20]
curve = []
for snr in snrs:
    mixed = np.stack([mix_at_snr(x, nw[rng.integers(len(nw))], snr) for x in dw])
    curve.append({"snr_db": snr, "recall": float((predict(mixed) >= thr).mean())})
m["recall_vs_snr"] = curve

# Loudness check: the same test audio played quieter or louder must not change the verdict.
# (Site background boosted +20 dB is "a quiet field on a hot mic"; drones at -20 dB are "far away".)
bgw = W[te[te.category == "itu_background"].index.values]
m["loudness"] = {
    "site_background_false_alarms": {f"{g:+d} dB": float((predict(np.clip(bgw * 10 ** (g / 20), -1, 1)) >= thr).mean())
                                     for g in (0, 10, 20)},
    "drone_recall": {f"{g:+d} dB": float((predict(dw * 10 ** (g / 20)) >= thr).mean()) for g in (0, -10, -20, -30)},
}

(out / "metrics.json").write_text(json.dumps(m, indent=2))
te.drop(columns=["order"]).to_csv(out / "predictions.csv", index=False)

# ---- plots ----
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot([c["snr_db"] for c in curve], [100 * c["recall"] for c in curve], "o-", color="#2a6fdb", lw=2)
ax.set_xlabel("drone-to-noise ratio (dB)")
ax.set_ylabel("drone windows detected (%)")
ax.set_ylim(0, 102)
ax.set_title("Recall as the drone gets buried in other sounds")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "recall_vs_snr.png", dpi=150)

fa = {k: v for k, v in m["false_alarm_by_class"].items() if k in HARD}
fa = dict(sorted(fa.items(), key=lambda kv: kv[1]))
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.barh(list(fa), [100 * v for v in fa.values()], color="#d9822b")
ax.set_xlabel("windows that set off a false alarm (%)")
ax.set_title("False alarms on hard non-drone sounds (ESC-50 test fold)")
fig.tight_layout()
fig.savefig(out / "false_alarms_by_class.png", dpi=150)

w = m["window"]
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items()}, indent=1))
print("smoothed:", m["smoothed_2s"])
print("SNR curve:", [(c["snr_db"], round(c["recall"], 3)) for c in curve])
print("loudness:", m["loudness"])
print("worst hard negatives:", sorted(fa.items(), key=lambda kv: -kv[1])[:5])
