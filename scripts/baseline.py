"""A no-deep-learning baseline: logistic regression on per-band log-mel mean and spread.

    python scripts/baseline.py
Same splits, same 2%-validation-false-alarm threshold rule as the CNN, so the
two rows in the README table are directly comparable.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from droneaudio.dataset import features, load_cache
from droneaudio.features import mix_at_snr

W, meta = load_cache(ROOT / "data" / "cache")
F = features(W)[:, 0]
X = np.concatenate([F.mean(-1), F.std(-1)], axis=1)
y = meta.label.values
s = meta.split.values
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
clf.fit(X[s == "train"], y[s == "train"])
pv = clf.predict_proba(X[s == "val"])[:, 1]
neg = np.sort(pv[y[s == "val"] == 0])
thr = float(max(0.5, neg[int(np.ceil(0.98 * len(neg))) - 1]))
te = s == "test"
p = clf.predict_proba(X[te])[:, 1]
alarm = p >= thr
yt, cat, src = y[te], meta.category.values[te], meta.source.values[te]
tp, fp = (alarm & (yt == 1)).sum(), (alarm & (yt == 0)).sum()
m = {"threshold": thr, "window": {
    "recall": float(alarm[yt == 1].mean()), "precision": float(tp / max(tp + fp, 1)),
    "false_alarm_rate_itu_background": float(alarm[cat == "itu_background"].mean()),
    "false_alarm_rate_esc50": float(alarm[src == "esc50"].mean()),
    "roc_auc": float(roc_auc_score(yt, p))}}
# Same recall-vs-SNR protocol as scripts/evaluate.py (same seed, same noise pool).
rng = np.random.default_rng(0)
idx = np.flatnonzero(te)
dw, nw = W[idx[yt == 1]], W[idx[src == "esc50"]]
m["recall_vs_snr"] = []
for snr in [-20, -15, -10, -5, 0, 5, 10, 20]:
    mixed = np.stack([mix_at_snr(x, nw[rng.integers(len(nw))], snr) for x in dw])
    f = features(mixed)[:, 0]
    pm = clf.predict_proba(np.concatenate([f.mean(-1), f.std(-1)], axis=1))[:, 1]
    m["recall_vs_snr"].append({"snr_db": snr, "recall": float((pm >= thr).mean())})
out = ROOT / "results" / "baseline"
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.json").write_text(json.dumps(m, indent=2))
print(json.dumps(m, indent=1))
