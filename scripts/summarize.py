"""Collect results/*/metrics.json into results/SUMMARY.md (the README table comes from here)."""
import json
import os
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
V = os.environ.get("VERSION", "v2")   # the shipped model; v1 is kept as "before the loudness fix"


def load(name):
    p = R / name / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def row(label, m):
    w = m["window"]
    snr0 = next(c["recall"] for c in m["recall_vs_snr"] if c["snr_db"] == 0)
    return (f"| {label} | {pct(w['recall'])} | {pct(w['precision'])} | {pct(w['false_alarm_rate_esc50'])} | "
            f"{pct(w['false_alarm_rate_itu_background'])} | {pct(snr0)} | {w['roc_auc']:.4f} |")


HEADER = ("| Model | Drone recall | Precision | False alarms, ESC-50 (50 sound types) | False alarms, site background "
          "| Recall at 0 dB SNR | ROC-AUC |")
lines = [HEADER, "|---|---|---|---|---|---|---|"]
seeds = [m for m in (load(n) for n in (V, f"{V}-seed1", f"{V}-seed2")) if m]
if load("baseline"):
    lines.append(row("Baseline: logistic regression on band stats", load("baseline")))
if V != "v1" and load("v1"):
    lines.append(row("CNN v1 (before the loudness fix)", load("v1")))
if load(V):
    lines.append(row(f"**CNN {V} (shipped)**", load(V)))
if len(seeds) > 1:
    keys = [("recall",), ("precision",), ("false_alarm_rate_esc50",), ("false_alarm_rate_itu_background",)]
    cells = []
    for (k,) in keys:
        v = np.array([m["window"][k] for m in seeds])
        cells.append(f"{100 * v.mean():.1f} ± {100 * v.std():.1f}%")
    v0 = np.array([next(c["recall"] for c in m["recall_vs_snr"] if c["snr_db"] == 0) for m in seeds])
    auc = np.array([m["window"]["roc_auc"] for m in seeds])
    lines.append(f"| CNN, {len(seeds)} seeds (mean ± sd) | " + " | ".join(cells)
                 + f" | {100 * v0.mean():.1f} ± {100 * v0.std():.1f}% | {auc.mean():.4f} |")
if load(f"{V}-temporal"):
    lines.append(row("CNN, temporal split (train early, test on last 20% of session)", load(f"{V}-temporal")))

cur = load(V)
if cur:
    s = cur["smoothed_2s"]
    smooth = (f"With 2-second smoothing ({V}): recall {pct(s['recall'])}, false alarms {pct(s['false_alarm_rate_esc50'])} "
              f"on ESC-50 and {pct(s['false_alarm_rate_itu_background'])} on site background.")
    lines += ["", smooth,
              "", f"Recall vs SNR ({V} / baseline):", "",
              "| SNR (dB) | " + " | ".join(str(c["snr_db"]) for c in cur["recall_vs_snr"]) + " |",
              "|---|" + "---|" * len(cur["recall_vs_snr"]),
              f"| CNN {V} | " + " | ".join(pct(c["recall"]) for c in cur["recall_vs_snr"]) + " |"]
    if load("baseline"):
        lines.append("| Baseline | " + " | ".join(pct(c["recall"]) for c in load("baseline")["recall_vs_snr"]) + " |")
    def loud(m):
        lo = m.get("loudness")
        if not lo:
            return "n/a"
        b, d = lo["site_background_false_alarms"], lo["drone_recall"]
        return (f"site background false alarms at +0/+10/+20 dB: {pct(b['+0 dB'])} / {pct(b['+10 dB'])} / "
                f"{pct(b['+20 dB'])}; drone recall at -10/-20/-30 dB: {pct(d['-10 dB'])} / {pct(d['-20 dB'])} / "
                f"{pct(d['-30 dB'])}")
    lines += ["", "Loudness check (same test audio, turned up or down):", "", f"- {V}: {loud(cur)}"]
    if V != "v1" and load("v1"):
        lines.append(f"- v1: {loud(load('v1'))}")
    lines += ["", f"Hardest non-drone sounds ({V}, ESC-50 test fold, share of windows that alarm):", ""]
    worst = sorted(cur["false_alarm_by_class"].items(), key=lambda kv: -kv[1])[:8]
    lines += [f"- {k}: {pct(v)}" for k, v in worst]
    lines += ["", f"Per test flight ({V}):", "", "| Flight | Windows | Recall | Mean p |", "|---|---|---|---|"]
    lines += [f"| {r['group']} | {r['windows']} | {pct(r['recall'])} | {r['mean_p']:.2f} |" for r in cur["per_flight_recall"]]
(R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
