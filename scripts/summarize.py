"""Collect results/*/metrics.json into results/SUMMARY.md (the README table comes from here)."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"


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
seeds = [m for m in (load(n) for n in ("v1", "seed1", "seed2")) if m]
if load("baseline"):
    lines.append(row("Baseline: logistic regression on band stats", load("baseline")))
if load("v1"):
    lines.append(row("**CNN v1 (shipped)**", load("v1")))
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
if load("temporal"):
    lines.append(row("CNN, temporal split (train early, test on last 20% of session)", load("temporal")))

v1 = load("v1")
if v1:
    s = v1["smoothed_2s"]
    smooth = (f"With 2-second smoothing (v1): recall {pct(s['recall'])}, false alarms {pct(s['false_alarm_rate_esc50'])} "
              f"on ESC-50 and {pct(s['false_alarm_rate_itu_background'])} on site background.")
    lines += ["", smooth,
              "", "Recall vs SNR (v1 / baseline):", "",
              "| SNR (dB) | " + " | ".join(str(c["snr_db"]) for c in v1["recall_vs_snr"]) + " |",
              "|---|" + "---|" * len(v1["recall_vs_snr"]),
              "| CNN v1 | " + " | ".join(pct(c["recall"]) for c in v1["recall_vs_snr"]) + " |"]
    if load("baseline"):
        lines.append("| Baseline | " + " | ".join(pct(c["recall"]) for c in load("baseline")["recall_vs_snr"]) + " |")
    lines += ["", "Hardest non-drone sounds (v1, ESC-50 test fold, share of windows that alarm):", ""]
    worst = sorted(v1["false_alarm_by_class"].items(), key=lambda kv: -kv[1])[:8]
    lines += [f"- {k}: {pct(v)}" for k, v in worst]
    lines += ["", "Per test flight (v1):", "", "| Flight | Windows | Recall | Mean p |", "|---|---|---|---|"]
    lines += [f"| {r['group']} | {r['windows']} | {pct(r['recall'])} | {r['mean_p']:.2f} |" for r in v1["per_flight_recall"]]
(R / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
