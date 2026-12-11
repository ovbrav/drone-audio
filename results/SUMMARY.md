| Model | Drone recall | Precision | False alarms, ESC-50 (50 sound types) | False alarms, site background | Recall at 0 dB SNR | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline: logistic regression on band stats | 96.9% | 96.3% | 0.5% | 5.3% | 24.3% | 0.9986 |
| CNN v1 (before the loudness fix) | 100.0% | 94.7% | 1.1% | 2.7% | 86.2% | 1.0000 |
| **CNN v2 (shipped)** | 100.0% | 90.2% | 2.2% | 0.7% | 89.9% | 1.0000 |
| CNN, 3 seeds (mean ± sd) | 100.0 ± 0.1% | 91.5 ± 1.9% | 1.9 ± 0.4% | 0.9 ± 0.8% | 84.7 ± 4.0% | 0.9999 |
| CNN, temporal split (train early, test on last 20% of session) | 100.0% | 92.4% | 2.1% | 3.5% | 97.3% | 1.0000 |

With 2-second smoothing (v2): recall 100.0%, false alarms 1.5% on ESC-50 and 0.0% on site background.

Recall vs SNR (v2 / baseline):

| SNR (dB) | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|
| CNN v2 | 23.0% | 36.5% | 54.3% | 73.9% | 89.9% | 97.0% | 98.7% | 99.7% |
| Baseline | 5.9% | 8.8% | 13.8% | 18.0% | 24.3% | 38.0% | 55.6% | 80.4% |

Loudness check (same test audio, turned up or down):

- v2: site background false alarms at +0/+10/+20 dB: 0.7% / 0.0% / 1.3%; drone recall at -10/-20/-30 dB: 100.0% / 100.0% / 100.0%
- v1: site background false alarms at +0/+10/+20 dB: 2.7% / 4.0% / 76.7%; drone recall at -10/-20/-30 dB: 99.9% / 98.4% / 91.7%

Hardest non-drone sounds (v2, ESC-50 test fold, share of windows that alarm):

- sea_waves: 12.5%
- car_horn: 11.1%
- mouse_click: 10.9%
- keyboard_typing: 10.0%
- engine: 9.7%
- crackling_fire: 7.0%
- train: 6.9%
- crow: 5.6%

Per test flight (v2):

| Flight | Windows | Recall | Mean p |
|---|---|---|---|
| drone_interval_01 | 69 | 100.0% | 1.00 |
| drone_interval_02 | 37 | 100.0% | 0.99 |
| drone_interval_04 | 15 | 100.0% | 1.00 |
| drone_interval_06 | 63 | 100.0% | 1.00 |
| drone_interval_12 | 63 | 100.0% | 1.00 |
| drone_interval_19 | 97 | 100.0% | 1.00 |
| drone_interval_24 | 21 | 100.0% | 1.00 |
| drone_interval_25 | 91 | 100.0% | 1.00 |
| drone_interval_27 | 37 | 100.0% | 1.00 |
| drone_interval_28 | 181 | 100.0% | 1.00 |
