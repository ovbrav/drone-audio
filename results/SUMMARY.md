| Model | Drone recall | Precision | False alarms, ESC-50 (50 sound types) | False alarms, site background | Recall at 0 dB SNR | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline: logistic regression on band stats | 98.5% | 95.0% | 0.8% | 6.0% | 28.6% | 0.9985 |
| **CNN v1 (shipped)** | 100.0% | 94.7% | 1.1% | 2.7% | 86.2% | 1.0000 |
| CNN, 3 seeds (mean ± sd) | 100.0 ± 0.0% | 95.7 ± 0.8% | 0.9 ± 0.2% | 1.6 ± 0.8% | 87.3 ± 0.8% | 1.0000 |
| CNN, temporal split (train early, test on last 20% of session) | 99.9% | 94.9% | 1.4% | 2.0% | 96.9% | 1.0000 |

With 2-second smoothing (v1): recall 100.0%, false alarms 0.8% on ESC-50 and 2.7% on site background.

Recall vs SNR (v1 / baseline):

| SNR (dB) | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|
| CNN v1 | 32.8% | 43.3% | 62.0% | 76.3% | 86.2% | 94.4% | 98.2% | 99.7% |
| Baseline | 5.6% | 9.3% | 14.5% | 21.7% | 28.6% | 42.4% | 60.2% | 85.9% |

Hardest non-drone sounds (v1, ESC-50 test fold, share of windows that alarm):

- crow: 9.7%
- drinking_sipping: 8.5%
- breathing: 7.4%
- mouse_click: 6.2%
- pouring_water: 5.9%
- frog: 4.2%
- clock_tick: 2.8%
- snoring: 1.5%

Per test flight (v1):

| Flight | Windows | Recall | Mean p |
|---|---|---|---|
| drone_interval_01 | 69 | 100.0% | 1.00 |
| drone_interval_02 | 37 | 100.0% | 0.95 |
| drone_interval_04 | 15 | 100.0% | 0.99 |
| drone_interval_06 | 63 | 100.0% | 0.99 |
| drone_interval_12 | 63 | 100.0% | 1.00 |
| drone_interval_19 | 97 | 100.0% | 1.00 |
| drone_interval_24 | 21 | 100.0% | 1.00 |
| drone_interval_25 | 91 | 100.0% | 1.00 |
| drone_interval_27 | 37 | 100.0% | 0.98 |
| drone_interval_28 | 181 | 100.0% | 0.99 |
