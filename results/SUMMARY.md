| Model | Drone recall | Precision | False alarms, ESC-50 (50 sound types) | False alarms, site background | Recall at 0 dB SNR | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline: logistic regression on band stats | 98.5% | 94.9% | 0.8% | 6.0% | 28.2% | 0.9983 |
| **CNN v1 (shipped)** | 97.2% | 87.6% | 0.8% | 44.0% | 57.0% | 0.9974 |

With 2-second smoothing (v1): recall 98.2%, false alarms 0.7% on ESC-50 and 42.7% on site background.

Recall vs SNR (v1 / baseline):

| SNR (dB) | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|---|
| CNN v1 | 9.3% | 18.1% | 26.9% | 40.1% | 57.0% | 72.1% | 81.3% | 94.4% |
| Baseline | 5.6% | 9.5% | 14.2% | 21.7% | 28.2% | 42.9% | 60.5% | 85.2% |

Hardest non-drone sounds (v1, ESC-50 test fold, share of windows that alarm):

- water_drops: 15.0%
- drinking_sipping: 8.5%
- crickets: 8.3%
- insects: 7.1%
- pouring_water: 1.5%
- thunderstorm: 1.4%
- airplane: 0.0%
- breathing: 0.0%

Per test flight (v1):

| Flight | Windows | Recall | Mean p |
|---|---|---|---|
| drone_interval_01 | 69 | 100.0% | 0.95 |
| drone_interval_02 | 37 | 83.8% | 0.77 |
| drone_interval_04 | 15 | 73.3% | 0.75 |
| drone_interval_06 | 63 | 100.0% | 0.94 |
| drone_interval_12 | 63 | 100.0% | 0.93 |
| drone_interval_19 | 97 | 100.0% | 0.94 |
| drone_interval_24 | 21 | 95.2% | 0.87 |
| drone_interval_25 | 91 | 100.0% | 0.89 |
| drone_interval_27 | 37 | 94.6% | 0.90 |
| drone_interval_28 | 181 | 96.7% | 0.89 |
