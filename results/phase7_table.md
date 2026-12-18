# Phase 7 results: every labelled channel, static and dynamic threshold

Scored rows: W = 250 to the end of each test file. Written by `python -m src.full_run report`; every number comes from `phase7_summary.csv`, `phase7_per_channel.csv`. The per-channel file leaves out the random detector, whose 20 seeds are summed up in the table. No point adjustment. The columns are explained in `phase6_starters_table.md`.

**LSTM forecaster and 1D-CNN autoencoder: not run yet on all channels.**

## All labelled channels

81 channels, 104 events (61 point, 43 contextual).

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 66 | 1846 | 38 | 0.035 | 0.635 | 0.065 | 0.043 | 0.721 | 0.512 | 3.422% | 0.164 | 0.043 | 0.068 | 0.047 | 95.7 | P-14 |
| Isolation Forest | dynamic | 3 | 1 | 101 | 0.750 | 0.029 | 0.056 | 0.125 | 0.049 | 0.000 | 0.180% | 0.344 | 0.005 | 0.009 | 0.001 | 100.0 | none |
| PCA | static | 74 | 1873 | 30 | 0.038 | 0.712 | 0.072 | 0.047 | 0.869 | 0.488 | 15.907% | 0.331 | 0.404 | 0.363 | 0.216 | 100.0 | D-5 R-1 A-8 A-9 M-6 P-15 P-14 M-7 |
| PCA | dynamic | 56 | 147 | 48 | 0.276 | 0.538 | 0.365 | 0.306 | 0.672 | 0.349 | 9.730% | 0.304 | 0.227 | 0.260 | 0.143 | 100.0 | none |
| Random scores (20 seeds, mean ± std) | static | 76.8 ± 2.6 | 4620.8 ± 232.8 | 27.2 ± 2.6 | 0.016 ± 0.001 | 0.738 ± 0.025 | 0.032 ± 0.002 | 0.020 ± 0.001 | 0.718 ± 0.037 | 0.766 ± 0.048 | 2.413% ± 0.355 | 0.170 ± 0.037 | 0.032 ± 0.011 | 0.054 ± 0.018 | 0.054 ± 0.017 | 56.2 ± 31.9 | D-12 4/20 |
| Random scores (20 seeds, mean ± std) | dynamic | 0.1 ± 0.2 | 0.7 ± 0.7 | 104.0 ± 0.2 | n/a ± n/a | 0.000 ± 0.002 | 0.001 ± 0.004 | 0.002 ± 0.010 | 0.001 ± 0.004 | 0.000 ± 0.000 | 0.029% ± 0.028 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.001 ± 0.002 | n/a ± n/a | none |
| Last value (sanity) | static | 88 | 1947 | 16 | 0.043 | 0.846 | 0.082 | 0.053 | 0.934 | 0.721 | 6.705% | 0.328 | 0.169 | 0.223 | 0.152 | 100.0 | A-5 A-9 C-2 P-14 D-16 |
| Last value (sanity) | dynamic | 45 | 5 | 59 | 0.900 | 0.433 | 0.584 | 0.740 | 0.508 | 0.326 | 2.467% | 0.506 | 0.096 | 0.161 | 0.031 | 100.0 | none |
| Last value (sanity) | dynamic, no sensor check | 69 | 24 | 35 | 0.742 | 0.663 | 0.701 | 0.725 | 0.803 | 0.465 | 4.464% | 0.486 | 0.166 | 0.248 | 0.075 | 100.0 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 86 | 13 | 18 | 0.869 | 0.827 | 0.847 | 0.860 | 0.902 | 0.721 | 5.381% | 0.596 | 0.246 | 0.349 | 0.078 | 100.0 | none |

## Without the channels whose test sensor does not span [-1, 1]

70 channels, 92 events (57 point, 35 contextual).

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 55 | 1662 | 37 | 0.032 | 0.598 | 0.061 | 0.040 | 0.702 | 0.429 | 3.276% | 0.158 | 0.041 | 0.065 | 0.044 | 90.6 | P-14 |
| Isolation Forest | dynamic | 2 | 1 | 90 | 0.667 | 0.022 | 0.042 | 0.096 | 0.035 | 0.000 | 0.174% | 0.287 | 0.004 | 0.008 | 0.001 | 99.3 | none |
| PCA | static | 62 | 1650 | 30 | 0.036 | 0.674 | 0.069 | 0.045 | 0.860 | 0.371 | 16.202% | 0.336 | 0.430 | 0.378 | 0.224 | 100.0 | D-5 R-1 A-8 A-9 P-15 P-14 M-7 |
| PCA | dynamic | 48 | 139 | 44 | 0.257 | 0.522 | 0.344 | 0.286 | 0.702 | 0.229 | 9.243% | 0.287 | 0.209 | 0.242 | 0.133 | 100.0 | none |
| Random scores (20 seeds, mean ± std) | static | 66.8 ± 2.2 | 4420.2 ± 239.5 | 25.2 ± 2.2 | 0.015 ± 0.001 | 0.726 ± 0.024 | 0.029 ± 0.002 | 0.019 ± 0.001 | 0.715 ± 0.036 | 0.743 ± 0.054 | 2.440% ± 0.371 | 0.170 ± 0.039 | 0.034 ± 0.012 | 0.056 ± 0.019 | 0.055 ± 0.018 | 56.4 ± 31.0 | D-12 4/20 |
| Random scores (20 seeds, mean ± std) | dynamic | 0.1 ± 0.2 | 0.7 ± 0.7 | 92.0 ± 0.2 | n/a ± n/a | 0.001 ± 0.002 | 0.001 ± 0.005 | 0.003 ± 0.012 | 0.001 ± 0.004 | 0.000 ± 0.000 | 0.030% ± 0.030 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.001 ± 0.002 | n/a ± n/a | none |
| Last value (sanity) | static | 76 | 1800 | 16 | 0.041 | 0.826 | 0.077 | 0.050 | 0.930 | 0.657 | 6.858% | 0.324 | 0.175 | 0.228 | 0.156 | 100.0 | A-5 A-9 C-2 P-14 D-16 |
| Last value (sanity) | dynamic | 40 | 4 | 52 | 0.909 | 0.435 | 0.588 | 0.746 | 0.509 | 0.314 | 2.275% | 0.536 | 0.096 | 0.163 | 0.029 | 100.0 | none |
| Last value (sanity) | dynamic, no sensor check | 64 | 23 | 28 | 0.736 | 0.696 | 0.715 | 0.727 | 0.825 | 0.486 | 4.363% | 0.499 | 0.172 | 0.255 | 0.078 | 100.0 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 76 | 13 | 16 | 0.854 | 0.826 | 0.840 | 0.848 | 0.895 | 0.714 | 5.087% | 0.599 | 0.241 | 0.343 | 0.075 | 100.0 | none |

Left out of the second table (11): M-6, M-1, M-2, M-3, M-4, M-5, F-4, F-5, T-8, D-15, F-8. NASA says the sensor was scaled with the test file's minimum and maximum. That gives a range of exactly [-1, 1], which these channels do not have.

The training sensor never changes in 16 channels: A-1, D-2, G-2, D-7, P-4, D-8, D-9, D-12, B-1, R-1, D-13, M-6, S-2, T-5, C-2, D-14. They are in both tables unless listed above, and marked in `phase7_per_channel.csv`.

Check: 40 rows of the starter channels (Isolation Forest, PCA, last value, NASA) are identical to `phase6_starters_per_channel.csv`.
