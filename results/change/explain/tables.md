# E4: context given with each alarm

40 synthetic hosts, changes caught within 7 days at 1 false alarm / 30 d (calibration and test hosts together: nothing here was tuned). See scripts/explain_change.py for the rules.

## Share of alarms whose explanation names the change (up / down / shape)

| detector | caught | most common answer | native | card | native, level/ramp | card, level/ramp | native, shape | card, shape | onset error h (median abs) | onset within 24 h |
|---|---|---|---|---|---|---|---|---|---|---|
| base-pca-fixed26:1h | 214 | 0.36 | 0.82 | 0.85 | 0.81 | 0.97 | 0.84 | 0.62 | 18.4 | 0.56 |
| base-pca-fixed7:1h | 246 | 0.38 | 0.72 | 0.8 | 0.69 | 0.97 | 0.78 | 0.52 | 24.05 | 0.5 |
| base-ar-short-fixed26:1h | 119 | 0.46 | 0.21 | 0.94 | 0.18 | 1 | 0.55 | 0.36 | 13.19 | 0.73 |
| base-kf-q1e-2:1h | 95 | 0.39 | 0.74 | 0.87 | 0.57 | 0.93 | 1 | 0.78 | 12.98 | 0.57 |
| dmd-fix-d48h-b7-h6h:1h | 150 | 0.4 | 0.25 | 0.85 | 0.02 | 0.99 | 1 | 0.37 | 16.67 | 0.93 |
| ref-1h | 164 | 0.4 | 0.34 | 0.87 | 0.13 | 0.99 | 1 | 0.47 | 11.54 | 0.72 |
| clim-1h:res | 120 | 0.49 | 0.16 | 0.95 | 0.11 | 1 | 1 | 0 | 12.01 | 0.79 |
| 5M-1h:res | 35 | 0.43 | 0.23 | 0.83 | 0 | 0.93 | 1 | 0.5 | 20.56 | 0.63 |
| 28M-1h:res | 60 | 0.42 | 0.42 | 0.78 | 0 | 0.86 | 1 | 0.68 | 20.56 | 0.62 |
| 5M-1h:emb | 89 | 0.49 |  | 0.97 |  | 0.98 |  | 0.67 | 29.09 | 0.44 |
| 28M-1h:emb | 80 | 0.48 |  | 0.94 |  | 0.96 |  | 0.78 | 29.43 | 0.26 |
| base-mp-m24:1h | 39 | 0.41 |  | 0.69 |  | 0.63 |  | 0.83 | 24.6 | 0.46 |

## Context card: true kind (rows) against the named kind, one row per change (first detector that caught it)

| fine_truth | cycle amplitude | cycle timing | level | noise |
|---|---|---|---|---|
| cycle amplitude | 1 | 2 | 12 | 0 |
| cycle timing | 13 | 9 | 24 | 16 |
| level | 0 | 3 | 176 | 7 |
| noise | 0 | 2 | 16 | 30 |

## Context card: share with the right kind, all alarms

| kind | mag | size | mean |
|---|---|---|---|
| amplitude | 0.1 | 12 | 0 |
| amplitude | 0.25 | 9 | 0.22 |
| amplitude | 0.5 | 15 | 0.13 |
| level | 0.25 | 33 | 0.88 |
| level | 0.5 | 68 | 0.97 |
| level | 1 | 113 | 0.96 |
| level | 2 | 187 | 0.95 |
| period | 0.01 | 38 | 0.13 |
| period | 0.03 | 39 | 0.15 |
| period | 0.1 | 35 | 0.17 |
| phase | 0.05 | 17 | 0.24 |
| phase | 0.15 | 22 | 0.14 |
| phase | 0.45 | 37 | 0.14 |
| ramp | 0.25 | 100 | 0.99 |
| ramp | 0.5 | 143 | 0.99 |
| ramp | 1 | 193 | 0.99 |
| ramp | 2 | 220 | 1 |
| variance | 1.25 | 30 | 0.27 |
| variance | 1.5 | 37 | 0.65 |
| variance | 2 | 63 | 0.83 |
