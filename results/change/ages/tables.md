# E4: references of several ages

E4 follow-up: does it help to look at slow drifts from references of several ages?

Windows, ramps and strict rule of bench_change_slow.py (REPORT.md 7.12); margins fitted without the scored channel or its near-copies (7.18); target 1 / 100 d.

PART 1, Timestral 5M. Each daily median is compared with the forecasts issued 1, 7, 30 and 60 days before. A forecast sees only the days before it was issued,
drift included. One forecast per day serves the four ages.

    pilot   daily or hourly steps? Decided by the error of the forecast on 2000-2001 of eight channels, without looking at any detection
    z       (value - median) / (interquartile range / 1.349) of the forecast at its own horizon, clipped to +-5 so that no age decides alone
    ages    PRIMARY, fixed in advance: mean of the z of the four ages, one CUSUM, one threshold. An age without 30 days of earlier data is left out of the mean
    others  exploratory: each age alone; the z furthest from zero; old minus recent (mean z of 30 and 60 d minus mean z of 1 and 7 d); forecast gap (forecast of
            1 day before minus that of 60 days before, over the uncertainty of the latter); and the primary one with NaiveEmpirical instead of Timestral (last value plus
            the quantiles of the past h-day changes, median included), or with exactly the last value and the same spread

PART 2, PCA of 24-h windows fitted once on 26 days that ended 1, 3, 6, 12 or 24 months before the calibration of the threshold (which takes the 61 days before the
drift), on the first 26 days of the mission, or refitted every 7 or 28 days without the latest 60 days. Always compared on the same windows.

PART 3 (added on 2026-12-23 after an external audit). In part 2 the threshold is always recent. Here the model and its threshold are both set 0 to 24 months before and
never touched again, without the common margin, which for the PCA often falls outside the grid of thresholds. False alarms are an outcome, not a target. Windows where no threshold was silent are counted
apart, and differences use only the windows with a threshold on both dates. Mann-Kendall has no model: only its threshold ages.

Recommended only if the primary beats Mann-Kendall with a 95 % interval that excludes 0 and similar false alarms. No label is used, except to leave labelled
anomalies out of the windows.

## Pilot: error of the forecast of the daily median, in units of the usual day-to-day change (median of 8 channels)

| age | daily | hourly | last value | CPU s, daily | CPU s, hourly |
|---|---|---|---|---|---|
| 1 | 0.675 | 0.605 | 0.762 | 0.042 | 0.485 |
| 7 | 3.381 | 2.986 | 2.273 | 0.042 | 0.485 |
| 30 | 3.094 | 3.53 | 2.689 | 0.042 | 0.485 |
| 60 | 3.019 | 3.182 | 2.78 | 0.042 | 0.485 |

## Part 1, all windows: 141 of 47 channels, target 1/30d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus Mann-Kendall | minus NaiveEmpirical | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| Timestral, ages 1+7+30+60 d (primary) | 0.21 | 0.17 | 0.22 | 0.24 | 0.84 | -0.04 [-0.12, +0.02] | -0.05 [-0.11, -0.00] | 0 |
| Timestral, furthest age | 0.19 | 0.15 | 0.2 | 0.23 | 0.68 | -0.06 [-0.15, +0.02] | -0.07 [-0.14, -0.01] | 0 |
| Timestral, old minus recent | 0.21 | 0.16 | 0.22 | 0.26 | 0.74 | -0.04 [-0.12, +0.05] | -0.05 [-0.09, -0.01] | 0 |
| Timestral, forecast gap 60-1 d | 0.28 | 0.23 | 0.3 | 0.33 | 0.83 | +0.03 [-0.02, +0.10] | +0.03 [-0.01, +0.07] | 0 |
| Timestral, 1 d ahead | 0.16 | 0.09 | 0.17 | 0.21 | 0.5 | -0.10 [-0.22, -0.01] | -0.10 [-0.20, -0.04] | 0 |
| Timestral, 7 d ahead | 0.16 | 0.12 | 0.17 | 0.2 | 0.64 | -0.09 [-0.20, +0.00] | -0.10 [-0.17, -0.05] | 0 |
| Timestral, 30 d ahead | 0.19 | 0.15 | 0.21 | 0.22 | 0.97 | -0.06 [-0.14, +0.01] | -0.07 [-0.15, -0.01] | 0 |
| Timestral, 60 d ahead | 0.23 | 0.19 | 0.24 | 0.27 | 0.87 | -0.02 [-0.10, +0.05] | -0.02 [-0.10, +0.03] | 0 |
| NaiveEmpirical, ages 1+7+30+60 d | 0.26 | 0.2 | 0.27 | 0.31 | 0.61 | +0.01 [-0.07, +0.09] | +0.00 [+0.00, +0.00] | 0 |
| Last value alone, ages 1+7+30+60 d | 0.26 | 0.2 | 0.28 | 0.31 | 0.61 | +0.01 [-0.06, +0.10] | +0.01 [-0.01, +0.03] | 0 |
| mann-kendall28 (1 h) | 0.25 | 0.22 | 0.26 | 0.28 | 0.39 | +0.00 [+0.00, +0.00] | -0.01 [-0.09, +0.07] | 0 |
| profile-fixed26 | 0.2 | 0.15 | 0.2 | 0.24 | 0.87 | -0.06 [-0.16, +0.04] | -0.06 [-0.14, -0.01] | 0.03 |
| pca-fixed26 | 0.14 | 0.06 | 0.16 | 0.2 | 0.96 | -0.11 [-0.24, -0.04] | -0.12 [-0.26, -0.04] | 0.25 |

## Part 1, all windows: 141 of 47 channels, target 1/100d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus Mann-Kendall | minus NaiveEmpirical | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| Timestral, ages 1+7+30+60 d (primary) | 0.25 | 0.18 | 0.27 | 0.3 | 0.28 | -0.03 [-0.10, +0.05] | -0.00 [-0.06, +0.04] | 0 |
| Timestral, furthest age | 0.27 | 0.19 | 0.28 | 0.32 | 0.27 | -0.01 [-0.08, +0.06] | +0.01 [-0.05, +0.06] | 0 |
| Timestral, old minus recent | 0.26 | 0.2 | 0.26 | 0.3 | 0.28 | -0.02 [-0.09, +0.05] | +0.00 [-0.04, +0.04] | 0 |
| Timestral, forecast gap 60-1 d | 0.28 | 0.21 | 0.3 | 0.33 | 0.28 | +0.00 [-0.06, +0.08] | +0.03 [+0.00, +0.06] | 0 |
| Timestral, 1 d ahead | 0.16 | 0.1 | 0.17 | 0.22 | 0.25 | -0.11 [-0.21, -0.02] | -0.09 [-0.16, -0.03] | 0 |
| Timestral, 7 d ahead | 0.19 | 0.13 | 0.2 | 0.24 | 0.25 | -0.09 [-0.19, +0.00] | -0.06 [-0.15, +0.00] | 0 |
| Timestral, 30 d ahead | 0.26 | 0.18 | 0.27 | 0.33 | 0.32 | -0.02 [-0.10, +0.05] | +0.01 [-0.08, +0.07] | 0 |
| Timestral, 60 d ahead | 0.27 | 0.21 | 0.28 | 0.31 | 0.29 | -0.01 [-0.07, +0.05] | +0.01 [-0.04, +0.05] | 0 |
| NaiveEmpirical, ages 1+7+30+60 d | 0.25 | 0.16 | 0.28 | 0.32 | 0.28 | -0.02 [-0.09, +0.06] | +0.00 [+0.00, +0.00] | 0 |
| Last value alone, ages 1+7+30+60 d | 0.27 | 0.18 | 0.3 | 0.33 | 0.29 | -0.00 [-0.08, +0.08] | +0.02 [-0.00, +0.05] | 0 |
| mann-kendall28 (1 h) | 0.28 | 0.23 | 0.29 | 0.31 | 0.26 | +0.00 [+0.00, +0.00] | +0.02 [-0.06, +0.09] | 0 |
| profile-fixed26 | 0.23 | 0.11 | 0.27 | 0.31 | 0.26 | -0.05 [-0.12, +0.01] | -0.02 [-0.09, +0.02] | 0.03 |
| pca-fixed26 | 0.15 | 0.07 | 0.15 | 0.22 | 0.33 | -0.13 [-0.26, -0.05] | -0.11 [-0.26, -0.01] | 0.25 |

## Part 1, windows where the four ages exist during the whole calibration: 139 of 47 channels, target 1/30d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus Mann-Kendall | minus NaiveEmpirical | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| Timestral, ages 1+7+30+60 d (primary) | 0.21 | 0.17 | 0.22 | 0.24 | 0.85 | -0.04 [-0.12, +0.02] | -0.05 [-0.11, -0.00] | 0 |
| Timestral, furthest age | 0.2 | 0.15 | 0.2 | 0.23 | 0.69 | -0.06 [-0.15, +0.02] | -0.07 [-0.14, -0.01] | 0 |
| Timestral, old minus recent | 0.21 | 0.17 | 0.22 | 0.26 | 0.75 | -0.04 [-0.12, +0.05] | -0.05 [-0.09, -0.01] | 0 |
| Timestral, forecast gap 60-1 d | 0.29 | 0.23 | 0.3 | 0.33 | 0.83 | +0.03 [-0.02, +0.10] | +0.03 [-0.01, +0.07] | 0 |
| Timestral, 1 d ahead | 0.16 | 0.09 | 0.17 | 0.21 | 0.48 | -0.10 [-0.22, -0.01] | -0.10 [-0.20, -0.04] | 0 |
| Timestral, 7 d ahead | 0.16 | 0.12 | 0.17 | 0.2 | 0.65 | -0.09 [-0.20, +0.00] | -0.10 [-0.17, -0.05] | 0 |
| Timestral, 30 d ahead | 0.2 | 0.15 | 0.21 | 0.23 | 0.98 | -0.06 [-0.14, +0.01] | -0.07 [-0.15, -0.01] | 0 |
| Timestral, 60 d ahead | 0.24 | 0.19 | 0.25 | 0.27 | 0.87 | -0.02 [-0.10, +0.05] | -0.03 [-0.10, +0.03] | 0 |
| NaiveEmpirical, ages 1+7+30+60 d | 0.26 | 0.2 | 0.28 | 0.31 | 0.62 | +0.01 [-0.07, +0.09] | +0.00 [+0.00, +0.00] | 0 |
| Last value alone, ages 1+7+30+60 d | 0.27 | 0.21 | 0.29 | 0.31 | 0.62 | +0.01 [-0.06, +0.10] | +0.01 [-0.01, +0.03] | 0 |
| mann-kendall28 (1 h) | 0.26 | 0.23 | 0.26 | 0.28 | 0.38 | +0.00 [+0.00, +0.00] | -0.01 [-0.09, +0.07] | 0 |
| profile-fixed26 | 0.2 | 0.15 | 0.21 | 0.24 | 0.88 | -0.06 [-0.16, +0.04] | -0.06 [-0.14, -0.01] | 0.03 |
| pca-fixed26 | 0.14 | 0.06 | 0.16 | 0.2 | 0.97 | -0.11 [-0.24, -0.04] | -0.12 [-0.26, -0.04] | 0.24 |

## Part 1, windows where the four ages exist during the whole calibration: 139 of 47 channels, target 1/100d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus Mann-Kendall | minus NaiveEmpirical | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| Timestral, ages 1+7+30+60 d (primary) | 0.25 | 0.18 | 0.27 | 0.3 | 0.28 | -0.03 [-0.10, +0.05] | -0.00 [-0.06, +0.04] | 0 |
| Timestral, furthest age | 0.27 | 0.19 | 0.29 | 0.33 | 0.27 | -0.01 [-0.08, +0.06] | +0.01 [-0.05, +0.06] | 0 |
| Timestral, old minus recent | 0.26 | 0.2 | 0.27 | 0.31 | 0.28 | -0.02 [-0.09, +0.05] | +0.00 [-0.04, +0.04] | 0 |
| Timestral, forecast gap 60-1 d | 0.28 | 0.21 | 0.31 | 0.34 | 0.28 | +0.00 [-0.06, +0.08] | +0.03 [+0.00, +0.06] | 0 |
| Timestral, 1 d ahead | 0.16 | 0.09 | 0.17 | 0.22 | 0.24 | -0.12 [-0.21, -0.03] | -0.09 [-0.16, -0.03] | 0 |
| Timestral, 7 d ahead | 0.19 | 0.14 | 0.2 | 0.24 | 0.25 | -0.09 [-0.19, +0.00] | -0.06 [-0.15, +0.00] | 0 |
| Timestral, 30 d ahead | 0.26 | 0.18 | 0.27 | 0.33 | 0.31 | -0.02 [-0.10, +0.05] | +0.01 [-0.08, +0.07] | 0 |
| Timestral, 60 d ahead | 0.27 | 0.21 | 0.28 | 0.31 | 0.29 | -0.01 [-0.07, +0.05] | +0.01 [-0.04, +0.05] | 0 |
| NaiveEmpirical, ages 1+7+30+60 d | 0.26 | 0.16 | 0.28 | 0.32 | 0.29 | -0.02 [-0.09, +0.06] | +0.00 [+0.00, +0.00] | 0 |
| Last value alone, ages 1+7+30+60 d | 0.27 | 0.18 | 0.31 | 0.33 | 0.29 | -0.00 [-0.08, +0.08] | +0.02 [-0.00, +0.05] | 0 |
| mann-kendall28 (1 h) | 0.28 | 0.23 | 0.29 | 0.31 | 0.26 | +0.00 [+0.00, +0.00] | +0.02 [-0.06, +0.09] | 0 |
| profile-fixed26 | 0.23 | 0.11 | 0.27 | 0.32 | 0.27 | -0.05 [-0.12, +0.01] | -0.02 [-0.09, +0.02] | 0.03 |
| pca-fixed26 | 0.15 | 0.07 | 0.15 | 0.22 | 0.33 | -0.13 [-0.26, -0.05] | -0.11 [-0.26, -0.01] | 0.24 |

## Part 2, ageing without the common margin (descriptive, added after seeing the tables below), 61 windows

| detector | silent threshold, median | no silent threshold | FA / 30 d at that threshold | 95 % CI | windows with a false alarm |
|---|---|---|---|---|---|
| PCA, 1 month old | 5229.53 | 0.31 | 6.48 | 2.85 to 13.32 | 0.62 |
| PCA, 3 months old | 9435.61 | 0.26 | 4.87 | 1.55 to 11.80 | 0.53 |
| PCA, 6 months old | 9435.61 | 0.31 | 3.23 | 1.52 to 6.08 | 0.45 |
| PCA, 12 months old | 9435.61 | 0.26 | 3.52 | 2.00 to 6.12 | 0.56 |
| PCA, just fitted | 9435.61 | 0.3 | 4.35 | 2.07 to 8.21 | 0.6 |
| PCA, start of the mission | 11487 | 0.26 | 4.34 | 2.18 to 8.39 | 0.6 |
| PCA, refitted every 7 d, latest 60 d left out | 9435.61 | 0.33 | 9.34 | 5.18 to 16.59 | 0.61 |
| PCA, refitted every 28 d, latest 60 d left out | 9435.61 | 0.33 | 9.32 | 4.47 to 18.48 | 0.73 |
| PCA, 24 months old | 7750.58 | 0.2 | 2.76 | 1.61 to 4.33 | 0.49 |
| mann-kendall28 (1 h) | 84.01 | 0 | 0.39 | 0.25 to 0.57 | 0.51 |

## Part 2, windows with 24 months of history: 61 of 45 channels, target 1/30d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus just fitted | minus Mann-Kendall | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| PCA, 1 month old | 0.12 | 0.05 | 0.09 | 0.22 | 1.07 | +0.01 [-0.02, +0.03] | -0.07 [-0.21, +0.01] | 0.31 |
| PCA, 3 months old | 0.1 | 0.04 | 0.09 | 0.18 | 1.05 | -0.01 [-0.08, +0.03] | -0.09 [-0.21, -0.01] | 0.26 |
| PCA, 6 months old | 0.11 | 0.05 | 0.12 | 0.16 | 1.04 | -0.01 [-0.05, +0.05] | -0.08 [-0.18, -0.02] | 0.31 |
| PCA, 12 months old | 0.15 | 0.05 | 0.16 | 0.24 | 1.3 | +0.03 [-0.02, +0.08] | -0.05 [-0.16, +0.03] | 0.26 |
| PCA, 24 months old | 0.12 | 0.03 | 0.1 | 0.23 | 1.44 | +0.01 [-0.05, +0.05] | -0.07 [-0.18, +0.00] | 0.2 |
| PCA, just fitted | 0.11 | 0.07 | 0.11 | 0.16 | 1.01 | +0.00 [+0.00, +0.00] | -0.08 [-0.20, -0.00] | 0.3 |
| PCA, start of the mission | 0.13 | 0.02 | 0.13 | 0.24 | 1.29 | +0.01 [-0.02, +0.05] | -0.07 [-0.18, +0.01] | 0.26 |
| PCA, refitted every 7 d, latest 60 d left out | 0.08 | 0.03 | 0.05 | 0.15 | 0.93 | -0.04 [-0.13, +0.02] | -0.12 [-0.26, -0.02] | 0.33 |
| PCA, refitted every 28 d, latest 60 d left out | 0.05 | 0 | 0.03 | 0.11 | 0.88 | -0.07 [-0.13, +0.00] | -0.14 [-0.27, -0.06] | 0.33 |
| mann-kendall28 (1 h) | 0.19 | 0.17 | 0.19 | 0.22 | 0.39 | +0.08 [+0.00, +0.20] | +0.00 [+0.00, +0.00] | 0 |

Interval of each rate, 27 groups of channels:

| detector | drifts found | 95 % CI |
|---|---|---|
| PCA, 1 month old | 0.12 | 0.00 to 0.24 |
| PCA, 3 months old | 0.1 | 0.02 to 0.19 |
| PCA, 6 months old | 0.11 | 0.03 to 0.21 |
| PCA, 12 months old | 0.15 | 0.04 to 0.25 |
| PCA, 24 months old | 0.12 | 0.02 to 0.21 |
| PCA, just fitted | 0.11 | 0.00 to 0.24 |
| PCA, start of the mission | 0.13 | 0.03 to 0.24 |
| PCA, refitted every 7 d, latest 60 d left out | 0.08 | 0.00 to 0.15 |
| PCA, refitted every 28 d, latest 60 d left out | 0.05 | 0.00 to 0.11 |
| mann-kendall28 (1 h) | 0.19 | 0.08 to 0.33 |

## Part 2, windows with 24 months of history: 61 of 45 channels, target 1/100d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus just fitted | minus Mann-Kendall | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| PCA, 1 month old | 0.08 | 0.03 | 0.09 | 0.11 | 0.29 | +0.05 [-0.02, +0.13] | -0.13 [-0.25, -0.04] | 0.31 |
| PCA, 3 months old | 0.02 | 0 | 0.02 | 0.04 | 0.53 | -0.01 [-0.07, +0.04] | -0.18 [-0.31, -0.07] | 0.26 |
| PCA, 6 months old | 0.05 | 0.01 | 0.05 | 0.09 | 0.35 | +0.02 [+0.00, +0.05] | -0.15 [-0.27, -0.05] | 0.31 |
| PCA, 12 months old | 0.07 | 0.01 | 0.06 | 0.13 | 0.61 | +0.04 [-0.02, +0.09] | -0.14 [-0.25, -0.05] | 0.26 |
| PCA, 24 months old | 0.03 | 0 | 0.02 | 0.07 | 0.95 | +0.00 [-0.04, +0.03] | -0.17 [-0.30, -0.06] | 0.2 |
| PCA, just fitted | 0.03 | 0 | 0.04 | 0.05 | 0.61 | +0.00 [+0.00, +0.00] | -0.17 [-0.29, -0.07] | 0.3 |
| PCA, start of the mission | 0.08 | 0.02 | 0.04 | 0.16 | 0.37 | +0.05 [+0.00, +0.10] | -0.13 [-0.23, -0.05] | 0.26 |
| PCA, refitted every 7 d, latest 60 d left out | 0.06 | 0.02 | 0.06 | 0.1 | 0.29 | +0.03 [-0.03, +0.08] | -0.14 [-0.27, -0.05] | 0.33 |
| PCA, refitted every 28 d, latest 60 d left out | 0.06 | 0.02 | 0.04 | 0.11 | 0.42 | +0.03 [-0.03, +0.08] | -0.14 [-0.27, -0.05] | 0.33 |
| mann-kendall28 (1 h) | 0.2 | 0.15 | 0.22 | 0.24 | 0.24 | +0.17 [+0.07, +0.29] | +0.00 [+0.00, +0.00] | 0 |

Interval of each rate, 27 groups of channels:

| detector | drifts found | 95 % CI |
|---|---|---|
| PCA, 1 month old | 0.08 | 0.01 to 0.16 |
| PCA, 3 months old | 0.02 | 0.00 to 0.05 |
| PCA, 6 months old | 0.05 | 0.01 to 0.11 |
| PCA, 12 months old | 0.07 | 0.01 to 0.12 |
| PCA, 24 months old | 0.03 | 0.01 to 0.06 |
| PCA, just fitted | 0.03 | 0.00 to 0.08 |
| PCA, start of the mission | 0.08 | 0.02 to 0.14 |
| PCA, refitted every 7 d, latest 60 d left out | 0.06 | 0.00 to 0.13 |
| PCA, refitted every 28 d, latest 60 d left out | 0.06 | 0.00 to 0.14 |
| mann-kendall28 (1 h) | 0.2 | 0.08 to 0.34 |

## Part 2, ageing without the common margin (descriptive, added after seeing the tables below), 109 windows

| detector | silent threshold, median | no silent threshold | FA / 30 d at that threshold | 95 % CI | windows with a false alarm |
|---|---|---|---|---|---|
| PCA, 1 month old | 4295.63 | 0.27 | 4.31 | 2.29 to 8.58 | 0.61 |
| PCA, 3 months old | 6366.47 | 0.26 | 3.65 | 1.66 to 8.05 | 0.57 |
| PCA, 6 months old | 7750.58 | 0.3 | 6.48 | 1.45 to 20.52 | 0.51 |
| PCA, 12 months old | 7750.58 | 0.21 | 2.96 | 1.69 to 5.47 | 0.5 |
| PCA, just fitted | 7750.58 | 0.23 | 3.18 | 1.96 to 5.55 | 0.63 |
| PCA, start of the mission | 9435.61 | 0.28 | 3.51 | 2.20 to 6.40 | 0.61 |
| PCA, refitted every 7 d, latest 60 d left out | 7750.58 | 0.31 | 6.25 | 3.71 to 11.09 | 0.65 |
| PCA, refitted every 28 d, latest 60 d left out | 7750.58 | 0.28 | 7.42 | 3.99 to 13.95 | 0.71 |
| mann-kendall28 (1 h) | 69 | 0 | 0.37 | 0.26 to 0.49 | 0.48 |

## Part 2, windows with 12 months of history: 109 of 47 channels, target 1/30d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus just fitted | minus Mann-Kendall | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| PCA, 1 month old | 0.17 | 0.08 | 0.17 | 0.24 | 1.03 | +0.03 [-0.04, +0.12] | -0.09 [-0.25, +0.01] | 0.27 |
| PCA, 3 months old | 0.17 | 0.06 | 0.2 | 0.25 | 0.99 | +0.03 [-0.01, +0.10] | -0.09 [-0.22, -0.00] | 0.26 |
| PCA, 6 months old | 0.2 | 0.11 | 0.22 | 0.27 | 2.21 | +0.06 [+0.00, +0.13] | -0.06 [-0.19, +0.02] | 0.3 |
| PCA, 12 months old | 0.15 | 0.05 | 0.15 | 0.25 | 1.06 | +0.01 [-0.05, +0.07] | -0.11 [-0.22, -0.04] | 0.21 |
| PCA, just fitted | 0.14 | 0.06 | 0.15 | 0.2 | 1.03 | +0.00 [+0.00, +0.00] | -0.12 [-0.26, -0.03] | 0.23 |
| PCA, start of the mission | 0.17 | 0.05 | 0.19 | 0.27 | 1.01 | +0.03 [-0.02, +0.10] | -0.09 [-0.22, -0.01] | 0.28 |
| PCA, refitted every 7 d, latest 60 d left out | 0.14 | 0.08 | 0.13 | 0.22 | 0.91 | +0.01 [-0.04, +0.06] | -0.11 [-0.25, -0.03] | 0.31 |
| PCA, refitted every 28 d, latest 60 d left out | 0.12 | 0.06 | 0.11 | 0.19 | 0.94 | -0.02 [-0.07, +0.03] | -0.14 [-0.26, -0.06] | 0.28 |
| mann-kendall28 (1 h) | 0.26 | 0.24 | 0.26 | 0.28 | 0.37 | +0.12 [+0.03, +0.26] | +0.00 [+0.00, +0.00] | 0 |

## Part 2, windows with 12 months of history: 109 of 47 channels, target 1/100d

| detector | drifts found | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | FA / 30 d | minus just fitted | minus Mann-Kendall | windows without a threshold |
|---|---|---|---|---|---|---|---|---|
| PCA, 1 month old | 0.14 | 0.05 | 0.16 | 0.21 | 0.33 | -0.03 [-0.07, +0.01] | -0.14 [-0.26, -0.07] | 0.27 |
| PCA, 3 months old | 0.09 | 0.02 | 0.08 | 0.17 | 0.34 | -0.08 [-0.17, +0.00] | -0.19 [-0.30, -0.10] | 0.26 |
| PCA, 6 months old | 0.09 | 0.02 | 0.09 | 0.15 | 0.97 | -0.08 [-0.19, +0.00] | -0.20 [-0.31, -0.10] | 0.3 |
| PCA, 12 months old | 0.03 | 0 | 0.03 | 0.07 | 0.44 | -0.14 [-0.28, +0.00] | -0.25 [-0.38, -0.12] | 0.21 |
| PCA, just fitted | 0.17 | 0.09 | 0.18 | 0.24 | 0.36 | +0.00 [+0.00, +0.00] | -0.11 [-0.25, -0.03] | 0.23 |
| PCA, start of the mission | 0.15 | 0.06 | 0.17 | 0.22 | 0.61 | -0.02 [-0.05, +0.01] | -0.13 [-0.26, -0.05] | 0.28 |
| PCA, refitted every 7 d, latest 60 d left out | 0.15 | 0.09 | 0.13 | 0.22 | 0.23 | -0.02 [-0.05, +0.01] | -0.14 [-0.27, -0.05] | 0.31 |
| PCA, refitted every 28 d, latest 60 d left out | 0.16 | 0.1 | 0.15 | 0.23 | 0.28 | -0.01 [-0.03, +0.00] | -0.12 [-0.26, -0.03] | 0.28 |
| mann-kendall28 (1 h) | 0.28 | 0.25 | 0.29 | 0.31 | 0.27 | +0.11 [+0.03, +0.25] | +0.00 [+0.00, +0.00] | 0 |

## Part 3, model and threshold never touched again, 61 windows with 24 months of history, no common margin

| detector | months since set up | windows with a threshold | FA / 30 d in them | FA minus just set up | windows with a false alarm | drifts found | found minus just set up |
|---|---|---|---|---|---|---|---|
| PCA | 0 | 43 of 61 | 4.35 | +0.00 [+0.00, +0.00] | 0.6 | 0.13 | +0.00 [+0.00, +0.00] |
| PCA | 1 | 41 of 61 | 7.68 | +2.07 [-0.50, +6.15] | 0.66 | 0.13 | +0.00 [-0.06, +0.09] |
| PCA | 3 | 45 of 61 | 4.73 | -1.55 [-5.27, +0.69] | 0.67 | 0.11 | -0.04 [-0.14, +0.08] |
| PCA | 6 | 40 of 61 | 9.1 | +5.87 [-3.06, +12.70] | 0.75 | 0.08 | -0.09 [-0.25, +0.12] |
| PCA | 12 | 50 of 61 | 10.03 | +3.00 [-4.06, +9.63] | 0.7 | 0.1 | -0.04 [-0.08, +0.01] |
| PCA | 24 | 44 of 61 | 1.86 | -2.34 [-6.77, +0.06] | 0.5 | 0.11 | -0.04 [-0.17, +0.10] |
| Mann-Kendall | 0 | 61 of 61 | 0.39 | +0.00 [+0.00, +0.00] | 0.51 | 0.19 | +0.00 [+0.00, +0.00] |
| Mann-Kendall | 1 | 61 of 61 | 0.43 | +0.04 [-0.09, +0.21] | 0.54 | 0.18 | -0.02 [-0.08, +0.05] |
| Mann-Kendall | 3 | 61 of 61 | 0.3 | -0.09 [-0.28, +0.13] | 0.39 | 0.27 | +0.08 [-0.01, +0.16] |
| Mann-Kendall | 6 | 61 of 61 | 1.07 | +0.67 [-0.07, +2.09] | 0.38 | 0.26 | +0.06 [-0.02, +0.15] |
| Mann-Kendall | 12 | 61 of 61 | 0.48 | +0.08 [-0.23, +0.64] | 0.39 | 0.27 | +0.07 [-0.03, +0.19] |
| Mann-Kendall | 24 | 61 of 61 | 0.39 | +0.00 [-0.18, +0.27] | 0.44 | 0.23 | +0.04 [-0.06, +0.11] |

## Part 3, model and threshold never touched again, 109 windows with 12 months of history, no common margin

| detector | months since set up | windows with a threshold | FA / 30 d in them | FA minus just set up | windows with a false alarm | drifts found | found minus just set up |
|---|---|---|---|---|---|---|---|
| PCA | 0 | 84 of 109 | 3.18 | +0.00 [+0.00, +0.00] | 0.63 | 0.12 | +0.00 [+0.00, +0.00] |
| PCA | 1 | 76 of 109 | 5.73 | +1.75 [+0.27, +4.36] | 0.62 | 0.13 | +0.02 [-0.03, +0.08] |
| PCA | 3 | 85 of 109 | 5.05 | +0.85 [-2.50, +3.75] | 0.62 | 0.13 | +0.01 [-0.11, +0.12] |
| PCA | 6 | 79 of 109 | 6.94 | +3.52 [-0.69, +6.97] | 0.72 | 0.09 | -0.04 [-0.20, +0.09] |
| PCA | 12 | 83 of 109 | 7.36 | +2.25 [-2.78, +7.61] | 0.67 | 0.09 | -0.04 [-0.14, +0.05] |
| Mann-Kendall | 0 | 109 of 109 | 0.37 | +0.00 [+0.00, +0.00] | 0.48 | 0.26 | +0.00 [+0.00, +0.00] |
| Mann-Kendall | 1 | 109 of 109 | 0.37 | +0.00 [-0.08, +0.12] | 0.49 | 0.24 | -0.02 [-0.05, +0.03] |
| Mann-Kendall | 3 | 109 of 109 | 0.3 | -0.06 [-0.19, +0.07] | 0.41 | 0.31 | +0.05 [-0.02, +0.13] |
| Mann-Kendall | 6 | 109 of 109 | 0.75 | +0.38 [-0.07, +1.19] | 0.39 | 0.29 | +0.03 [-0.04, +0.10] |
| Mann-Kendall | 12 | 109 of 109 | 0.4 | +0.04 [-0.17, +0.38] | 0.39 | 0.32 | +0.06 [-0.01, +0.13] |

## Cost, one thread

| method | CPU ms per channel-day | s per day, 47 channels | peak RAM of the process, MB |
|---|---|---|---|
| Mann-Kendall | 0.19 | 0.01 | 255.43 |
| PCA, refitted every day (worst case) | 3.07 | 0.14 | 256.91 |
| Timestral 5M, four ages (one forecast a day) | 20.89 | 0.98 | 493.88 |
