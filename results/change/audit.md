# E4: does the split matter?

How much do the E4 conclusions depend on the split between calibration and test?

Two defects of the original splits, found in an external audit (2026-12-23) and while checking it:
    1. E4 over 7 days: windows were split, not channels, so 7 channels are in both sides (at different dates).
    2. Slow drifts (REPORT.md 7.12): no channel is in both sides, but about half of the test channels have a near-copy (|r| > 0.95) in calibration.

Here the margin of each detector is fitted without the channel that is scored and without its near-copies (`cross-fitted`, 5 folds of whole clusters of
channels), and every window is scored once. Clusters: single linkage on the correlation of the daily changes over the whole mission.

27 clusters among the 47 channels. 10 of the 23 test channels of the slow drifts share a cluster with a calibration channel.

## Changes over 7 days (all injected changes, paired rule, target 1/30 d)

| detector | original test | test without the 7 shared channels | cross-fitted, all windows | minus PCA 26 d | FA/30 d, original test | without the 7 | cross-fitted |
|---|---|---|---|---|---|---|---|
| base-pca-fixed26:1h | 0.39 | 0.48 | 0.34 | +0.00 [+0.00, +0.00] | 1.29 | 1.98 | 1.07 |
| base-pca-fixed7:1h | 0.45 | 0.52 | 0.31 | -0.03 [-0.07, +0.05] | 2.36 | 3.3 | 0.86 |
| ref-1h | 0.27 | 0.33 | 0.24 | -0.10 [-0.19, +0.00] | 1.93 | 2.97 | 1.18 |
| ref-5min | 0.14 | 0.15 | 0.15 | -0.20 [-0.35, +0.03] | 0.86 | 1.32 | 1.07 |
| 5M-1h-lag:1d | 0.2 | 0.26 | 0.15 | -0.19 [-0.31, -0.04] | 1.93 | 2.97 | 1.39 |
| 28M-1h-lag:1d | 0.26 | 0.34 | 0.21 | -0.14 [-0.22, -0.00] | 0.86 | 1.32 | 0.75 |
| 28M-1h-lag:7d | 0.25 | 0.32 | 0.21 | -0.13 [-0.24, -0.01] | 1.5 | 2.31 | 0.96 |
| 5M-5min:emb | 0.22 | 0.32 | 0.2 | -0.14 [-0.20, -0.05] | 0.86 | 1.32 | 0.96 |
| 5M-5min-c512:emb | 0.17 | 0.25 | 0.2 | -0.14 [-0.22, -0.02] | 0.64 | 0.99 | 0.86 |
| 28M-5min:emb | 0.12 | 0.18 | 0.19 | -0.15 [-0.23, -0.04] | 0.21 | 0.33 | 0.64 |
| 5M-1h:res | 0.07 | 0.08 | 0.05 | -0.29 [-0.44, -0.07] | 2.14 | 3.3 | 1.5 |
| clim-1h:res | 0.22 | 0.27 | 0.2 | -0.14 [-0.22, -0.02] | 0.43 | 0.66 | 0.86 |

## Slow changes over 60 days (strict rule)

| target | detector | level, original test | level, cross-fitted | minus Mann-Kendall | growth, original test | growth, cross-fitted | minus profile | FA/30 d, original test | FA/30 d, cross-fitted |
|---|---|---|---|---|---|---|---|---|---|
| 1/30d | ar-day-fixed26 | 0.12 | 0.18 | -0.07 [-0.18, +0.02] | 0.23 | 0.26 | +0.05 [-0.01, +0.11] | 1.02 | 0.99 |
| 1/30d | athmos-30d | 0.02 | 0.03 | -0.22 [-0.36, -0.09] | 0.06 | 0.09 | -0.12 [-0.19, -0.06] | 1.1 | 1.03 |
| 1/30d | mann-kendall28 (1 h) | 0.24 | 0.25 | +0.00 [+0.00, +0.00] | 0.1 | 0.09 | -0.11 [-0.20, -0.03] | 0.3 | 0.39 |
| 1/30d | pca-fixed26 | 0.06 | 0.14 | -0.11 [-0.24, -0.04] | 0.12 | 0.18 | -0.02 [-0.13, +0.06] | 0.45 | 0.96 |
| 1/30d | profile-fixed26 | 0.13 | 0.2 | -0.06 [-0.16, +0.04] | 0.14 | 0.2 | +0.00 [+0.00, +0.00] | 0.68 | 0.87 |
| 1/30d | trend-amplitude | 0.04 | 0.03 | -0.22 [-0.38, -0.07] | 0.34 | 0.4 | +0.20 [+0.07, +0.28] | 0.61 | 0.48 |
| 1/30d | trend-any | 0.24 | 0.26 | +0.01 [-0.04, +0.06] | 0.32 | 0.33 | +0.12 [+0.03, +0.24] | 0.3 | 0.32 |
| 1/30d | trend-level | 0.2 | 0.25 | +0.00 [-0.09, +0.05] | 0.11 | 0.1 | -0.10 [-0.19, -0.03] | 0.28 | 0.37 |
| 1/30d | trend-noise | 0 | 0 | -0.25 [-0.39, -0.12] | 0.47 | 0.49 | +0.28 [+0.14, +0.40] | 0.57 | 0.59 |
| 1/100d | ar-day-fixed26 | 0.17 | 0.23 | -0.05 [-0.12, +0.01] | 0.16 | 0.22 | +0.03 [-0.02, +0.08] | 0.29 | 0.3 |
| 1/100d | athmos-30d | 0.01 | 0.02 | -0.26 [-0.41, -0.11] | 0.03 | 0.05 | -0.14 [-0.20, -0.09] | 0.38 | 0.31 |
| 1/100d | mann-kendall28 (1 h) | 0.28 | 0.28 | +0.00 [+0.00, +0.00] | 0.12 | 0.1 | -0.09 [-0.15, -0.02] | 0.11 | 0.26 |
| 1/100d | pca-fixed26 | 0.06 | 0.15 | -0.13 [-0.26, -0.05] | 0.08 | 0.16 | -0.02 [-0.12, +0.04] | 0.28 | 0.33 |
| 1/100d | profile-fixed26 | 0.17 | 0.23 | -0.05 [-0.12, +0.01] | 0.17 | 0.19 | +0.00 [+0.00, +0.00] | 0.16 | 0.26 |
| 1/100d | trend-amplitude | 0.06 | 0.03 | -0.25 [-0.42, -0.08] | 0.48 | 0.58 | +0.39 [+0.21, +0.51] | 0.4 | 0.25 |
| 1/100d | trend-any | 0.28 | 0.29 | +0.01 [-0.02, +0.06] | 0.36 | 0.34 | +0.15 [+0.05, +0.28] | 0.2 | 0.24 |
| 1/100d | trend-level | 0.27 | 0.28 | +0.01 [-0.06, +0.05] | 0.14 | 0.11 | -0.07 [-0.14, +0.00] | 0.1 | 0.24 |
| 1/100d | trend-noise | 0 | 0 | -0.28 [-0.43, -0.12] | 0.65 | 0.68 | +0.49 [+0.34, +0.60] | 0.21 | 0.26 |
