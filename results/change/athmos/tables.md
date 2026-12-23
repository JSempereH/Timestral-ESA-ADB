# E4: ATHMoS-like monitor and trends of daily descriptors

E4 follow-up: an ATHMoS-like monitor and trend tests on daily descriptors, on drifts that take weeks.

Same 141 windows, thresholds and strict rule as bench_change_slow.py (run its `build` first, and `bench_patterns.py prepare`, which makes the
1-min grid). Two kinds of slow change, watched for 60 days:

    level   ramps of 0.02, 0.05 and 0.1 sigma/day, both directions
    growth  the deviations from the mean of the last 28 days grow 1, 2 or 4 % per day (cycle and noise get larger)

    athmos-30d     refitted every day on the last 30 days
    athmos-365d    refitted every week on the last year without its own confirmed detections (only windows with a year of history)
    trend-*        Mann-Kendall on 28 daily values of: level, noise (minute scale), amplitude (daily 5-95 % range), any of the three

## All windows: 141 of 47 channels, target 1/30d per channel

| detector | level: test | level: all | level: median day | growth: test | growth: all | growth: median day | growth 1%/d | growth 2%/d | growth 4%/d | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend-any | 0.24 | 0.26 | 27 | 0.32 | 0.33 | 31 | 0.28 | 0.33 | 0.37 | 0.3 | 0.49 | 0 |
| trend-level | 0.2 | 0.25 | 24 | 0.11 | 0.1 | 40 | 0.09 | 0.1 | 0.11 | 0.28 | 0.51 | 0 |
| mann-kendall28 (1 h) | 0.24 | 0.25 | 21.04 | 0.1 | 0.09 | 31.54 | 0.08 | 0.09 | 0.1 | 0.3 | 0.5 | 0 |
| profile-fixed26 | 0.13 | 0.2 | 27.42 | 0.14 | 0.21 | 44.67 | 0.09 | 0.2 | 0.35 | 0.68 | 0.38 | 0.03 |
| ar-day-fixed26 | 0.12 | 0.17 | 29.73 | 0.23 | 0.25 | 43.35 | 0.12 | 0.25 | 0.37 | 1.02 | 0.38 | 0.03 |
| pca-fixed26 | 0.06 | 0.14 | 32.21 | 0.12 | 0.17 | 36.33 | 0.11 | 0.14 | 0.26 | 0.45 | 0.22 | 0.25 |
| athmos-30d | 0.02 | 0.03 | 34.06 | 0.06 | 0.11 | 20.75 | 0.08 | 0.09 | 0.17 | 1.1 | 0.29 | 0 |
| trend-amplitude | 0.04 | 0.03 | 47 | 0.34 | 0.4 | 20 | 0.36 | 0.42 | 0.43 | 0.61 | 0.52 | 0 |
| trend-noise | 0 | 0 |  | 0.47 | 0.49 | 23 | 0.45 | 0.48 | 0.52 | 0.57 | 0.46 | 0 |

ramp, difference on test channels:

| detector | minus mann-kendall28 (1 h) | low | high |
|---|---|---|---|
| ar-day-fixed26 | -0.12 | -0.24 | 0.01 |
| athmos-30d | -0.21 | -0.36 | -0.08 |
| pca-fixed26 | -0.18 | -0.32 | -0.07 |
| profile-fixed26 | -0.11 | -0.22 | 0 |
| trend-amplitude | -0.2 | -0.36 | -0.06 |
| trend-any | 0 | -0.08 | 0.09 |
| trend-level | -0.03 | -0.16 | 0.06 |
| trend-noise | -0.24 | -0.38 | -0.11 |

growth, difference on test channels:

| detector | minus profile-fixed26 | low | high |
|---|---|---|---|
| ar-day-fixed26 | 0.09 | 0.03 | 0.14 |
| athmos-30d | -0.08 | -0.14 | -0.03 |
| mann-kendall28 (1 h) | -0.04 | -0.13 | 0.05 |
| pca-fixed26 | -0.02 | -0.09 | 0.06 |
| trend-amplitude | 0.2 | 0.04 | 0.35 |
| trend-any | 0.18 | 0.04 | 0.34 |
| trend-level | -0.03 | -0.12 | 0.05 |
| trend-noise | 0.33 | 0.22 | 0.46 |

## All windows: 141 of 47 channels, target 1/100d per channel

| detector | level: test | level: all | level: median day | growth: test | growth: all | growth: median day | growth 1%/d | growth 2%/d | growth 4%/d | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mann-kendall28 (1 h) | 0.28 | 0.3 | 23.54 | 0.12 | 0.12 | 39.54 | 0.08 | 0.12 | 0.16 | 0.11 | 0.26 | 0 |
| trend-level | 0.27 | 0.3 | 26 | 0.14 | 0.13 | 43 | 0.1 | 0.13 | 0.16 | 0.1 | 0.25 | 0 |
| trend-any | 0.28 | 0.3 | 29 | 0.36 | 0.36 | 32 | 0.3 | 0.36 | 0.41 | 0.2 | 0.34 | 0 |
| profile-fixed26 | 0.17 | 0.25 | 30.12 | 0.17 | 0.22 | 42.62 | 0.14 | 0.18 | 0.33 | 0.16 | 0.17 | 0.03 |
| ar-day-fixed26 | 0.17 | 0.22 | 31.85 | 0.16 | 0.21 | 45.6 | 0.13 | 0.18 | 0.33 | 0.29 | 0.16 | 0.03 |
| pca-fixed26 | 0.06 | 0.15 | 35.67 | 0.08 | 0.16 | 40.25 | 0.11 | 0.17 | 0.21 | 0.28 | 0.05 | 0.25 |
| trend-amplitude | 0.06 | 0.03 | 43.5 | 0.48 | 0.5 | 21 | 0.45 | 0.51 | 0.54 | 0.4 | 0.4 | 0 |
| athmos-30d | 0.01 | 0.02 | 38.67 | 0.03 | 0.06 | 1.71 | 0.04 | 0.06 | 0.09 | 0.38 | 0.14 | 0 |
| trend-noise | 0 | 0 |  | 0.65 | 0.68 | 27 | 0.59 | 0.71 | 0.74 | 0.21 | 0.19 | 0 |

ramp, difference on test channels:

| detector | minus mann-kendall28 (1 h) | low | high |
|---|---|---|---|
| ar-day-fixed26 | -0.11 | -0.22 | -0.01 |
| athmos-30d | -0.27 | -0.42 | -0.14 |
| pca-fixed26 | -0.22 | -0.36 | -0.1 |
| profile-fixed26 | -0.11 | -0.22 | -0 |
| trend-amplitude | -0.22 | -0.39 | -0.07 |
| trend-any | -0.01 | -0.06 | 0.04 |
| trend-level | -0.01 | -0.05 | 0.01 |
| trend-noise | -0.28 | -0.43 | -0.15 |

growth, difference on test channels:

| detector | minus profile-fixed26 | low | high |
|---|---|---|---|
| ar-day-fixed26 | -0.01 | -0.08 | 0.08 |
| athmos-30d | -0.14 | -0.23 | -0.05 |
| mann-kendall28 (1 h) | -0.05 | -0.16 | 0.05 |
| pca-fixed26 | -0.09 | -0.18 | 0 |
| trend-amplitude | 0.31 | 0.14 | 0.48 |
| trend-any | 0.19 | 0.06 | 0.34 |
| trend-level | -0.03 | -0.16 | 0.12 |
| trend-noise | 0.47 | 0.33 | 0.61 |

## Windows with a year of history: 113 of 47 channels, target 1/30d per channel

| detector | level: test | level: all | level: median day | growth: test | growth: all | growth: median day | growth 1%/d | growth 2%/d | growth 4%/d | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend-level | 0.22 | 0.27 | 22 | 0.11 | 0.1 | 36.5 | 0.09 | 0.1 | 0.12 | 0.24 | 0.48 | 0 |
| trend-any | 0.25 | 0.26 | 26.5 | 0.33 | 0.34 | 31 | 0.29 | 0.34 | 0.38 | 0.27 | 0.48 | 0 |
| mann-kendall28 (1 h) | 0.25 | 0.25 | 21.04 | 0.12 | 0.09 | 31.04 | 0.08 | 0.09 | 0.1 | 0.27 | 0.48 | 0 |
| profile-fixed26 | 0.13 | 0.19 | 27.42 | 0.14 | 0.22 | 44.12 | 0.1 | 0.21 | 0.34 | 0.79 | 0.41 | 0.03 |
| ar-day-fixed26 | 0.11 | 0.18 | 28.67 | 0.23 | 0.25 | 43.21 | 0.12 | 0.25 | 0.38 | 1.2 | 0.4 | 0.04 |
| pca-fixed26 | 0.04 | 0.13 | 30.48 | 0.11 | 0.17 | 34.65 | 0.11 | 0.12 | 0.27 | 0.5 | 0.24 | 0.23 |
| athmos-365d | 0.04 | 0.06 | 41.15 | 0.24 | 0.25 | 29.18 | 0.13 | 0.27 | 0.36 | 0.59 | 0.28 | 0 |
| trend-amplitude | 0.04 | 0.03 | 47 | 0.32 | 0.39 | 20 | 0.34 | 0.41 | 0.42 | 0.57 | 0.53 | 0 |
| athmos-30d | 0.01 | 0.03 | 36.21 | 0.06 | 0.12 | 23.88 | 0.08 | 0.1 | 0.19 | 1.14 | 0.32 | 0 |
| trend-noise | 0 | 0 |  | 0.52 | 0.49 | 24 | 0.45 | 0.49 | 0.54 | 0.5 | 0.44 | 0 |

ramp, difference on test channels:

| detector | minus mann-kendall28 (1 h) | low | high |
|---|---|---|---|
| ar-day-fixed26 | -0.14 | -0.29 | 0.02 |
| athmos-30d | -0.24 | -0.39 | -0.11 |
| athmos-365d | -0.22 | -0.35 | -0.1 |
| pca-fixed26 | -0.21 | -0.36 | -0.09 |
| profile-fixed26 | -0.13 | -0.27 | 0 |
| trend-amplitude | -0.22 | -0.38 | -0.07 |
| trend-any | -0.01 | -0.11 | 0.09 |
| trend-level | -0.04 | -0.17 | 0.06 |
| trend-noise | -0.25 | -0.41 | -0.12 |

growth, difference on test channels:

| detector | minus profile-fixed26 | low | high |
|---|---|---|---|
| ar-day-fixed26 | 0.09 | 0.02 | 0.16 |
| athmos-30d | -0.08 | -0.16 | -0.02 |
| athmos-365d | 0.1 | -0.05 | 0.24 |
| mann-kendall28 (1 h) | -0.02 | -0.12 | 0.09 |
| pca-fixed26 | -0.03 | -0.1 | 0.04 |
| trend-amplitude | 0.18 | 0.02 | 0.35 |
| trend-any | 0.19 | 0.04 | 0.35 |
| trend-level | -0.03 | -0.14 | 0.08 |
| trend-noise | 0.38 | 0.24 | 0.53 |

## Windows with a year of history: 113 of 47 channels, target 1/100d per channel

| detector | level: test | level: all | level: median day | growth: test | growth: all | growth: median day | growth 1%/d | growth 2%/d | growth 4%/d | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trend-any | 0.29 | 0.31 | 29 | 0.39 | 0.38 | 32 | 0.33 | 0.38 | 0.44 | 0.19 | 0.33 | 0 |
| mann-kendall28 (1 h) | 0.3 | 0.31 | 23.04 | 0.13 | 0.13 | 41.04 | 0.1 | 0.12 | 0.17 | 0.1 | 0.25 | 0 |
| trend-level | 0.27 | 0.31 | 23 | 0.16 | 0.13 | 40 | 0.11 | 0.13 | 0.15 | 0.14 | 0.32 | 0 |
| profile-fixed26 | 0.17 | 0.24 | 30.21 | 0.15 | 0.2 | 43.92 | 0.12 | 0.17 | 0.3 | 0.13 | 0.18 | 0.03 |
| ar-day-fixed26 | 0.17 | 0.23 | 29.69 | 0.15 | 0.19 | 44.88 | 0.12 | 0.17 | 0.29 | 0.26 | 0.15 | 0.04 |
| pca-fixed26 | 0.06 | 0.13 | 37.38 | 0.08 | 0.13 | 41.46 | 0.04 | 0.12 | 0.22 | 0.01 | 0.03 | 0.23 |
| athmos-365d | 0.03 | 0.04 | 39.88 | 0.18 | 0.18 | 29.1 | 0.1 | 0.16 | 0.27 | 0.13 | 0.18 | 0 |
| trend-amplitude | 0.07 | 0.04 | 42 | 0.46 | 0.48 | 21 | 0.42 | 0.5 | 0.53 | 0.37 | 0.41 | 0 |
| athmos-30d | 0 | 0.01 | 41.62 | 0.04 | 0.05 | 0.68 | 0.04 | 0.05 | 0.06 | 0.31 | 0.13 | 0 |
| trend-noise | 0 | 0 |  | 0.65 | 0.66 | 28 | 0.56 | 0.69 | 0.73 | 0.18 | 0.19 | 0 |

ramp, difference on test channels:

| detector | minus mann-kendall28 (1 h) | low | high |
|---|---|---|---|
| ar-day-fixed26 | -0.13 | -0.26 | -0.02 |
| athmos-30d | -0.3 | -0.45 | -0.16 |
| athmos-365d | -0.27 | -0.43 | -0.14 |
| pca-fixed26 | -0.23 | -0.36 | -0.12 |
| profile-fixed26 | -0.13 | -0.26 | -0.02 |
| trend-amplitude | -0.23 | -0.4 | -0.06 |
| trend-any | -0.01 | -0.08 | 0.04 |
| trend-level | -0.03 | -0.11 | 0.03 |
| trend-noise | -0.3 | -0.45 | -0.16 |

growth, difference on test channels:

| detector | minus profile-fixed26 | low | high |
|---|---|---|---|
| ar-day-fixed26 | 0 | -0.09 | 0.08 |
| athmos-30d | -0.11 | -0.19 | -0.02 |
| athmos-365d | 0.04 | -0.08 | 0.16 |
| mann-kendall28 (1 h) | -0.01 | -0.14 | 0.11 |
| pca-fixed26 | -0.07 | -0.16 | 0.03 |
| trend-amplitude | 0.32 | 0.15 | 0.49 |
| trend-any | 0.25 | 0.1 | 0.4 |
| trend-level | 0.01 | -0.11 | 0.14 |
| trend-noise | 0.51 | 0.36 | 0.66 |
