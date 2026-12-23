# E4: deployment choices

E4 follow-up: how much history does a slow-drift monitor need, how long does it last and how often should it be refitted?

Windows, ramps, thresholds and strict rule of bench_change_slow.py, restricted to the windows with 270 days of earlier data, so that every
row is measured on the same data. Base detector: fixed hourly profile + CUSUM (26 days, fitted once, in the original experiment).

    history   the profile is fitted on 7 to 180 days
    age       a 26-day profile that is 0 to 180 days old when the calibration starts
    refit     the profile is refitted every week or every 4 weeks on the 26 or 60 days that end `gap` days earlier
    silent    days used to set the threshold of the channel (14, 30, 60), for the profile and for the Mann-Kendall trend
    trend     window of the Mann-Kendall trend: 14 to 56 days

122 windows, 47 channels.

## Target 1/30d per channel

| detector | test channels | all | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | median day | FA/30 d test | FA/30 d at the silent threshold |
|---|---|---|---|---|---|---|---|---|
| profile 26 d, fitted once | 0.14 | 0.21 | 0.16 | 0.23 | 0.25 | 27.29 | 0.67 | 1.99 |
| profile 7 d, fitted once | 0.14 | 0.15 | 0.12 | 0.16 | 0.18 | 27.46 | 1.14 | 1.03 |
| profile 14 d, fitted once | 0.14 | 0.23 | 0.18 | 0.23 | 0.26 | 25.71 | 0.66 | 1.67 |
| profile 60 d, fitted once | 0.15 | 0.21 | 0.15 | 0.23 | 0.26 | 27.42 | 0.45 | 1.83 |
| profile 120 d, fitted once | 0.17 | 0.22 | 0.14 | 0.24 | 0.29 | 28.29 | 0.35 | 2.13 |
| profile 180 d, fitted once | 0.17 | 0.23 | 0.14 | 0.25 | 0.29 | 29.19 | 0.37 | 1.97 |
| profile 26 d, already 30 d old | 0.15 | 0.2 | 0.15 | 0.22 | 0.25 | 27.5 | 0.62 | 1.43 |
| profile 26 d, already 90 d old | 0.17 | 0.22 | 0.12 | 0.24 | 0.29 | 31.17 | 0.45 | 1.83 |
| profile 26 d, already 180 d old | 0.2 | 0.23 | 0.16 | 0.24 | 0.29 | 29.31 | 0.64 | 1.2 |
| profile 26 d, refit every 7 d, gap 0 d | 0.05 | 0.13 | 0.07 | 0.14 | 0.18 | 24.5 | 0.53 | 1.55 |
| profile 26 d, refit every 7 d, gap 30 d | 0.15 | 0.19 | 0.14 | 0.21 | 0.23 | 27.73 | 0.5 | 1.43 |
| profile 26 d, refit every 7 d, gap 60 d | 0.15 | 0.22 | 0.12 | 0.24 | 0.3 | 30.71 | 0.2 | 2.5 |
| profile 60 d, refit every 7 d, gap 60 d | 0.16 | 0.22 | 0.12 | 0.25 | 0.28 | 28.54 | 0.61 | 2.33 |
| profile 26 d, refit every 28 d, gap 0 d | 0.12 | 0.17 | 0.09 | 0.18 | 0.24 | 20.4 | 0.34 | 1.87 |
| profile 26 d, refit every 28 d, gap 30 d | 0.13 | 0.2 | 0.1 | 0.22 | 0.27 | 28.04 | 0.25 | 2.21 |
| profile 26 d, refit every 28 d, gap 60 d | 0.18 | 0.19 | 0.12 | 0.22 | 0.25 | 30.38 | 0.8 | 1.84 |
| profile 60 d, refit every 28 d, gap 60 d | 0.17 | 0.22 | 0.14 | 0.24 | 0.27 | 28.83 | 0.87 | 2.32 |
| trend 14 d | 0.23 | 0.27 | 0.24 | 0.27 | 0.3 | 14.04 | 0.26 | 0.31 |
| trend 21 d | 0.27 | 0.28 | 0.26 | 0.28 | 0.3 | 17.04 | 0.27 | 0.34 |
| trend 28 d | 0.26 | 0.26 | 0.24 | 0.25 | 0.28 | 19.04 | 0.27 | 0.36 |
| trend 42 d | 0.2 | 0.22 | 0.19 | 0.23 | 0.25 | 27.04 | 0.39 | 0.4 |
| trend 56 d | 0.16 | 0.21 | 0.17 | 0.22 | 0.23 | 30.04 | 0.56 | 0.48 |
| profile 26 d, fitted once, 14 silent days | 0.22 | 0.26 | 0.2 | 0.27 | 0.3 | 23.08 | 0.84 | 9.05 |
| trend 28 d, 14 silent days | 0.26 | 0.28 | 0.23 | 0.3 | 0.32 | 22.04 | 0.52 | 2.98 |
| profile 26 d, fitted once, 30 silent days | 0.19 | 0.22 | 0.16 | 0.23 | 0.25 | 24.9 | 0.41 | 3.91 |
| trend 28 d, 30 silent days | 0.26 | 0.25 | 0.24 | 0.25 | 0.25 | 19.04 | 0.6 | 0.95 |

Difference on test channels:

| detector | minus profile 26 d, fitted once | low | high |
|---|---|---|---|
| profile 7 d, fitted once | 0 | -0.04 | 0.04 |
| profile 14 d, fitted once | 0 | -0.01 | 0.01 |
| profile 60 d, fitted once | 0.01 | -0.02 | 0.05 |
| profile 120 d, fitted once | 0.03 | -0.02 | 0.09 |
| profile 180 d, fitted once | 0.03 | -0.01 | 0.08 |
| profile 26 d, already 30 d old | 0.01 | -0.01 | 0.03 |
| profile 26 d, already 90 d old | 0.02 | -0.02 | 0.08 |
| profile 26 d, already 180 d old | 0.05 | -0.01 | 0.12 |
| profile 26 d, refit every 7 d, gap 0 d | -0.09 | -0.17 | -0.02 |
| profile 26 d, refit every 7 d, gap 30 d | 0.01 | -0.03 | 0.06 |
| profile 26 d, refit every 7 d, gap 60 d | 0.01 | -0.04 | 0.07 |
| profile 60 d, refit every 7 d, gap 60 d | 0.01 | -0.04 | 0.07 |
| profile 26 d, refit every 28 d, gap 0 d | -0.02 | -0.08 | 0.05 |
| profile 26 d, refit every 28 d, gap 30 d | -0.01 | -0.06 | 0.04 |
| profile 26 d, refit every 28 d, gap 60 d | 0.04 | -0.02 | 0.09 |
| profile 60 d, refit every 28 d, gap 60 d | 0.02 | -0.03 | 0.09 |
| trend 14 d | 0.09 | 0.01 | 0.18 |
| trend 21 d | 0.12 | -0 | 0.24 |
| trend 28 d | 0.11 | -0.01 | 0.24 |
| trend 42 d | 0.05 | -0.07 | 0.18 |
| trend 56 d | 0.02 | -0.09 | 0.15 |
| profile 26 d, fitted once, 14 silent days | 0.07 | 0.03 | 0.12 |
| trend 28 d, 14 silent days | 0.12 | 0.05 | 0.21 |
| profile 26 d, fitted once, 30 silent days | 0.05 | -0.01 | 0.11 |
| trend 28 d, 30 silent days | 0.12 | -0.01 | 0.24 |

## Target 1/100d per channel

| detector | test channels | all | 0.02 sigma/d | 0.05 sigma/d | 0.1 sigma/d | median day | FA/30 d test | FA/30 d at the silent threshold |
|---|---|---|---|---|---|---|---|---|
| profile 26 d, fitted once | 0.16 | 0.25 | 0.13 | 0.29 | 0.33 | 28.71 | 0.17 | 1.99 |
| profile 7 d, fitted once | 0.19 | 0.27 | 0.19 | 0.3 | 0.32 | 27.92 | 0.2 | 1.03 |
| profile 14 d, fitted once | 0.16 | 0.23 | 0.12 | 0.27 | 0.3 | 28.44 | 0.17 | 1.67 |
| profile 60 d, fitted once | 0.19 | 0.27 | 0.14 | 0.31 | 0.36 | 30.15 | 0.07 | 1.83 |
| profile 120 d, fitted once | 0.18 | 0.24 | 0.1 | 0.28 | 0.34 | 33.25 | 0.04 | 2.13 |
| profile 180 d, fitted once | 0.2 | 0.25 | 0.11 | 0.29 | 0.36 | 32.88 | 0.04 | 1.97 |
| profile 26 d, already 30 d old | 0.19 | 0.22 | 0.11 | 0.24 | 0.3 | 31 | 0.13 | 1.43 |
| profile 26 d, already 90 d old | 0.15 | 0.22 | 0.07 | 0.26 | 0.34 | 34.71 | 0.08 | 1.83 |
| profile 26 d, already 180 d old | 0.16 | 0.24 | 0.13 | 0.27 | 0.32 | 32.29 | 0.04 | 1.2 |
| profile 26 d, refit every 7 d, gap 0 d | 0.04 | 0.11 | 0.03 | 0.13 | 0.17 | 26.38 | 0.08 | 1.55 |
| profile 26 d, refit every 7 d, gap 30 d | 0.17 | 0.24 | 0.12 | 0.27 | 0.34 | 27.38 | 0.14 | 1.43 |
| profile 26 d, refit every 7 d, gap 60 d | 0.17 | 0.23 | 0.13 | 0.24 | 0.32 | 33.02 | 0.02 | 2.5 |
| profile 60 d, refit every 7 d, gap 60 d | 0.2 | 0.26 | 0.14 | 0.28 | 0.34 | 30.08 | 0.16 | 2.33 |
| profile 26 d, refit every 28 d, gap 0 d | 0.1 | 0.16 | 0.06 | 0.17 | 0.26 | 28 | 0.04 | 1.87 |
| profile 26 d, refit every 28 d, gap 30 d | 0.17 | 0.23 | 0.11 | 0.25 | 0.33 | 31.06 | 0.02 | 2.21 |
| profile 26 d, refit every 28 d, gap 60 d | 0.19 | 0.24 | 0.14 | 0.25 | 0.33 | 29.17 | 0.16 | 1.84 |
| profile 60 d, refit every 28 d, gap 60 d | 0.2 | 0.27 | 0.14 | 0.29 | 0.37 | 32.21 | 0.18 | 2.32 |
| trend 14 d | 0.28 | 0.33 | 0.3 | 0.34 | 0.34 | 14.04 | 0.15 | 0.31 |
| trend 21 d | 0.27 | 0.29 | 0.26 | 0.3 | 0.31 | 19.04 | 0.23 | 0.34 |
| trend 28 d | 0.3 | 0.31 | 0.25 | 0.33 | 0.35 | 22.04 | 0.1 | 0.36 |
| trend 42 d | 0.17 | 0.24 | 0.2 | 0.23 | 0.28 | 30.04 | 0.19 | 0.4 |
| trend 56 d | 0.18 | 0.23 | 0.2 | 0.23 | 0.26 | 32.04 | 0.44 | 0.48 |
| profile 26 d, fitted once, 14 silent days | 0.23 | 0.31 | 0.2 | 0.34 | 0.39 | 29.75 | 0.47 | 9.05 |
| trend 28 d, 14 silent days | 0.26 | 0.3 | 0.25 | 0.3 | 0.36 | 28.04 | 0.21 | 2.98 |
| profile 26 d, fitted once, 30 silent days | 0.21 | 0.28 | 0.18 | 0.32 | 0.35 | 28.15 | 0.07 | 3.91 |
| trend 28 d, 30 silent days | 0.26 | 0.29 | 0.25 | 0.3 | 0.33 | 26.04 | 0.18 | 0.95 |

Difference on test channels:

| detector | minus profile 26 d, fitted once | low | high |
|---|---|---|---|
| profile 7 d, fitted once | 0.03 | -0.04 | 0.11 |
| profile 14 d, fitted once | -0.01 | -0.05 | 0.03 |
| profile 60 d, fitted once | 0.03 | -0.01 | 0.07 |
| profile 120 d, fitted once | 0.02 | -0.03 | 0.09 |
| profile 180 d, fitted once | 0.04 | -0.02 | 0.12 |
| profile 26 d, already 30 d old | 0.03 | -0.03 | 0.1 |
| profile 26 d, already 90 d old | -0.01 | -0.07 | 0.07 |
| profile 26 d, already 180 d old | -0 | -0.05 | 0.05 |
| profile 26 d, refit every 7 d, gap 0 d | -0.12 | -0.23 | -0.02 |
| profile 26 d, refit every 7 d, gap 30 d | 0.01 | -0.06 | 0.08 |
| profile 26 d, refit every 7 d, gap 60 d | 0.01 | -0.05 | 0.08 |
| profile 60 d, refit every 7 d, gap 60 d | 0.04 | -0.01 | 0.11 |
| profile 26 d, refit every 28 d, gap 0 d | -0.06 | -0.15 | 0.03 |
| profile 26 d, refit every 28 d, gap 30 d | 0.01 | -0.07 | 0.09 |
| profile 26 d, refit every 28 d, gap 60 d | 0.03 | -0.04 | 0.11 |
| profile 60 d, refit every 28 d, gap 60 d | 0.04 | -0.02 | 0.13 |
| trend 14 d | 0.11 | 0.02 | 0.23 |
| trend 21 d | 0.11 | -0.04 | 0.24 |
| trend 28 d | 0.13 | 0.02 | 0.25 |
| trend 42 d | 0.01 | -0.11 | 0.13 |
| trend 56 d | 0.02 | -0.07 | 0.13 |
| profile 26 d, fitted once, 14 silent days | 0.07 | 0 | 0.13 |
| trend 28 d, 14 silent days | 0.1 | 0 | 0.21 |
| profile 26 d, fitted once, 30 silent days | 0.05 | -0.01 | 0.13 |
| trend 28 d, 30 silent days | 0.1 | -0 | 0.2 |
