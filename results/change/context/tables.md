# E4: discounting the normal movement of a channel

E4 follow-up: does discounting the normal movement of a channel uncover more slow drifts?

Many channels wander by themselves, which hides the drifts (REPORT.md 7.12). Here the daily level of each channel is corrected with what is known about the
state of the spacecraft before the trend test:

    raw              no correction (reference)
    commands         telecommands of the day: 123 counts, and their 7-day average
    context          commands and the 53 channels that are not monitored, leaving out those of the group of the watched channel. PRIMARY, fixed in advance
    context, shared  the same, when the drift also reaches the auxiliary channels of the same subsystem, as a real degradation could
    no plan hours    the daily median without the hours of the mission plan (events.csv, operations of up to 3 days). Primary use of the plan, fixed in advance
    plan             linear correction with the hours per day of each of the 25 kinds of operation of the plan, long phases included, and their 7-day average
    last year        the level minus that of the same dates one year before (15-day median); only windows with enough history

The correction is linear, fitted once on all the days before the calibration (at least 60). It is estimated on 7-day differences: two series that wander on
their own look related if their levels are compared. Ridge penalty by cross-validation in contiguous blocks; no correction if it does not predict better than nothing.
Windows, drifts, thresholds and strict rule of bench_change_slow.py; the trend is Mann-Kendall on 28 daily medians.

## Cross-fitted, windows with history for last year: 109

| target | method | drifts found | minus raw | FA / 30 d | windows without a usable threshold |
|---|---|---|---|---|---|
| 1/30d | raw | 0.26 | +0.00 [+0.00, +0.00] | 0.38 | 0 |
| 1/30d | commands | 0.25 | -0.01 [-0.08, +0.05] | 0.52 | 0 |
| 1/30d | context | 0.33 | +0.08 [+0.01, +0.13] | 0.35 | 0 |
| 1/30d | context, shared | 0.34 | +0.08 [+0.02, +0.14] | 0.35 | 0 |
| 1/30d | no plan hours | 0.24 | -0.01 [-0.07, +0.03] | 0.39 | 0 |
| 1/30d | plan | 0.29 | +0.04 [-0.02, +0.13] | 0.4 | 0 |
| 1/30d | last year | 0.26 | +0.00 [-0.07, +0.07] | 0.29 | 0 |
| 1/100d | raw | 0.28 | +0.00 [+0.00, +0.00] | 0.28 | 0 |
| 1/100d | commands | 0.32 | +0.04 [-0.01, +0.11] | 0.28 | 0 |
| 1/100d | context | 0.34 | +0.06 [-0.01, +0.11] | 0.28 | 0 |
| 1/100d | context, shared | 0.35 | +0.07 [-0.00, +0.12] | 0.28 | 0 |
| 1/100d | no plan hours | 0.31 | +0.03 [-0.03, +0.09] | 0.25 | 0 |
| 1/100d | plan | 0.33 | +0.05 [+0.00, +0.14] | 0.25 | 0 |
| 1/100d | last year | 0.26 | -0.02 [-0.10, +0.04] | 0.28 | 0 |

## Cross-fitted, all windows: 141

| target | method | drifts found | minus raw | FA / 30 d | windows without a usable threshold |
|---|---|---|---|---|---|
| 1/30d | raw | 0.25 | +0.00 [+0.00, +0.00] | 0.4 | 0 |
| 1/30d | commands | 0.25 | +0.00 [-0.06, +0.05] | 0.52 | 0 |
| 1/30d | context | 0.31 | +0.06 [-0.02, +0.12] | 0.36 | 0 |
| 1/30d | context, shared | 0.32 | +0.07 [-0.01, +0.13] | 0.36 | 0 |
| 1/30d | no plan hours | 0.24 | -0.01 [-0.06, +0.04] | 0.42 | 0 |
| 1/30d | plan | 0.27 | +0.02 [-0.03, +0.10] | 0.39 | 0 |
| 1/100d | raw | 0.27 | +0.00 [+0.00, +0.00] | 0.28 | 0 |
| 1/100d | commands | 0.3 | +0.03 [-0.02, +0.08] | 0.27 | 0 |
| 1/100d | context | 0.32 | +0.04 [-0.04, +0.10] | 0.32 | 0 |
| 1/100d | context, shared | 0.32 | +0.05 [-0.03, +0.10] | 0.32 | 0 |
| 1/100d | no plan hours | 0.29 | +0.01 [-0.03, +0.07] | 0.27 | 0 |
| 1/100d | plan | 0.31 | +0.03 [-0.00, +0.10] | 0.27 | 0 |

## All windows: 141, target 1/30d per channel

| detector | level: test | level: all | level: median day | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|
| context, shared | 0.29 | 0.32 | 25 | 0.41 | 0.41 | 0 |
| context | 0.27 | 0.31 | 25 | 0.41 | 0.41 | 0 |
| plan | 0.24 | 0.27 | 20 | 0.25 | 0.46 | 0 |
| raw | 0.23 | 0.25 | 21 | 0.32 | 0.52 | 0 |
| commands | 0.22 | 0.25 | 23 | 0.49 | 0.53 | 0 |
| no plan hours | 0.22 | 0.24 | 24 | 0.34 | 0.52 | 0 |

Difference on test channels:

| detector | minus raw | low | high |
|---|---|---|---|
| commands | -0.01 | -0.08 | 0.04 |
| context | 0.03 | -0.03 | 0.1 |
| context, shared | 0.05 | -0.02 | 0.12 |
| no plan hours | -0.02 | -0.1 | 0.06 |
| plan | 0 | -0.09 | 0.12 |

## All windows: 141, target 1/100d per channel

| detector | level: test | level: all | level: median day | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|
| plan | 0.3 | 0.32 | 22 | 0.09 | 0.24 | 0 |
| context, shared | 0.29 | 0.34 | 27 | 0.31 | 0.34 | 0 |
| raw | 0.29 | 0.31 | 24 | 0.12 | 0.28 | 0 |
| context | 0.28 | 0.33 | 27 | 0.31 | 0.34 | 0 |
| commands | 0.26 | 0.31 | 27 | 0.15 | 0.24 | 0 |
| no plan hours | 0.26 | 0.31 | 24 | 0.14 | 0.28 | 0 |

Difference on test channels:

| detector | minus raw | low | high |
|---|---|---|---|
| commands | -0.02 | -0.08 | 0.03 |
| context | -0.01 | -0.07 | 0.05 |
| context, shared | 0 | -0.06 | 0.05 |
| no plan hours | -0.03 | -0.08 | 0.02 |
| plan | 0.01 | -0.04 | 0.08 |

## Windows with history for last year: 109, target 1/30d per channel

| detector | level: test | level: all | level: median day | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|
| context, shared | 0.33 | 0.34 | 24 | 0.38 | 0.39 | 0 |
| context | 0.3 | 0.33 | 24 | 0.38 | 0.39 | 0 |
| plan | 0.28 | 0.29 | 19 | 0.25 | 0.45 | 0 |
| raw | 0.26 | 0.26 | 21 | 0.3 | 0.5 | 0 |
| no plan hours | 0.24 | 0.24 | 24 | 0.31 | 0.51 | 0 |
| commands | 0.23 | 0.25 | 21 | 0.44 | 0.52 | 0 |
| last year | 0.23 | 0.26 | 28.5 | 0.32 | 0.43 | 0 |

Difference on test channels:

| detector | minus raw | low | high |
|---|---|---|---|
| commands | -0.03 | -0.13 | 0.04 |
| context | 0.04 | -0.05 | 0.12 |
| context, shared | 0.06 | -0.03 | 0.15 |
| last year | -0.03 | -0.16 | 0.09 |
| no plan hours | -0.02 | -0.11 | 0.05 |
| plan | 0.02 | -0.09 | 0.16 |

## Windows with history for last year: 109, target 1/100d per channel

| detector | level: test | level: all | level: median day | FA/30d test | nominal windows with an alarm | muted |
|---|---|---|---|---|---|---|
| plan | 0.34 | 0.34 | 22 | 0.1 | 0.24 | 0 |
| raw | 0.32 | 0.32 | 24 | 0.11 | 0.27 | 0 |
| context, shared | 0.31 | 0.35 | 27 | 0.31 | 0.33 | 0 |
| commands | 0.31 | 0.34 | 27 | 0.13 | 0.26 | 0 |
| context | 0.3 | 0.34 | 26 | 0.31 | 0.33 | 0 |
| no plan hours | 0.29 | 0.31 | 22.5 | 0.2 | 0.36 | 0 |
| last year | 0.23 | 0.26 | 28.5 | 0.32 | 0.43 | 0 |

Difference on test channels:

| detector | minus raw | low | high |
|---|---|---|---|
| commands | -0.02 | -0.08 | 0.05 |
| context | -0.02 | -0.1 | 0.05 |
| context, shared | -0.01 | -0.09 | 0.06 |
| last year | -0.09 | -0.19 | -0 |
| no plan hours | -0.03 | -0.11 | 0.04 |
| plan | 0.02 | -0.06 | 0.1 |

## How much of the movement goes away without any drift (calibration and watched days)

| method | windows | share with a correction | 7-day changes explained (cross-validated, median) | movement left, median ratio to raw | windows that move less |
|---|---|---|---|---|---|
| commands | 141 | 0.8 | 0.11 | 1 | 0.48 |
| context | 141 | 0.86 | 0.27 | 1 | 0.38 |
| context, shared | 141 | 0 |  | 1 | 0.38 |
| last year | 109 | 0 |  | 1.43 | 0.12 |
| no plan hours | 141 | 0 |  | 1 | 0.38 |
| plan | 141 | 0.51 | 0 | 1 | 0.23 |
| raw | 141 | 0 |  | 1 | 0 |
