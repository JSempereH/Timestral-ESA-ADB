# Unattended monitor on the whole of Mission 2

## Systems (changes: test channels, strict rule, 60 days)

|  | trends only | trends + fixed reference | trends + refitted reference | all (proposed) |
|---|---|---|---|---|
| alarms / 30 d per channel, test | 0.50 | 1.34 | 1.99 | 2.82 |
| incidents / 30 d | 5.27 | 5.98 | 5.85 | 6.06 |
| share of time with an open incident | 0.87 | 0.98 | 0.98 | 0.98 |
| incidents near a labelled event | 0.49 | 0.52 | 0.49 | 0.52 |
| anomalies found | 0.24 of 29 | 0.38 of 29 | 0.31 of 29 | 0.38 of 29 |
| same, at random dates | 0.22 | 0.24 | 0.25 | 0.25 |
| drift: alarm | 0.23 | 0.19 | 0.15 | 0.14 |
| drift: incident | 0.22 | 0.24 | 0.23 | 0.21 |
| drift: median day of the incident | 20.50 | 19.00 | 22.50 | 23.00 |
| growing noise: alarm | 0.41 | 0.33 | 0.28 | 0.26 |
| growing noise: incident | 0.41 | 0.38 | 0.37 | 0.34 |
| growing noise: median day of the incident | 24.00 | 24.00 | 24.00 | 23.00 |

## Difference with the trends alone, test channels, 95 % interval

| system | drift, incident | growing noise, incident |
|---|---|---|
| trends + fixed reference | +0.02 [-0.04, +0.07] | -0.03 [-0.10, +0.03] |
| trends + refitted reference | +0.01 [-0.08, +0.09] | -0.04 [-0.12, +0.04] |
| all (proposed) | -0.01 [-0.10, +0.07] | -0.07 [-0.14, +0.01] |

## Proposed system by size of the change

| kind | mag | hit | incident |
|---|---|---|---|
| growth | 0.01 | 0.26 | 0.32 |
| growth | 0.02 | 0.26 | 0.36 |
| growth | 0.04 | 0.26 | 0.35 |
| ramp | 0.02 | 0.12 | 0.18 |
| ramp | 0.05 | 0.16 | 0.22 |
| ramp | 0.1 | 0.16 | 0.23 |

## Alarms by detector

| detector | alarms / 30 d per channel |
|---|---|
| fixed | 0.77 |
| level | 0.29 |
| noise | 0.24 |
| refit | 1.31 |

## Incidents by year, proposed system

| year | incidents |
|---|---|
| 2000 | 57 |
| 2001 | 66 |
| 2002 | 81 |
| 2003 | 36 |

## Channels

| PCA | profile instead | no fast detector | level trend muted | noise trend muted | level threshold out of reach of any drift in 60 days |
|---|---|---|---|---|---|
| 15 | 15 | 17 | 0 | 0 | 14 |

## Self-check

| monthly self-check | share |
|---|---|
| blind | 0.67 |
| sees it | 0.24 |
| already drifting | 0.09 |
