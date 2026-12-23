# Pattern memory on Mission 2

## Does it recognise the event? (labelled limits, queries of 2002-2003)

| method | chosen on 2000-2001 | top-1 | per class | top-1, 2000-2001 | top-3 | seen/new AUROC | claims | correct claims | first-time events | wrongly recognised |
|---|---|---|---|---|---|---|---|---|---|---|
| most common class so far |  | 0.666 | 0.053 | 0.481 |  |  |  |  |  |  |
| class of the previous event |  | 0.456 | 0.077 | 0.44 |  |  |  |  |  |  |
| labelled channel set (oracle) |  | 0.622 | 0.439 | 0.62 | 0.689 | 0.868 | 0.243 | 0.5 | 8 | 1 |
| duration only (control) |  | 0.459 | 0.226 | 0.348 | 0.736 | 0.769 | 0 |  | 8 | 0 |
| time of day only (control) |  | 0.514 | 0.143 | 0.345 | 0.73 | 0.596 | 0 |  | 8 | 0 |
| which channels move | pad 0.5 | 0.767 | 0.322 | 0.658 | 0.878 | 0.687 | 0 |  | 8 | 0 |
| window statistics | pad 0.0 | 0.713 | 0.242 | 0.592 | 0.818 | 0.602 | 0 |  | 8 | 0 |
| Timestral-5M embedding |  | 0.78 | 0.42 | 0.658 | 0.892 | 0.645 | 0 |  | 8 | 0 |
| euclid | raw, pad 0, energy | 0.733 | 0.394 | 0.617 | 0.865 | 0.682 | 0 |  | 8 | 0 |
| haar | raw, pad 0, equal | 0.635 | 0.22 | 0.576 | 0.831 | 0.738 | 0 |  | 8 | 0 |
| dtw | raw, pad 0, energy | 0.801 | 0.351 | 0.68 | 0.889 | 0.792 | 0 |  | 8 | 0 |
| apca | raw, pad 0, energy | 0.706 | 0.272 | 0.633 | 0.858 | 0.698 | 0 |  | 8 | 0 |
| gmm | residual, pad 0, equal | 0.358 | 0.066 | 0.282 | 0.635 | 0.478 | 0 |  | 8 | 0 |
| hmm | raw, pad 0.5, energy | 0.203 | 0.14 | 0.146 | 0.48 | 0.693 | 0 |  | 8 | 0 |
| ensemble (DTW, APCA, GMM) | raw, pad 0, energy | 0.764 | 0.302 | 0.668 | 0.872 | 0.779 | 0.069 | 0.857 | 8 | 0 |
| ensemble (DTW, APCA) | raw, pad 0, energy | 0.777 | 0.349 | 0.671 | 0.885 | 0.728 | 0 |  | 8 | 0 |
| unusual telecommands | 15 min | 0.159 | 0.126 | 0.215 | 0.304 | 0.584 | 0 |  | 8 | 0 |
| which channels move + telecommands | pad 0.0, 5 min | 0.801 | 0.34 | 0.709 | 0.899 | 0.681 | 0 |  | 8 | 0 |
| dtw + telecommands | raw, pad 0, equal, 15 min | 0.696 | 0.291 | 0.633 | 0.889 | 0.699 | 0.105 | 0.938 | 8 | 0 |

## Difference with simple comparisons, calendar-month bootstrap

| a | b | top-1 diff | 95 % CI | per-class diff | 95 % CI  |
|---|---|---|---|---|---|
| Timestral-5M embedding | labelled channel set (oracle) | 0.159 | [+0.10, +0.23] | -0.019 | [-0.16, +0.27] |
| Timestral-5M embedding | which channels move | 0.014 | [-0.03, +0.06] | 0.098 | [-0.02, +0.24] |
| Timestral-5M embedding | window statistics | 0.068 | [+0.02, +0.12] | 0.178 | [+0.07, +0.30] |
| euclid | labelled channel set (oracle) | 0.111 | [+0.06, +0.17] | -0.045 | [-0.14, +0.22] |
| euclid | which channels move | -0.034 | [-0.08, +0.01] | 0.072 | [-0.01, +0.23] |
| euclid | window statistics | 0.02 | [-0.04, +0.09] | 0.152 | [+0.09, +0.27] |
| haar | labelled channel set (oracle) | 0.014 | [-0.05, +0.07] | -0.219 | [-0.28, -0.01] |
| haar | which channels move | -0.132 | [-0.19, -0.08] | -0.102 | [-0.20, +0.04] |
| haar | window statistics | -0.078 | [-0.15, +0.01] | -0.021 | [-0.14, +0.13] |
| dtw | labelled channel set (oracle) | 0.179 | [+0.11, +0.24] | -0.088 | [-0.16, +0.18] |
| dtw | which channels move | 0.034 | [-0.03, +0.09] | 0.03 | [-0.08, +0.25] |
| dtw | window statistics | 0.088 | [+0.02, +0.16] | 0.11 | [+0.05, +0.27] |
| apca | labelled channel set (oracle) | 0.084 | [+0.03, +0.14] | -0.168 | [-0.23, +0.10] |
| apca | which channels move | -0.061 | [-0.11, -0.01] | -0.05 | [-0.15, +0.18] |
| apca | window statistics | -0.007 | [-0.07, +0.06] | 0.03 | [-0.05, +0.21] |
| gmm | labelled channel set (oracle) | -0.264 | [-0.32, -0.20] | -0.373 | [-0.45, -0.21] |
| gmm | which channels move | -0.409 | [-0.48, -0.34] | -0.256 | [-0.41, -0.13] |
| gmm | window statistics | -0.355 | [-0.43, -0.29] | -0.175 | [-0.29, -0.09] |
| hmm | labelled channel set (oracle) | -0.419 | [-0.50, -0.34] | -0.3 | [-0.41, -0.14] |
| hmm | which channels move | -0.564 | [-0.65, -0.48] | -0.182 | [-0.35, -0.04] |
| hmm | window statistics | -0.51 | [-0.61, -0.41] | -0.102 | [-0.24, -0.03] |
| ensemble (DTW, APCA, GMM) | labelled channel set (oracle) | 0.142 | [+0.07, +0.20] | -0.137 | [-0.21, +0.11] |
| ensemble (DTW, APCA, GMM) | which channels move | -0.003 | [-0.07, +0.07] | -0.02 | [-0.13, +0.19] |
| ensemble (DTW, APCA, GMM) | window statistics | 0.051 | [-0.03, +0.13] | 0.06 | [-0.01, +0.20] |
| ensemble (DTW, APCA) | labelled channel set (oracle) | 0.155 | [+0.09, +0.22] | -0.09 | [-0.15, +0.17] |
| ensemble (DTW, APCA) | which channels move | 0.01 | [-0.06, +0.07] | 0.027 | [-0.07, +0.24] |
| ensemble (DTW, APCA) | window statistics | 0.064 | [-0.02, +0.14] | 0.107 | [+0.03, +0.28] |
| unusual telecommands | labelled channel set (oracle) | -0.463 | [-0.53, -0.40] | -0.314 | [-0.39, -0.09] |
| unusual telecommands | which channels move | -0.608 | [-0.68, -0.54] | -0.196 | [-0.31, -0.05] |
| unusual telecommands | window statistics | -0.554 | [-0.62, -0.48] | -0.116 | [-0.24, +0.02] |
| which channels move + telecommands | labelled channel set (oracle) | 0.179 | [+0.11, +0.25] | -0.099 | [-0.22, +0.24] |
| which channels move + telecommands | which channels move | 0.034 | [+0.00, +0.07] | 0.018 | [-0.01, +0.14] |
| which channels move + telecommands | window statistics | 0.088 | [+0.03, +0.15] | 0.098 | [-0.00, +0.27] |
| dtw + telecommands | labelled channel set (oracle) | 0.074 | [-0.01, +0.16] | -0.149 | [-0.21, +0.10] |
| dtw + telecommands | which channels move | -0.071 | [-0.11, -0.03] | -0.031 | [-0.11, +0.14] |
| dtw + telecommands | window statistics | -0.017 | [-0.09, +0.06] | 0.049 | [-0.02, +0.20] |

## Negative control

| method | top-1 with shuffled classes |
|---|---|
| Timestral-5M embedding | 0.364 |
| euclid | 0.383 |
| haar | 0.384 |
| dtw | 0.387 |
| apca | 0.381 |
| gmm | 0.387 |
| hmm | 0.371 |
| ensemble (DTW, APCA, GMM) | 0.38 |
| ensemble (DTW, APCA) | 0.391 |
| unusual telecommands | 0.405 |
| which channels move + telecommands | 0.392 |
| dtw + telecommands | 0.388 |

## By class, which channels move + telecommands

| Class | Category | size | mean |
|---|---|---|---|
| class_10 | rare event | 1 | 0 |
| class_11 | rare event | 4 | 0.75 |
| class_13 | anomaly | 1 | 0 |
| class_14 | rare event | 7 | 0.571 |
| class_19 | rare event | 197 | 0.893 |
| class_20 | rare event | 11 | 0.545 |
| class_21 | rare event | 4 | 0.25 |
| class_22 | rare event | 7 | 0.714 |
| class_23 | rare event | 1 | 0 |
| class_24 | anomaly | 2 | 0 |
| class_25 | anomaly | 1 | 0 |
| class_26 | rare event | 8 | 0.375 |
| class_28 | rare event | 1 | 0 |
| class_29 | rare event | 1 | 0 |
| class_3 | rare event | 2 | 0 |
| class_30 | rare event | 43 | 0.86 |
| class_4 | rare event | 2 | 0 |
| class_8 | rare event | 1 | 1 |
| class_9 | rare event | 2 | 0.5 |

## Scan of the whole past of one channel (61 queries, mean over classes)

| view | method | AUROC | chance | P@1 | any event@1 | P@3 | any event@3 | P@10 | any event@10 |
|---|---|---|---|---|---|---|---|---|---|
| raw | apca | 0.435 | 0.003 | 0.243 | 0.902 | 0.25 | 0.856 | 0.229 | 0.815 |
| raw | dtw | 0.4 | 0.003 | 0.333 | 0.824 | 0.29 | 0.866 | 0.359 | 0.837 |
| raw | ensemble | 0.374 | 0.003 | 0.294 | 0.895 | 0.268 | 0.858 | 0.328 | 0.82 |
| raw | euclid | 0.416 | 0.003 | 0.301 | 0.885 | 0.284 | 0.849 | 0.362 | 0.801 |
| raw | gmm | 0.248 | 0.003 | 0.007 | 0.532 | 0.023 | 0.466 | 0.025 | 0.436 |
| raw | haar | 0.417 | 0.003 | 0.184 | 0.833 | 0.164 | 0.836 | 0.239 | 0.8 |
| residual | apca | 0.438 | 0.003 | 0.243 | 0.914 | 0.23 | 0.842 | 0.231 | 0.825 |
| residual | dtw | 0.405 | 0.003 | 0.326 | 0.833 | 0.268 | 0.85 | 0.358 | 0.837 |
| residual | ensemble | 0.378 | 0.003 | 0.294 | 0.892 | 0.262 | 0.859 | 0.33 | 0.833 |
| residual | euclid | 0.415 | 0.003 | 0.301 | 0.885 | 0.284 | 0.849 | 0.354 | 0.806 |
| residual | gmm | 0.26 | 0.003 | 0.007 | 0.404 | 0.011 | 0.359 | 0.01 | 0.335 |
| residual | haar | 0.421 | 0.003 | 0.176 | 0.863 | 0.162 | 0.834 | 0.233 | 0.797 |

## Slow drift repeated in the same channel

| method | slope | hit@1 | hit@3 | chance | planted/not AUROC |
|---|---|---|---|---|---|
| apca | 0.05 | 0.273 | 0.429 | 0.071 | 0.571 |
| apca | 0.1 | 0.393 | 0.506 | 0.071 | 0.615 |
| apca | 0.2 | 0.472 | 0.559 | 0.071 | 0.678 |
| apca (shape only) | 0.05 | 0.252 | 0.422 | 0.071 | 0.574 |
| apca (shape only) | 0.1 | 0.336 | 0.52 | 0.071 | 0.604 |
| apca (shape only) | 0.2 | 0.446 | 0.578 | 0.071 | 0.644 |
| dtw | 0.05 | 0.269 | 0.41 | 0.071 | 0.571 |
| dtw | 0.1 | 0.403 | 0.516 | 0.071 | 0.618 |
| dtw | 0.2 | 0.48 | 0.556 | 0.071 | 0.678 |
| dtw (shape only) | 0.05 | 0.307 | 0.444 | 0.071 | 0.583 |
| dtw (shape only) | 0.1 | 0.41 | 0.535 | 0.071 | 0.641 |
| dtw (shape only) | 0.2 | 0.477 | 0.564 | 0.071 | 0.691 |
| euclid | 0.05 | 0.273 | 0.398 | 0.071 | 0.564 |
| euclid | 0.1 | 0.405 | 0.501 | 0.071 | 0.607 |
| euclid | 0.2 | 0.472 | 0.554 | 0.071 | 0.66 |
| euclid (shape only) | 0.05 | 0.309 | 0.446 | 0.071 | 0.577 |
| euclid (shape only) | 0.1 | 0.427 | 0.535 | 0.071 | 0.627 |
| euclid (shape only) | 0.2 | 0.487 | 0.576 | 0.071 | 0.672 |
| gmm | 0.05 | 0.043 | 0.151 | 0.071 | 0.505 |
| gmm | 0.1 | 0.06 | 0.163 | 0.071 | 0.506 |
| gmm | 0.2 | 0.072 | 0.177 | 0.071 | 0.508 |
| gmm (shape only) | 0.05 | 0.199 | 0.367 | 0.071 | 0.541 |
| gmm (shape only) | 0.1 | 0.218 | 0.422 | 0.071 | 0.548 |
| gmm (shape only) | 0.2 | 0.235 | 0.422 | 0.071 | 0.541 |
| haar | 0.05 | 0.276 | 0.42 | 0.071 | 0.57 |
| haar | 0.1 | 0.41 | 0.511 | 0.071 | 0.615 |
| haar | 0.2 | 0.472 | 0.561 | 0.071 | 0.673 |
| haar (shape only) | 0.05 | 0.245 | 0.422 | 0.071 | 0.573 |
| haar (shape only) | 0.1 | 0.324 | 0.506 | 0.071 | 0.604 |
| haar (shape only) | 0.2 | 0.434 | 0.573 | 0.071 | 0.638 |
| slope | 0.05 | 0.182 | 0.451 | 0.071 | 0.534 |
| slope | 0.1 | 0.35 | 0.544 | 0.071 | 0.593 |
| slope | 0.2 | 0.441 | 0.585 | 0.071 | 0.647 |

## Unusual telecommands just before

| episodes | n | minutes before | with an unusual command | quiet moments |
|---|---|---|---|---|
| labelled, anomaly | 31 | 5 | 0.161 | 0.161 |
| labelled, anomaly | 31 | 15 | 0.258 | 0.355 |
| labelled, anomaly | 31 | 60 | 0.323 | 0.161 |
| labelled, rare event | 613 | 5 | 0.483 | 0.103 |
| labelled, rare event | 613 | 15 | 0.597 | 0.32 |
| labelled, rare event | 613 | 60 | 0.45 | 0.109 |
| alarm, anomaly | 15 | 5 | 0.067 | 0.067 |
| alarm, anomaly | 15 | 15 | 0.133 | 0.333 |
| alarm, anomaly | 15 | 60 | 0.067 | 0.067 |
| alarm, rare event | 578 | 5 | 0.355 | 0.083 |
| alarm, rare event | 578 | 15 | 0.514 | 0.304 |
| alarm, rare event | 578 | 60 | 0.365 | 0.13 |
| alarm, unlabelled | 1322 | 5 | 0.126 | 0.11 |
| alarm, unlabelled | 1322 | 15 | 0.339 | 0.307 |
| alarm, unlabelled | 1322 | 60 | 0.112 | 0.102 |

## Which channel to look at first (alarms)

| ranking | events | first channel right | right among the first 3 | average precision | per class |
|---|---|---|---|---|---|
| size of the departure from the daily profile | 288 | 0.986 | 0.984 | 0.759 | 0.712 |
| largest jump from the last 6 h (as BARO) | 288 | 0.976 | 0.985 | 0.954 | 0.864 |
| channels most often labelled in 2000-2001 | 288 | 0.962 | 0.955 | 0.95 | 0.774 |
| chance | 288 | 0.323 | 0.347 | 0.405 | 0.493 |

## Operator's case: queries are alarms (2002-2003)

| method | top-1 | per class | top-3 | top-3 per class | chosen on 2000-2001 | any claim correct | claims, seen events | claims, unlabelled | claims, first-time events | correct claims | n claims |
|---|---|---|---|---|---|---|---|---|---|---|---|
| most common class so far | 0.685 | 0.067 | 0.864 | 0.2 |  |  |  |  |  |  |  |
| which channels move | 0.778 | 0.468 | 0.878 | 0.704 | pad 0.0 | 0.746 | 0 | 0 | 0 of 9 |  | 0 |
| window statistics | 0.649 | 0.363 | 0.749 | 0.422 | pad 0.0 | 0.718 | 0 | 0 | 0 of 9 |  | 0 |
| euclid | 0.749 | 0.421 | 0.842 | 0.551 | raw, pad 0, moving | 0.766 | 0 | 0 | 0 of 9 |  | 0 |
| dtw | 0.785 | 0.512 | 0.892 | 0.606 | raw, pad 0, energy | 0.678 | 0 | 0 | 0 of 9 |  | 0 |
| apca | 0.756 | 0.41 | 0.853 | 0.494 | raw, pad 0, moving | 0.748 | 0 | 0 | 0 of 9 |  | 0 |
| ensemble (DTW, APCA) | 0.814 | 0.52 | 0.892 | 0.583 | raw, pad 0, energy | 0.682 | 0 | 0 | 0 of 9 |  | 0 |
| unusual telecommands | 0.082 | 0.135 | 0.247 | 0.233 | 15 min | 0.168 | 0 | 0 | 0 of 9 |  | 0 |
| which channels move + telecommands | 0.749 | 0.524 | 0.875 | 0.752 | pad 0.0, 5 min | 0.746 | 0 | 0 | 0 of 9 |  | 0 |
| dtw + telecommands | 0.753 | 0.494 | 0.864 | 0.62 | raw, pad 0, energy, 5 min | 0.665 | 0 | 0 | 0 of 9 |  | 0 |

## Difference with simple comparisons, alarms

| a | b | top-1 diff | 95 % CI | per-class diff | 95 % CI  |
|---|---|---|---|---|---|
| euclid | which channels move | -0.029 | [-0.07, +0.02] | -0.047 | [-0.24, +0.11] |
| euclid | window statistics | 0.1 | [+0.03, +0.17] | 0.058 | [-0.04, +0.21] |
| dtw | which channels move | 0.007 | [-0.05, +0.07] | 0.045 | [-0.20, +0.23] |
| dtw | window statistics | 0.136 | [+0.07, +0.21] | 0.149 | [-0.01, +0.31] |
| apca | which channels move | -0.022 | [-0.07, +0.03] | -0.057 | [-0.29, +0.11] |
| apca | window statistics | 0.108 | [+0.03, +0.18] | 0.047 | [-0.08, +0.19] |
| ensemble (DTW, APCA) | which channels move | 0.036 | [-0.01, +0.09] | 0.052 | [-0.14, +0.24] |
| ensemble (DTW, APCA) | window statistics | 0.165 | [+0.10, +0.24] | 0.156 | [+0.04, +0.33] |
| dtw + telecommands | which channels move | -0.025 | [-0.07, +0.02] | 0.026 | [-0.17, +0.17] |
| dtw + telecommands | window statistics | 0.104 | [+0.04, +0.17] | 0.13 | [+0.01, +0.28] |
| which channels move + telecommands | which channels move | -0.029 | [-0.06, +0.00] | 0.056 | [-0.00, +0.15] |
| which channels move + telecommands | window statistics | 0.1 | [+0.03, +0.17] | 0.16 | [+0.07, +0.34] |

## What silencing repeated alarms would do (measured, not applied)

| method | silenced when | alarms silenced, test | nominal repeats silenced | unlabelled silenced | first-time nominal silenced | anomaly alarms silenced, 2000-2003 | anomalies fully silenced |
|---|---|---|---|---|---|---|---|
| which channels move | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| which channels move | best match is nominal, any similarity | 0.346 | 0.951 | 0.014 | 15 of 18 | 15 of 53 | 6 of 15 |
| window statistics | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| window statistics | best match is nominal, any similarity | 0.305 | 0.848 | 0.006 | 14 of 18 | 5 of 53 | 2 of 15 |
| euclid | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| euclid | best match is nominal, any similarity | 0.332 | 0.921 | 0.006 | 16 of 18 | 26 of 53 | 6 of 15 |
| dtw | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| dtw | best match is nominal, any similarity | 0.35 | 0.939 | 0.026 | 15 of 18 | 18 of 53 | 9 of 15 |
| apca | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| apca | best match is nominal, any similarity | 0.338 | 0.933 | 0.008 | 17 of 18 | 26 of 53 | 6 of 15 |
| ensemble (DTW, APCA) | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| ensemble (DTW, APCA) | best match is nominal, any similarity | 0.362 | 0.939 | 0.045 | 16 of 18 | 21 of 53 | 9 of 15 |
| unusual telecommands | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| unusual telecommands | best match is nominal, any similarity | 0.161 | 0.313 | 0.07 | 10 of 18 | 6 of 53 | 0 of 15 |
| which channels move + telecommands | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| which channels move + telecommands | best match is nominal, any similarity | 0.335 | 0.912 | 0.019 | 14 of 18 | 15 of 53 | 6 of 15 |
| dtw + telecommands | claims a known nominal class | 0 | 0 | 0 | 0 of 18 | 0 of 53 | 0 of 15 |
| dtw + telecommands | best match is nominal, any similarity | 0.344 | 0.906 | 0.035 | 15 of 18 | 18 of 53 | 8 of 15 |
