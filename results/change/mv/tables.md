# E4 multichannel PCA (47 target channels) vs one-channel detectors

40 synthetic hosts (20 calibration, 20 test), change injected in the host channel only; same calibration and paired attribution as the main E4. Comparison rows are the univariate detectors on the same hosts.

## Operating points

| detector | target | k | fa_calib | fa_test |
|---|---|---|---|---|
| 5M-5min:emb | 1/30d | 1 | 0.0286 | 0.0286 |
| 5M-5min:emb | 1/100d | 5 | 0 | 0 |
| base-pca-fixed26:1h | 1/30d | 3 | 0.0286 | 0.0429 |
| base-pca-fixed26:1h | 1/100d | 7 | 0.0071 | 0.0071 |
| base-pca-fixed60:1h | 1/30d | 5 | 0.0286 | 0.0214 |
| base-pca-fixed60:1h | 1/100d | 7 | 0.0071 | 0.0143 |
| base-pca-fixed7:1h | 1/30d | 2 | 0.0143 | 0.0786 |
| base-pca-fixed7:1h | 1/100d | 5 | 0 | 0.0214 |
| clim-1h:res | 1/30d | 5 | 0.0286 | 0.0071 |
| clim-1h:res | 1/100d | 8 | 0.0071 | 0 |
| mvpca-fixed26:1h | 1/30d | 7 | 0 | 0 |
| mvpca-fixed26:1h | 1/100d | 7 | 0 | 0 |
| mvpca-fixed60:1h | 1/30d | 8 | 0 | 0 |
| mvpca-fixed60:1h | 1/100d | 8 | 0 | 0 |
| mvpca-lag-fixed26:1h | 1/30d | 10 | 0.0286 | 0 |
| mvpca-lag-fixed26:1h | 1/100d | 14 | 0.0071 | 0 |
| mvpca-lag-fixed7:1h | 1/30d | 0 | 0 | 0 |
| mvpca-lag-fixed7:1h | 1/100d | 0 | 0 | 0 |
| ref-1h | 1/30d | 3 | 0.0286 | 0.2714 |
| ref-1h | 1/100d | 5 | 0.0071 | 0.2071 |

## Detection within 7 days at FA 1/30d (by change type)

| detector | amplitude | level | period | phase | ramp | variance | mean |
|---|---|---|---|---|---|---|---|
| 5M-5min:emb | 0.07 | 0.24 | 0.15 | 0.08 | 0.39 | 0.09 | 0.19 |
| base-pca-fixed26:1h | 0.08 | 0.34 | 0.42 | 0.32 | 0.52 | 0.22 | 0.33 |
| base-pca-fixed60:1h | 0.1 | 0.28 | 0.35 | 0.23 | 0.48 | 0.18 | 0.28 |
| base-pca-fixed7:1h | 0.17 | 0.42 | 0.47 | 0.35 | 0.53 | 0.29 | 0.38 |
| clim-1h:res | 0.03 | 0.22 | 0.05 | 0.02 | 0.48 | 0 | 0.16 |
| mvpca-fixed26:1h | 0 | 0 | 0 | 0 | 0.01 | 0 | 0 |
| mvpca-fixed60:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mvpca-lag-fixed26:1h | 0 | 0.01 | 0 | 0 | 0.01 | 0 | 0 |
| mvpca-lag-fixed7:1h | 0 | 0 | 0 | 0 | 0.02 | 0 | 0 |
| ref-1h | 0.08 | 0.26 | 0.12 | 0.08 | 0.51 | 0.18 | 0.22 |

## Detection within 7 days at FA 1/100d (by change type)

| detector | amplitude | level | period | phase | ramp | variance | mean |
|---|---|---|---|---|---|---|---|
| 5M-5min:emb | 0.02 | 0.16 | 0.05 | 0.07 | 0.3 | 0.05 | 0.12 |
| base-pca-fixed26:1h | 0.03 | 0.26 | 0.18 | 0.18 | 0.46 | 0.12 | 0.22 |
| base-pca-fixed60:1h | 0.07 | 0.26 | 0.22 | 0.15 | 0.46 | 0.13 | 0.23 |
| base-pca-fixed7:1h | 0 | 0.34 | 0.23 | 0.15 | 0.49 | 0.17 | 0.25 |
| clim-1h:res | 0 | 0.17 | 0 | 0 | 0.46 | 0.01 | 0.13 |
| mvpca-fixed26:1h | 0 | 0 | 0 | 0 | 0.01 | 0 | 0 |
| mvpca-fixed60:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mvpca-lag-fixed26:1h | 0 | 0.01 | 0 | 0 | 0.01 | 0 | 0 |
| mvpca-lag-fixed7:1h | 0 | 0 | 0 | 0 | 0.02 | 0 | 0 |
| ref-1h | 0.05 | 0.24 | 0.07 | 0.07 | 0.48 | 0.08 | 0.18 |

## Attribution (raw): rank of the injected channel among 47, after the change

chance: top-1 = 0.021, top-3 = 0.064. Null twins (no change) give the empirical baseline. Mean contribution over the whole window, whether or not an alarm fired.

| group | window | n | top1 | top3 | median_rank |
|---|---|---|---|---|---|
| injected | 24h | 620 | 0.037 | 0.084 | 19 |
| injected | 7d | 620 | 0.113 | 0.203 | 16 |
| null twin | 24h | 40 | 0.025 | 0.05 | 25 |
| null twin | 7d | 40 | 0.025 | 0.075 | 24.5 |

### raw: by change type and magnitude (7-day window)

| kind | mag | n | top1 | top3 | median_rank |
|---|---|---|---|---|---|
| amplitude | 0.1 | 20 | 0.05 | 0.05 | 25 |
| amplitude | 0.25 | 20 | 0.05 | 0.05 | 24.5 |
| amplitude | 0.5 | 20 | 0.05 | 0.05 | 24 |
| level | 0.25 | 40 | 0.025 | 0.075 | 19.5 |
| level | 0.5 | 40 | 0.025 | 0.125 | 14 |
| level | 1 | 40 | 0.075 | 0.15 | 9.5 |
| level | 2 | 40 | 0.175 | 0.475 | 4 |
| period | 0.01 | 20 | 0.05 | 0.05 | 16.5 |
| period | 0.03 | 20 | 0.05 | 0.05 | 17.5 |
| period | 0.1 | 20 | 0.05 | 0.05 | 16.5 |
| phase | 0.05 | 20 | 0.05 | 0.05 | 22.5 |
| phase | 0.15 | 20 | 0.05 | 0.05 | 18 |
| phase | 0.45 | 20 | 0.05 | 0.05 | 17 |
| ramp | 0.25 | 40 | 0.075 | 0.15 | 9 |
| ramp | 0.5 | 40 | 0.15 | 0.45 | 4 |
| ramp | 1 | 40 | 0.375 | 0.6 | 2.5 |
| ramp | 2 | 40 | 0.55 | 0.675 | 1 |
| variance | 1.25 | 40 | 0.025 | 0.075 | 24 |
| variance | 1.5 | 40 | 0.025 | 0.075 | 23 |
| variance | 2 | 40 | 0.025 | 0.075 | 19 |

## Attribution (lag): rank of the injected channel among 47, after the change

chance: top-1 = 0.021, top-3 = 0.064. Null twins (no change) give the empirical baseline. Mean contribution over the whole window, whether or not an alarm fired.

| group | window | n | top1 | top3 | median_rank |
|---|---|---|---|---|---|
| injected | 24h | 620 | 0.224 | 0.331 | 7 |
| injected | 7d | 620 | 0.25 | 0.384 | 8 |
| null twin | 24h | 40 | 0 | 0 | 23.5 |
| null twin | 7d | 40 | 0 | 0.075 | 25 |

### lag: by change type and magnitude (7-day window)

| kind | mag | n | top1 | top3 | median_rank |
|---|---|---|---|---|---|
| amplitude | 0.1 | 20 | 0 | 0.05 | 23 |
| amplitude | 0.25 | 20 | 0 | 0.05 | 15.5 |
| amplitude | 0.5 | 20 | 0.05 | 0.1 | 13 |
| level | 0.25 | 40 | 0.075 | 0.2 | 10.5 |
| level | 0.5 | 40 | 0.25 | 0.4 | 5.5 |
| level | 1 | 40 | 0.325 | 0.5 | 3.5 |
| level | 2 | 40 | 0.425 | 0.6 | 2 |
| period | 0.01 | 20 | 0.35 | 0.55 | 3 |
| period | 0.03 | 20 | 0.3 | 0.5 | 3.5 |
| period | 0.1 | 20 | 0.35 | 0.55 | 3 |
| phase | 0.05 | 20 | 0 | 0.1 | 12.5 |
| phase | 0.15 | 20 | 0.35 | 0.5 | 3.5 |
| phase | 0.45 | 20 | 0.35 | 0.55 | 3 |
| ramp | 0.25 | 40 | 0.375 | 0.5 | 3.5 |
| ramp | 0.5 | 40 | 0.4 | 0.575 | 2 |
| ramp | 1 | 40 | 0.55 | 0.65 | 1 |
| ramp | 2 | 40 | 0.575 | 0.675 | 1 |
| variance | 1.25 | 40 | 0 | 0.075 | 21.5 |
| variance | 1.5 | 40 | 0 | 0.075 | 17.5 |
| variance | 2 | 40 | 0.025 | 0.225 | 12 |

## Attribution at detection time (FA 1/30d, mean contribution over the 6 h before the first alarm)

| detector | kind | n | top1 | top3 | median_rank |
|---|---|---|---|---|---|
| mvpca-fixed26:1h | ramp | 2 | 1 | 1 | 1 |
| mvpca-lag-fixed26:1h | level | 1 | 0 | 0 | 5 |
| mvpca-lag-fixed26:1h | ramp | 2 | 0 | 1 | 2.5 |
