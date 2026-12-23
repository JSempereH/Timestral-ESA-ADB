# E4: DMD and PCA with the same score

E4 follow-up: why does the PCA beat DMD? The model or the way it is scored?

The PCA scores the whole 24-h window (T^2 + SPE); bench_change_dmd.py scores only the error of the newest value. Here both models get both scores, on the same
1-h series, 26 training days, calibration and paired rule (REPORT.md 7.10). Added after seeing the results of 7.10, so it explains them; it selects nothing.

    whole window            T^2 + SPE of the 24-h window on the subspace of the model (for DMD, the real span of its modes)
    last value              newest value minus its reconstruction (PCA) or its forecast made h hours before (DMD, OLS)
    forecast, whole window  DMD only: squared error of the 24 values of the window, forecast 24 h before
    OLS                     control of the implementation: best linear forecast from the same 24 lags

`base-pca-fixed26:1h` is the published PCA: the first check is that ours gives the same numbers.

| detector | large | shape | variance | mean (all) | mean (test hosts) | FA test |
|---|---|---|---|---|---|---|
| PCA rank 5, whole window | 0.741 | 0.37 | 0.379 | 0.329 | 0.37 | 0.043 |
| base-pca-fixed26:1h | 0.741 | 0.37 | 0.379 | 0.329 | 0.37 | 0.043 |
| DMD up to 20 modes, 24 h ahead, whole window | 0.759 | 0.352 | 0.345 | 0.318 | 0.385 | 0.093 |
| DMD up to 20 modes, whole window | 0.81 | 0.296 | 0.276 | 0.305 | 0.325 | 0.029 |
| DMD up to 5 modes, whole window | 0.81 | 0.278 | 0.276 | 0.301 | 0.328 | 0.036 |
| DMD up to 5 modes, 24 h ahead, whole window | 0.707 | 0.315 | 0.31 | 0.272 | 0.345 | 0.043 |
| DMD up to 5 modes, 24 h ahead, last value | 0.759 | 0.278 | 0.207 | 0.252 | 0.255 | 0.036 |
| DMD up to 20 modes, 24 h ahead, last value | 0.759 | 0.222 | 0.172 | 0.224 | 0.215 | 0.029 |
| OLS, 24 h ahead, last value | 0.724 | 0.167 | 0.172 | 0.222 | 0.235 | 0.036 |
| DMD up to 5 modes, 1 h ahead, last value | 0.724 | 0.148 | 0.241 | 0.202 | 0.19 | 0.036 |
| DMD up to 20 modes, 1 h ahead, last value | 0.776 | 0.111 | 0.207 | 0.195 | 0.232 | 0.043 |
| PCA rank 5, last value | 0.672 | 0.167 | 0.241 | 0.188 | 0.22 | 0.014 |
| OLS, 1 h ahead, last value | 0.655 | 0.056 | 0.069 | 0.125 | 0.13 | 0.029 |

## Paired differences

| detector | minus | difference (95 % CI, bootstrap over hosts) |
|---|---|---|
| DMD up to 5 modes, whole window | PCA rank 5, whole window | -0.009 [-0.039, +0.021] |
| DMD up to 20 modes, whole window | PCA rank 5, whole window | -0.008 [-0.040, +0.023] |
| DMD up to 5 modes, whole window | DMD up to 5 modes, 24 h ahead, last value | +0.064 [+0.020, +0.110] |
| DMD up to 20 modes, whole window | DMD up to 20 modes, 24 h ahead, last value | +0.086 [+0.035, +0.141] |
| DMD up to 20 modes, 24 h ahead, whole window | PCA rank 5, whole window | -0.003 [-0.054, +0.048] |
| PCA rank 5, last value | PCA rank 5, whole window | -0.113 [-0.175, -0.055] |
| DMD up to 20 modes, 24 h ahead, last value | OLS, 24 h ahead, last value | -0.006 [-0.042, +0.031] |

## Forecast error of DMD (up to 20 modes) on data without injected change

| quantile over hosts | modes | DMD / OLS error, 1 h | DMD / OLS error, 24 h |
|---|---|---|---|
| 0.25 | 2 | 1.03 | 1 |
| 0.5 | 4 | 1.23 | 1.07 |
| 0.75 | 7 | 2.02 | 1.28 |
