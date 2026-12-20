# E4: PCA with shape features, GLR/BOCPD, CNN and fusion

Detection within 7 days (paired with the null twin). `level_ramp` = level and ramp of magnitude 2; `shape` = amplitude, period and phase at the largest magnitude; `variance` = largest magnitude; `_steady` = 29 steady hosts, `_wander` = 11 wandering hosts; `mean_all` = every injected scenario. FA = alarms per channel-day in the null test week (calib/test hosts). GLR and BOCPD use a 24-h refractory period instead of the CUSUM restart.

## Target 1/30d

| detector | level_ramp_steady | shape_steady | variance_steady | level_ramp_wander | mean_all | fa_calib | fa_test |
|---|---|---|---|---|---|---|---|
| 5M-5min:emb | 0.672 | 0.167 | 0.241 | 0 | 0.211 | 0.029 | 0.029 |
| base-ar-short-fixed26:1h | 0.638 | 0.056 | 0.069 | 0 | 0.184 | 0.029 | 0.014 |
| base-ar5-day-fixed26:5min | 0.707 | 0.13 | 0.517 | 0.091 | 0.273 | 0.021 | 0.686 |
| base-ar5-short-fixed26:5min | 0.31 | 0.037 | 0.31 | 0 | 0.1 | 0.029 | 0.029 |
| base-bocpd-ar:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base-bocpd-pcaf:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base-cnn:5min | 0.621 | 0.148 | 0.621 | 0.227 | 0.256 | 0.029 | 0.036 |
| base-glr-ar:1h | 0.655 | 0 | 0 | 0 | 0.177 | 0.029 | 0.021 |
| base-glr-pcaf:1h | 0.569 | 0.167 | 0.138 | 0 | 0.211 | 0.029 | 0 |
| base-pca-fixed26:1h | 0.741 | 0.37 | 0.379 | 0.045 | 0.345 | 0.029 | 0.043 |
| base-pca-fixed7:1h | 0.793 | 0.407 | 0.448 | 0.091 | 0.397 | 0.014 | 0.079 |
| base-pca5-fixed26:5min | 0.707 | 0.352 | 0.586 | 0 | 0.345 | 0.029 | 0.05 |
| base-pca5-fixed7:5min | 0.707 | 0.333 | 0.552 | 0 | 0.331 | 0.021 | 0.014 |
| base-pcaf-fixed26:1h | 0.707 | 0.278 | 0.276 | 0.136 | 0.285 | 0.029 | 0.014 |
| base-pcaf-fixed60:1h | 0.707 | 0.296 | 0.276 | 0.045 | 0.265 | 0.021 | 0.014 |
| base-pcaf-fixed7:1h | 0.776 | 0.296 | 0.31 | 0.136 | 0.348 | 0.029 | 0.071 |
| clim-1h:res | 0.707 | 0.056 | 0 | 0 | 0.19 | 0.029 | 0.007 |
| ref-1h | 0.741 | 0.093 | 0.448 | 0.045 | 0.26 | 0.029 | 0.271 |
| ref-5min | 0.69 | 0.667 | 0.172 | 0.091 | 0.437 | 0.029 | 0.229 |

## Target 1/100d

| detector | level_ramp_steady | shape_steady | variance_steady | level_ramp_wander | mean_all | fa_calib | fa_test |
|---|---|---|---|---|---|---|---|
| 5M-5min:emb | 0.5 | 0.074 | 0.103 | 0 | 0.142 | 0 | 0 |
| base-ar-short-fixed26:1h | 0.621 | 0 | 0 | 0 | 0.14 | 0.007 | 0.014 |
| base-ar5-day-fixed26:5min | 0.672 | 0.111 | 0.483 | 0.045 | 0.237 | 0.007 | 0.514 |
| base-ar5-short-fixed26:5min | 0.207 | 0.056 | 0.207 | 0 | 0.074 | 0.007 | 0.029 |
| base-bocpd-ar:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base-bocpd-pcaf:1h | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| base-cnn:5min | 0.534 | 0.056 | 0.31 | 0.136 | 0.174 | 0.007 | 0.007 |
| base-glr-ar:1h | 0.603 | 0 | 0 | 0 | 0.147 | 0.007 | 0.021 |
| base-glr-pcaf:1h | 0.328 | 0.074 | 0.034 | 0 | 0.1 | 0.007 | 0 |
| base-pca-fixed26:1h | 0.672 | 0.185 | 0.207 | 0 | 0.247 | 0.007 | 0.007 |
| base-pca-fixed7:1h | 0.759 | 0.185 | 0.31 | 0 | 0.282 | 0 | 0.021 |
| base-pca5-fixed26:5min | 0.655 | 0.13 | 0.517 | 0 | 0.248 | 0 | 0.007 |
| base-pca5-fixed7:5min | 0.638 | 0.111 | 0.483 | 0 | 0.234 | 0.007 | 0 |
| base-pcaf-fixed26:1h | 0.638 | 0.093 | 0.034 | 0.045 | 0.189 | 0 | 0 |
| base-pcaf-fixed60:1h | 0.638 | 0.148 | 0.207 | 0 | 0.208 | 0.007 | 0 |
| base-pcaf-fixed7:1h | 0.603 | 0.148 | 0.172 | 0.091 | 0.24 | 0.007 | 0.021 |
| clim-1h:res | 0.69 | 0 | 0.034 | 0 | 0.163 | 0.007 | 0 |
| ref-1h | 0.707 | 0.056 | 0.31 | 0 | 0.218 | 0.007 | 0.207 |
| ref-5min | 0.603 | 0.204 | 0.138 | 0.045 | 0.221 | 0.007 | 0.107 |

## Target fusion

| detector | level_ramp_steady | shape_steady | variance_steady | level_ramp_wander | mean_all | fa_calib | fa_test |
|---|---|---|---|---|---|---|---|
| OR(base-pcaf-fixed26:1h , 5M-5min:emb) each at 1/100d | 0.655 | 0.13 | 0.138 | 0.045 | 0.223 | 0 | 0 |
| OR(base-pca-fixed26:1h , 5M-5min:emb) each at 1/100d | 0.69 | 0.222 | 0.276 | 0 | 0.274 | 0.007 | 0.007 |
| OR(base-pcaf-fixed26:1h , base-ar-short-fixed26:1h) each at 1/100d | 0.638 | 0.093 | 0.034 | 0.045 | 0.192 | 0.007 | 0 |
| OR(base-pcaf-fixed26:1h , clim-1h:res) each at 1/100d | 0.69 | 0.093 | 0.069 | 0.045 | 0.206 | 0.007 | 0 |
| OR(base-pca-fixed26:1h , clim-1h:res) each at 1/100d | 0.707 | 0.148 | 0.207 | 0 | 0.245 | 0.014 | 0.007 |
