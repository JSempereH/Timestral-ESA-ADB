# Time and resources of every method

Time, CPU and memory of every method on the same footing: what one channel costs per day of telemetry, in the cadence it would run in.

Each method runs alone in a fresh process. `learn` is what it costs to fit it once on one channel; `day` is one more day of one channel, from the prepared
series to the score (reading files and building the hourly means are not included). Cheap methods use one thread; Timestral uses four (and one, for 5M),
with batches of eight channels. CPU seconds are the figure to compare: wall time depends on the threads and on what else the laptop is doing.
`inside` splits a Timestral call into its parts with forward hooks.

## All methods

| method | CPU s to learn, per channel | CPU s per channel-day | times the PCA | 47 channels, 3.5 years, CPU h | channels one core can follow | peak MB |
|---|---|---|---|---|---|---|
| hourly profile | 0.0044 | 1.7e-05 | 0.093 | 0.00029 | 5e+09 | 43 |
| AR, daily lags |  | 3.8e-05 | 0.2 | 0.00063 | 2.3e+09 | 133 |
| DMD (PyDMD, bagged) | 0.52 | 0.00013 | 0.7 | 0.0022 | 6.6e+08 | 153 |
| PCA, 24-h windows | 0.003 | 0.00019 | 1 | 0.0031 | 4.6e+08 | 44 |
| Kalman, local level |  | 0.00036 | 1.9 | 0.006 | 2.4e+08 | 132 |
| Mann-Kendall, daily level |  | 0.00042 | 2.3 | 0.007 | 2e+08 | 128 |
| plain CUSUM, 7-day reference |  | 0.00049 | 2.6 | 0.0081 | 1.8e+08 | 43 |
| matrix profile |  | 0.0012 | 6.7 | 0.021 | 7e+07 | 179 |
| climatology (adaptive limits) |  | 0.0051 | 27 | 0.084 | 1.7e+07 | 128 |
| unattended monitor (§7.16) |  | 0.0072 | 39 | 0.12 | 1.2e+07 | 51 |
| Mann-Kendall, daily noise |  | 0.011 | 59 | 0.18 | 7.9e+06 | 129 |
| ATHMoS-like, 1 year, refitted weekly | 0.78 | 0.13 | 684 | 2.1 | 6.8e+05 | 369 |
| ATHMoS-like, 30 days, refitted daily | 0.12 | 0.14 | 727 | 2.3 | 6.4e+05 | 157 |
| Timestral 5M: drift, 1 h, 8 days ahead |  | 0.21 | 1134 | 3.5 | 4.1e+05 | 353 |
| Timestral 5M: drift, 5 min, embeddings |  | 0.59 | 3164 | 9.8 | 1.5e+05 | 353 |
| Timestral 28M: drift, 1 h, 8 days ahead |  | 0.68 | 3624 | 11 | 1.3e+05 | 447 |
| Timestral 28M: drift, 5 min, embeddings |  | 1.4 | 7494 | 23 | 6.2e+04 | 447 |
| Timestral 5M: detect, native, horizon 1024 |  | 2.1 | 11096 | 34 | 4.2e+04 | 340 |
| Timestral 123M: drift, 1 h, 8 days ahead |  | 3.1 | 16748 | 52 | 2.8e+04 | 807 |
| Timestral 123M: drift, 5 min, embeddings |  | 4.2 | 22347 | 69 | 2.1e+04 | 807 |
| Timestral 209M: drift, 1 h, 8 days ahead |  | 4.3 | 23147 | 72 | 2e+04 | 1144 |
| Timestral 28M: detect, native, horizon 1024 |  | 6.4 | 34525 | 107 | 1.3e+04 | 437 |
| Timestral 209M: drift, 5 min, embeddings |  | 7.3 | 39350 | 122 | 1.2e+04 | 1143 |
| Timestral 5M: detect, native, horizon 128 |  | 9.8 | 52737 | 164 | 8.8e+03 | 337 |
| Timestral 123M: detect, native, horizon 1024 |  | 23 | 122825 | 382 | 3.8e+03 | 813 |
| Timestral 28M: detect, native, horizon 128 |  | 32 | 171658 | 534 | 2.7e+03 | 431 |
| Timestral 5M: forecast, native, context 8192 |  | 32 | 172445 | 536 | 2.7e+03 | 369 |
| Timestral 209M: detect, native, horizon 1024 |  | 34 | 181991 | 566 | 2.5e+03 | 1151 |
| Timestral 123M: detect, native, horizon 128 |  | 111 | 594813 | 1849 | 7.8e+02 | 806 |
| Timestral 28M: forecast, native, context 8192 |  | 131 | 704384 | 2190 | 6.6e+02 | 482 |
| Timestral 209M: detect, native, horizon 128 |  | 182 | 976846 | 3037 | 4.7e+02 | 1143 |

## Timestral by use

| model | threads | use | forecasts per day | ms per forecast | CPU s per channel-day | 47 channels, one day, wall s | peak MB |
|---|---|---|---|---|---|---|---|
| Timestral 5M | 4 | detect, native, horizon 1024 | 5.6 | 91 | 2.1 | 24 | 340 |
| Timestral 5M | 4 | detect, native, horizon 128 | 45.2 | 52 | 9.8 | 110 | 337 |
| Timestral 5M | 4 | forecast, native, context 8192 | 45.2 | 178 | 32 | 378 | 369 |
| Timestral 5M | 4 | drift, 5 min, embeddings | 6 | 23 | 0.59 | 6 | 353 |
| Timestral 5M | 4 | drift, 1 h, 8 days ahead | 1 | 52 | 0.21 | 2 | 353 |
| Timestral 5M | 1 | detect, native, horizon 1024 | 5.6 | 161 | 0.93 | 43 | 339 |
| Timestral 5M | 1 | detect, native, horizon 128 | 45.2 | 83 | 4.1 | 177 | 335 |
| Timestral 5M | 1 | forecast, native, context 8192 | 45.2 | 402 | 19 | 853 | 361 |
| Timestral 5M | 1 | drift, 5 min, embeddings | 6 | 27 | 0.18 | 8 | 342 |
| Timestral 5M | 1 | drift, 1 h, 8 days ahead | 1 | 80 | 0.087 | 4 | 342 |
| Timestral 28M | 4 | detect, native, horizon 1024 | 5.6 | 280 | 6.4 | 74 | 437 |
| Timestral 28M | 4 | detect, native, horizon 128 | 45.2 | 180 | 32 | 383 | 431 |
| Timestral 28M | 4 | forecast, native, context 8192 | 45.2 | 719 | 131 | 1527 | 482 |
| Timestral 28M | 4 | drift, 5 min, embeddings | 6 | 57 | 1.4 | 16 | 447 |
| Timestral 28M | 4 | drift, 1 h, 8 days ahead | 1 | 168 | 0.68 | 8 | 447 |
| Timestral 123M | 4 | detect, native, horizon 1024 | 5.6 | 1044 | 23 | 277 | 813 |
| Timestral 123M | 4 | detect, native, horizon 128 | 45.2 | 602 | 111 | 1279 | 806 |
| Timestral 123M | 4 | drift, 5 min, embeddings | 6 | 168 | 4.2 | 47 | 807 |
| Timestral 123M | 4 | drift, 1 h, 8 days ahead | 1 | 752 | 3.1 | 35 | 807 |
| Timestral 209M | 4 | detect, native, horizon 1024 | 5.6 | 1472 | 34 | 391 | 1151 |
| Timestral 209M | 4 | detect, native, horizon 128 | 45.2 | 991 | 182 | 2105 | 1143 |
| Timestral 209M | 4 | drift, 5 min, embeddings | 6 | 301 | 7.3 | 85 | 1143 |
| Timestral 209M | 4 | drift, 1 h, 8 days ahead | 1 | 1064 | 4.3 | 50 | 1144 |

## Timestral: start-up, memory and where the time goes

| model | threads | parameters (M) | import s | load s | peak MB while loading | resident MB | patches in | attention | feed-forward | norms and residuals | quantiles out | outside the model (scaling, sorting, copies) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Timestral 5M | 4 | 5.2 | 6.2 | 1.1 | 346 | 329 | 2% | 37% | 25% | 6% | 4% | 27% |
| Timestral 5M | 1 | 5.2 | 6.4 | 1.2 | 345 | 328 | 2% | 39% | 32% | 4% | 5% | 18% |
| Timestral 28M | 4 | 27.8 | 6.4 | 2.6 | 503 | 398 | 2% | 43% | 41% | 4% | 2% | 9% |
| Timestral 123M | 4 | 122.6 | 6.3 | 8.7 | 1225 | 760 | 1% | 47% | 46% | 3% | 1% | 2% |
| Timestral 209M | 4 | 209.3 | 6.3 | 13.4 | 1890 | 1091 | 1% | 47% | 47% | 2% | 1% | 1% |

## Searching past alarms

| query | past alarms | CPU s per alarm, 47 channels | peak MB |
|---|---|---|---|
| past alarms by which channels move | 2044 | 1 | 296 |
| past alarms by DTW | 2044 | 17 | 304 |
