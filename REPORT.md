# Timestral on ESA-ADB telemetry (Mission 2): is it worth using?

This report evaluates the four Timestral variants (Mistral AI, Oct 2026; 5M, 28M, 123M and 209M
parameters) on the real telemetry of Mission 2 of the ESA Anomaly Detection Benchmark,
**at the original sampling of the data**. Everything ran on a laptop with no GPU (Intel i5-8350U,
4 physical cores, 15 GB RAM). Every number comes from `results/tables.md` (E1/E2), which
`scripts/make_report.py` regenerates, from `results/full_mission/` (E3), or from `results/change/` and `results/patterns/` (E4).

## Verdict

**For forecasting telemetry, yes. For anomaly detection on this mission, not as the main
detector: it does not beat a trivial adaptive limit check.**

1. **Forecasting (E1): Timestral is clearly better than the baselines.**
   - It reduces CRPS by 25-34 % against the naive baseline, with 95 % CIs well away from 0. The
     gain holds at every lead from 15 s to 4 h.
   - Its prediction intervals are well calibrated.
   - Two requirements: standardise the input, and give it at least 2048 context steps.
2. **Unsupervised online detection (E2): Timestral ties with or loses to the climatology.** The
   climatology is the adaptive limit check built from the quantiles of the recent history, and it
   costs almost nothing.
   - The best Timestral configurations (5M or 28M with horizon 1024) reach F0.5 0.55-0.57,
     against 0.57 for the climatology. The probability that they beat it is 0.31-0.51.
   - The "natural" configurations (horizon 128) are significantly worse than the climatology:
     F0.5 0.48-0.50, with P(beating it) = 0.02-0.03.
   - 5M and 28M do beat the naive baseline (P(F0.5 > naive) = 0.73-0.99).
   - At a fixed false-alarm budget, Timestral detects slightly more: recall 0.61-0.67 at
     ≤ 1 FA/day, against 0.56 for the climatology and 0.53 for the naive baseline. With an
     unsupervised threshold, it pays for that recall with more false alarms.
3. **Model size does not help in either task.** 123M and 209M detect no better than 5M and cost
   15-40× more. 209M is the worst detector of all.
4. **If Timestral is used, use 5M.** Two options:
   - Horizon 1024. It costs 0.6 s of CPU per channel-day, about 140 000× faster than real time
     per channel.
   - Horizon 128 with context 8192, if recall matters most.
5. **Multivariate mode (channel group as joint input) does not help (§5.1).** It changes 0-3 of
   94 detections (not significant), including on multivariate-local anomalies. It costs 3-4.5×
   more CPU, so a multivariate 123M run is not worth it.
6. **Full-mission streaming (E3) confirms this and adds a warning.**
   - Streaming all 47 channels over 3.5 years, Timestral-5M and the climatology detect the same
     number of channel-anomaly pairs (86 of 185 at k=3). Timestral raises 1.2-1.7× more false
     alarms doing so.
   - **Under the official ESA-ADB protocol (§6.1)** both beat every published detector on the full channel set (F0.5 0.18 and 0.12 against 0.08) and lose clearly on the lightweight one. The mission plan removes
     most repeated alarms on known operations (99 % to 7 %).
   - **Neither detector is usable on its own as an anomaly alarm.** Over the whole mission,
     anomalies are so rare that fewer than 2 % of alarms point at one. Most alarms land on rare
     nominal events, which these detectors also find, but cannot tell apart from anomalies.
   - E2's F0.5 values rank detectors correctly, but they overstate production precision by about
     two orders of magnitude, because E2 oversamples anomaly episodes.
   - Timestral's forecasting advantage holds steadily across all 3.5 years.

7. **Subtle, persistent changes (E4, §7): competitive on large changes, not better than cheap detectors overall.**
   - The residual of a rolling forecast fails: the forecaster absorbs the new level within days (100 % of a 2 sigma
     level shift by days 3-7), so it detects 0.09-0.36 of large level and ramp changes on steady hosts.
   - Forecasts made 1 or 7 days ahead (hourly bins) avoid the absorption and detect 0.74-0.83 at a test false-alarm rate
     of 0.02-0.06; the embedding drift of 5M at 5 min detects 0.67 at 0.03. A PCA fitted once detects 0.74-0.79
     and a model-free CUSUM 0.71-0.78. With 29 steady hosts these differences are small.
   - Over all changes the fixed PCA is better than every Timestral detector (0.33-0.40 of all scenarios against
     0.15-0.27). Timestral is weak on amplitude, period, phase and variance changes.
   - Nothing detects small changes reliably, nor the 27 % of hosts that wander around their own reference. Larger models
     do not help.
   - Prognostic of ramps is promising but unproven: on the 10 ramps of 1 sigma where both methods give a prediction, the
     median crossing-time error is 3 h against 8 h for a line fit. There is no real run-to-failure data.
   - **For drifts that take weeks, a Mann-Kendall trend test on daily medians is the best detector** (0.30 of the ramps within 60 days,
     against 0.15 for the fixed PCA, §7.12), and still misses most of them because many channels wander by themselves.
     The same test on the daily noise finds 0.65 of the slowly growing deviations (optimistic, §7.12). An ATHMoS-like monitor finds 0.03 of the ramps.
   - **Refitting often on the latest data teaches the drift to the model;** leaving out the latest 30-60 days avoids it (§7.12).
   - **The operator can be told "the most similar past case is...", not "this has already happened"** (§7.13). 
   - **Discounting the movement explained by telecommands and auxiliary channels** gains little (+0.04, 95 % CI -0.04 to +0.10, §7.17).
   - **An ensemble of Timestral forecasts issued 1, 7, 30 and 60 days before does not beat the trend test** (0.25 against 0.28), and a naive forecaster does as well as Timestral (§7.19).
   - **An audit of the validation** (§7.18) found leaks between calibration and test. The main conclusions hold with a stricter split; two were toned down.
   - **As a whole and without people, the proposed system fails** (§7.16): an incident is open 98 % of the time. The trend tests alone give about 5 incidents a month
     and see 0.22 of the slow drifts.

The forecasting gain does not carry over to detection because Mission 2 anomalies are large
departures from recent behaviour, and any reasonable band catches them. Predicting the fine
detail of nominal behaviour better adds no signal where it matters.

## 1. Data and protocol

**Data.**
- 100 channels over 3.5 years (2000-01 → 2003-07), with 7.39 M samples per target channel.
- The 47 target channels share a single timeline: an 18 s grid plus a second stream interleaved
  every 270 s (gaps of 15.75 s + 2.25 s). There are almost no communication gaps.
- Many channels are step-like: 80-98 % of their samples repeat the previous value.
- The labels contain **31 anomalies** (186 channel-anomaly segments) and 613 rare nominal
  events.

**The time is not real time.** To anonymise the missions, ESA stretched each timeline by an undisclosed factor larger than 1 (paper, supplementary 2.3). Every "day",
"hour" and "alarms per day" of this report is in dataset time, so real rates per day are higher and real durations shorter, by the same unknown factor.
Comparisons between detectors do not change. Any figure that a person would plan with (alarms a month, days until a drift is seen, months of data to start) has to
be recomputed with the real clock of the mission. The paper also says that this mission has no obvious periodicity, so 24 h is a window length here, not a physical cycle.

**Native sampling.**
- Every native sample is one model step. Nothing is interpolated.
- Long gaps (> 5 × the median period) are inserted as missing (NaN) steps, capped at a quarter of
  the context. In Mission 2 this rarely triggers, because there are almost no gaps.

**Baselines.** Both use the same interface and the same 21 quantiles as Timestral.
- *Naive*: the last value plus the empirical quantiles of the h-step changes in the context.
- *Climatology*: the empirical quantiles of the last 4096 samples (~17 h), held flat over the
  horizon. This is an adaptive limit check, like the out-of-limits monitoring operations teams
  already run.

**E1, forecasting.**
- 376 origins: 8 per target channel, drawn at random across the mission, with no annotation in
  the horizon.
- Every configuration is scored on exactly the same origins.
- Each origin gets one 1024-step forecast, sliced by lead. Truncating the horizon was checked not
  to change the forecast (relative difference ~1e-6).

**E2, online anomaly detection.**
- Episodes:
  - 94 channel-anomaly episodes: up to 4 channels per anomaly, window [start − 12 h, end + 6 h],
    capped at 2 days.
  - 60 random control days with no anomaly.
  - In total, 144 channel-days and 2.1 M samples.
- Inference is causal. Every 128 samples (~32 min) the model forecasts the next 128, and each
  sample is scored on arrival against a forecast made before it. The model never sees a label.
- Per-sample score: the distance outside the 98 % interval, in interval widths (`exceed98`).
  Three other definitions are compared.
- Alarms closer than 30 min are merged.

**E3, full-mission streaming.**
- The two best detectors of E2 by cost and quality (climatology, and Timestral-5M with context
  2048 and horizon 1024) stream every target channel from the start of the mission to its end.
- The per-channel online threshold warms up once, at the start, and then runs for 3.5 years.

## 2. Metrics: which make sense here

| Metric | Useful? | Why |
|---|---|---|
| MASE / WQL (GIFT-Eval) | No | Scale ≈ 0 on flat channels and values of ~1e-11: they blow up or divide by zero |
| **Per-channel normalised CRPS and MAE, as skill vs naive** | **Yes, main E1 metric** | Same windows, the scale cancels, and it answers "does it beat something trivial?" |
| 80/98 % interval coverage | Yes | The anomaly score depends on calibrated quantiles |
| Sample-wise AUC-PR | Hardly | Dominated by long anomalies; barely separates models |
| **Corrected event-wise F0.5 (after the ESA-ADB paper), TNR measured in time** | **Yes** | Rewards few, well-placed alarms. Ours counts alarms that hit in the precision; the paper counts events. In E2 it changes at most 0.02 and no conclusion; with all channels merged it inflates the score, so §6.1 uses the official code |
| **Operator priorities of the ESA-ADB paper** (subsystems and channels, alarms per event, timing) | **Yes, §6.1** | In that order, after false alarms and events found. Official code, `src/tsbench/esa_adb` |
| **Recall at ≤ X false alarms/day** | **Yes, the operational one** | It is what an operations engineer decides on |
| F0.5 at the *oracle* threshold | Only as a bound | Uses the test labels |
| **F0.5/recall with the unsupervised online threshold (L2)** | **Yes, the production one** | k × 99.9th percentile of the channel's own past non-alarmed scores (12 h); k fixed a priori |

With 31 anomalies, every comparison carries a **95 % cluster-bootstrap CI**: clusters are channels
in E1, and anomalies plus control days in E2, paired against the other detectors.

## 3. Resources (CPU, RAM, time)

![resources](results/figures/resources.png)

- **RAM is not a problem.** Peak RSS is 0.3 GB (5M), 0.4 GB (28M), 0.75-1.2 GB (123M) and
  1.05-1.6 GB (209M). Loading 209M peaks at 1.8 GB because of the safetensors copy.
- **Start-up:** ~7-8 s for `import torch`, plus 2 s (5M) to 15 s (209M) to load the model. Keep
  the process resident rather than starting it per request.
- **Latency per series** (H=128, 4 threads, best batch), for contexts 512 to 2048:

  | Model | ms per series |
  |---|---|
  | 5M | 21-49 |
  | 28M | 59-179 |
  | 123M | 254-831 |
  | 209M | 414-1539 |

  The cost grows almost linearly with the context: 32 768 steps cost 1.1 s (5M) and 26 s (209M)
  per series.
- **Runtime settings:**
  - 4 threads, matching the physical cores. 8 threads is slower because of hyper-threading.
  - Batch 8. Batch 32 only helps 5M.
  - `symmetric_averaging=False` halves the time for ≤ 0.01 of skill.
  - A horizon up to 1024 steps costs about the same as 128, because it is a single decoding
    block. Beyond that, the cost doubles per block.
- **Real throughput in E2** (including window preparation and scoring), in CPU seconds per
  channel-day of telemetry: 2.7 s for 5M and 10.2 s for 28M. For the 47 channels, 5M processes
  one day of telemetry in ~2 min and 28M in ~8 min. Both are far faster than real time on a
  laptop.
- **123M/209M in E2:** 42 s and 31 s per channel-day (209M without symmetric averaging).
  - The 123M figure is inflated because it ran alongside an unrelated process using ~2-3 cores.
    Its clean cost, estimated from E1, is ~35-40 s.
  - Even so, both are 15-40× more expensive than 5M.

### 3.1 Every method on the same footing
What one channel costs per day of telemetry, in the cadence it would run in, each method alone in a fresh process (`scripts/bench_profile.py`; full tables in
`results/profile.md`). CPU seconds, from the prepared series to the score; reading files is not included. Cheap methods use one thread, Timestral four.

| Method | Learn, CPU s per channel | CPU s per channel-day | 47 channels, 3.5 years, CPU h | Peak RAM, MB |
|---|---|---|---|---|
| Hourly profile | 0.004 | 0.00002 | < 0.001 | 43 |
| AR with daily lags | in the next column | 0.00004 | < 0.001 | 133 |
| DMD (PyDMD, bagged) | 0.52 | 0.0001 | 0.002 | 153 |
| PCA of 24-h windows | 0.003 | 0.0002 | 0.003 | 44 |
| Kalman, local level | in the next column | 0.0004 | 0.006 | 132 |
| Mann-Kendall, level | none | 0.0004 | 0.007 | 128 |
| Plain CUSUM | none | 0.0005 | 0.008 | 43 |
| Matrix profile | none | 0.001 | 0.02 | 179 |
| Climatology (adaptive limits) | none | 0.005 | 0.08 | 128 |
| Mann-Kendall, noise | none | 0.011 | 0.18 | 129 |
| Whole unattended monitor (§7.16) | included | 0.007 | 0.12 | 51 |
| ATHMoS-like, 30 days / 1 year | 0.12 / 0.78 | 0.14 / 0.13 | 2.3 / 2.1 | 157 / 369 |
| **Timestral 5M**: drift, 1 h ahead by days | none | **0.21** | 3.5 | 353 |
| **Timestral 5M**: drift, 5 min, embeddings | none | **0.59** | 9.8 | 353 |
| **Timestral 5M**: detection, native, horizon 1024 | none | **2.1** | 34 | 340 |
| Timestral 5M: detection, native, horizon 128 | none | 9.8 | 164 | 337 |
| Timestral 5M: forecast, context 8192, horizon 128 | none | 32 | 536 | 369 |
| Timestral 28M: detection, native, horizon 1024 | none | 6.4 | 107 | 437 |
| Timestral 123M: detection, native, horizon 1024 | none | 23 | 382 | 813 |
| Timestral 209M: detection, native, horizon 1024 | none | 34 | 566 | 1151 |

The monitor row does not include computing the daily noise value (0.011). Half-space trees, LODA and Chronos-Bolt are not in the table: their packages are not installed.

**Timestral in detail** (four threads, batches of eight channels):

| | 5M | 28M | 123M | 209M |
|---|---|---|---|---|
| Import + load, s | 6.2 + 1.1 | 6.4 + 2.6 | 6.3 + 8.7 | 6.3 + 13.4 |
| Peak RAM while loading / resident, MB | 346 / 329 | 503 / 398 | 1225 / 760 | 1890 / 1091 |
| One forecast (context 2048, horizon 1024), ms | 91 | 280 | 1044 | 1472 |
| 47 channels, one day of telemetry, wall s | 24 | 74 | 277 | 391 |
| Time in attention / feed-forward | 37 % / 25 % | 43 % / 41 % | 47 % / 46 % | 47 % / 47 % |
| Time outside the network (scaling, sorting, copies) | 27 % | 9 % | 2 % | 1 % |

- **Any Timestral costs a thousand times more than a PCA or more, and it is still affordable:** 5M needs 24 s a day for the 47 channels. The reason not to use it as a detector
  is that it does not detect better, not that it is slow.
- **The horizon decides the bill.** Going from horizon 1024 to 128 multiplies the cost by almost five, because it forecasts eight times as often, and detection does not improve (§5).
- **With 5M, four threads waste CPU:** 2.1 s per channel-day against 0.93 with one thread, for 1.8 times the speed.
  Splitting the channels over four single-thread processes is better than one process with four threads: 17.7 against 10.6 forecasts/s
  with 5M (1.7 times) and 5.1 against 3.5 with 28M (1.5 times), with about 30-40 % less CPU per forecast. Each process keeps its own copy
  of the model in memory. Measured in batches of 8, in runs of 14-20 s.
- Start-up is dominated by importing torch (6 s), so the process should stay resident.
- The laptop was in normal use (1-35 % of CPU by other programs before each test). CPU seconds hold; wall times can vary.

## 4. E1: does Timestral forecast the telemetry better?

![forecasting](results/figures/forecast_skill.png)

**Yes, clearly**, as long as the input is normalised and the context is ≥ 2048 steps (~8.5 h).

| Model | ctx 512 | ctx 2048 | ctx 8192 | ctx 32768 | s/series (ctx 2048, H=1024) |
|---|---|---|---|---|---|
| 5M | 0.21 | 0.25 [0.18-0.31] | 0.31 | 0.32 | 0.09 |
| 28M | 0.22 | 0.29 [0.23-0.34] | 0.32 | 0.33 | 0.33 |
| 123M | 0.22 | 0.30 [0.25-0.35] | 0.34 [0.29-0.39] | n/a | 1.26 |
| 209M | 0.22 | 0.30 [0.24-0.35] | 0.34 [0.29-0.39] | n/a | 1.34 |

*CRPS skill against the naive baseline, leads 1-128 (~32 min). 95 % CIs from a bootstrap over
channels.*

- **The gain holds at every lead (15 s to 4 h) and for every channel type:**
  - Noisy continuous channels: +0.35-0.37.
  - Near-constant channels: +0.22-0.32.
  - Step-like channels: only +0.08-0.13. This is where the naive baseline is almost unbeatable.
- **The intervals are well calibrated:** 98 % coverage of 0.984-0.988, against 0.982 for the
  naive baseline and 0.905 for the climatology.
- **Context matters more than model size.**
  - 5M with context 8192 (0.31; 0.21 s/series) matches or beats 28M and 123M with context 2048
    (0.29-0.30; 0.33-1.26 s/series).
  - No size makes up for a short context. With 512 every size stays at 0.21-0.22. With 128 the
    model is unusable, because it diverges at long leads.
- **Larger models add little.** 209M adds nothing over 123M. 123M adds little over 28M
  (+0.01-0.03, overlapping CIs) at ~4× the cost.
- **None of these ablations improves anything:**
  - Multivariate mode with the channel group (×3.5 cost).
  - The group's channels as covariates (×7).
  - `log(dt)` as a covariate for the irregular sampling (×4).

  All three give 0.289-0.290, against 0.289 without them. The irregular native sampling needs no
  special treatment.
- **Critical pitfall: normalisation.**
  - Without standardising the input, the skill drops to −12/−19, with clearly negative CIs.
  - The cause: Timestral sets `minimum_scale = 1e-6` internally, and channels 25-28 take values of
    ~1e-11, so their quantiles come out ~2000× too wide.
  - With per-series standardisation (median and standard deviation of the context), the output is
    exactly scale-invariant.

## 5. E2: does Timestral detect anomalies better?

![cost-quality](results/figures/anomaly_cost_quality.png)
![recall-FA](results/figures/anomaly_recall_fa.png)

*Anomalies only: 94 channel-anomaly events from 31 anomalies. `exceed98` score, alarms closer than
30 min merged. The test set is the anomaly episodes plus 30 control days. The other 30 control
days are used only for the "deploy" threshold.*

| Detector | CPU s / channel-day | Oracle F0.5 | Recall at ≤ 1 FA/day | **Online k=2**: F0.5 [95 % CI] · recall · FA/day | **Online k=3**: F0.5 [95 % CI] · recall · FA/day | P(online k=3 F0.5 > climatology) |
|---|---|---|---|---|---|---|
| naive | 0.25 | 0.41 | 0.53 | 0.40 [0.28-0.53] · 0.50 · 0.97 | 0.45 [0.30-0.60] · 0.46 · 0.66 | 0.005 |
| **climatology** | **0.05** | 0.50 | 0.56 | **0.53** [0.39-0.67] · 0.59 · 0.59 | **0.57** [0.42-0.72] · 0.50 · 0.38 | — |
| 5M, ctx 512, H 128 | 0.7 | 0.46 | 0.65 | 0.41 [0.29-0.54] · 0.62 · 1.17 | 0.46 [0.33-0.60] · 0.57 · 0.82 | 0.002 |
| 5M, ctx 2048, H 128 | 2.7 | 0.51 | 0.61 | 0.44 [0.33-0.55] · 0.65 · 1.08 | 0.50 [0.36-0.64] · 0.55 · 0.65 | 0.03 |
| 5M no-sym, ctx 2048, H 128 | 1.1 | 0.50 | 0.61 | 0.41 [0.30-0.53] · 0.64 · 1.23 | 0.46 [0.34-0.59] · 0.55 · 0.78 | 0.001 |
| 5M, ctx 2048, H 32 | 7.8 | 0.50 | **0.67** | 0.42 [0.31-0.54] · 0.63 · 1.13 | 0.51 [0.38-0.64] · **0.56** · 0.65 | 0.06 |
| 5M, ctx 8192, H 128 | 9.7 | 0.50 | 0.64 | 0.48 [0.36-0.59] · **0.66** · 0.93 | 0.53 [0.39-0.67] · **0.56** · 0.59 | 0.12 |
| **5M, ctx 2048, H 1024** | **0.6** | **0.54** | 0.59 | **0.53** [0.41-0.64] · 0.56 · 0.58 | 0.55 [0.41-0.67] · 0.48 · 0.40 | 0.31 |
| 28M, ctx 2048, H 128 | 10.2 | 0.50 | 0.61 | 0.43 [0.31-0.54] · 0.62 · 1.05 | 0.49 [0.35-0.61] · 0.54 · 0.67 | 0.02 |
| 28M no-sym, ctx 2048, H 128 | 4.9 | 0.49 | 0.61 | 0.40 [0.29-0.51] · 0.60 · 1.14 | 0.46 [0.33-0.58] · 0.54 · 0.76 | 0.007 |
| 28M, ctx 2048, H 1024 | 2.1 | **0.54** | 0.57 | 0.52 [0.39-0.64] · 0.57 · 0.60 | **0.57** [0.44-0.70] · 0.50 · 0.37 | 0.51 |
| 123M, ctx 2048, H 128 | 41.9* | 0.43 | 0.64 | 0.47 [0.33-0.59] · 0.62 · 0.91 | 0.48 [0.33-0.63] · 0.53 · 0.66 | 0.02 |
| 209M no-sym, ctx 2048, H 128 | 30.6* | 0.39 | 0.49 | 0.38 [0.26-0.49] · 0.60 · 1.29 | 0.43 [0.30-0.55] · 0.52 · 0.84 | 0.001 |

*\* Inflated by contention with another process; see §3. The full tables, with every score kind
and threshold, are in `results/tables.md`. 95 % CIs from a cluster bootstrap over 61 clusters
(anomalies + control days), paired between detectors.*

**Reading:**
- **Against the naive baseline, Timestral wins.** It has more recall at the same false-alarm
  budget (P(recall > naive) = 0.80-1.00).
- **Against the climatology, it does not.** In online mode the climatology gives the best F0.5
  with fewer false alarms. Timestral with H ≤ 128 catches a few more events (recall 0.53-0.66
  against 0.50-0.59), at the cost of ~1.6-1.8× more false alarms at the same k.
- **The long horizon (H=1024) is Timestral's best detection variant, and also its cheapest** (one
  forecast every ~4 h). Its band is wider and steadier, closer to the climatology. That the
  "slow" band beats the precise one again suggests the useful signal is the size of the
  departure, not the fine detail of the forecast.
- **Context:** going from 2048 to 8192 raises recall a little (+0.01-0.02) at 3.6× the cost. With
  512, F0.5 drops (0.46 at both the oracle threshold and online k=3).
- **Symmetric averaging:** turning it off costs 0.03-0.04 of online F0.5 (5M: 0.50 → 0.46 at
  k=3) for half the price. It matters more for detection than for forecasting (≤ 0.01 of skill).
- **Score definition:**
  - `exceed98` is the best for Timestral (oracle 0.50-0.54).
  - `exceed80` and `zmed` collapse (0.18-0.29). The 80 % interval of a good forecaster is too
    narrow, so it fires on nominal noise.
  - `crps` sits in between (0.44-0.49).
- **All annotations** (anomalies plus rare nominal events) tell the same story. Oracle F0.5 is
  0.80 for the climatology, 0.80 for Timestral-5M and 0.66 for the naive baseline.

**Caveats about the metric:**
- Without merging alarms, Timestral H=128 "rises" to F0.5 ≈ 0.58 online, but at 1.6-2.3 FA/day
  instead of 0.65.
  - The reason: the corrected event-wise F0.5 counts every alarm fragment inside an anomaly as a
    hit, so fragmentation inflates precision.
  - This is why the merge is fixed at 30 min, and why recall at a fixed FA/day is always reported
    alongside.
- Sample-wise AUC-PR (0.09-0.10 for every detector) does not separate the models.

### 5.1 Multivariate mode (channel group as joint input)

Multivariate-local anomalies were the weakest type (E3 per-channel recall 0.31). The test was
whether forecasting each target jointly with the other target channels of its `group` (2-6
channels; about 21 % of forecast rows come from channels without a group partner, which stay univariate) catches them better. Three configurations
were rerun in multivariate mode on the same 154 E2 episodes; the score is still the target
channel's own `exceed98`.

| Config (exceed98, merge30m) | Oracle F0.5 uni → mv | Recall ≤ 1 FA/day uni → mv | Online k=3 F0.5 uni → mv | Online k=3 recall uni → mv | Online k=3 FA/day uni → mv | CPU s/channel-day uni → mv |
|---|---|---|---|---|---|---|
| 5M ctx2048 H1024 | 0.540 → 0.552 | 0.585 → 0.617 | 0.549 → 0.547 | 0.479 → 0.468 | 0.396 → 0.384 | 0.6 → 1.8 |
| 28M ctx2048 H1024 | 0.539 → 0.544 | 0.574 → 0.585 | 0.573 → 0.567 | 0.500 → 0.500 | 0.372 → 0.384 | 2.1 → 5.4 |
| 28M ctx2048 H128 | 0.496 → 0.507 | 0.606 → 0.628 | 0.486 → 0.523 | 0.543 → 0.574 | 0.673 → 0.613 | 10.2 → 46.1 |

Online k=3 detections by anomaly type (94 anomaly events in the test episodes):

| Config | Multivariate-Global (36) | Multivariate-Local (49) | Univariate-Local (9) |
|---|---|---|---|
| Climatology | 21 | 23 | 3 |
| 5M H1024 uni / mv | 23 / 23 | 19 / 18 | 3 / 3 |
| 28M H1024 uni / mv | 23 / 22 | 21 / 22 | 3 / 3 |
| 28M H128 uni / mv | 23 / 25 | 25 / 26 | 3 / 3 |

Paired per-episode comparison, online threshold (events gained / lost by mv vs uni):

| Config | k=2 | k=3 |
|---|---|---|
| 5M H1024 | +2 / −3 | +0 / −1 |
| 28M H1024 | +2 / −1 | +1 / −1 |
| 28M H128 | +2 / −0 (sign test p = 0.50) | +3 / −0 (p = 0.25) |

**Reading.** Multivariate mode changes almost nothing.
- The aggregate forecasts are nearly identical (5M: MAE 0.00827 vs 0.00828; 98 % coverage 0.930
  vs 0.929).
- Detection differences are 0-3 events out of 94, none significant.
- Multivariate-local anomalies do not improve: 18-26 detected of 49, as in univariate mode.
- The only consistent direction is 28M H128, which gains 3 events and slightly lowers FA/day.
  Even there it does not beat climatology's F0.5 at k=3 (0.523 vs 0.570), and it costs 4.5×
  more CPU.
- RAM peaks at 2.0-2.5 GB, against 1.1-1.2 GB univariate.

**Decision: a multivariate 123M run is not worth it.**
- In univariate mode, 123M detects no better than 28M.
- Multivariate mode adds nothing measurable at 5M or 28M.
- A 123M multivariate E2 run would cost about 6-8 h of CPU for an expected gain within noise.

The model probably fails to exploit cross-channel structure because Timestral's multivariate
input is a set of related series, not a learned model of the dependencies between them. A
multivariate-local anomaly breaks a relationship between channels while each channel stays
within its own normal range. Such an anomaly needs an explicit cross-channel residual, for
example the target's forecast error given the other channels' *observed* values (known
covariates) instead of their joint forecast, or a dedicated multivariate detector.

## 6. E3: streaming the whole mission

*`scripts/run_full_mission.py`; every table in `results/full_mission/tables.md`. Each of the 47
target channels is streamed from 2000-01 to 2003-07 (59 952 channel-days, 347 M samples). The
online threshold (k × rolling 99.9 % of the channel's own past non-alarmed scores over 12 h)
warms up once, at the start. `exceed98` score, alarms closer than 30 min merged. No label is
used before scoring. Detectors: the climatology, Timestral-5M (context 2048, horizon 1024), and
their union (alarm if either alarms).*

**Cost.**
- Timestral-5M streamed the whole mission in **5.3 h of wall time** (0.31 s per channel-day,
  21 CPU-hours on 4 cores, peak RSS 1.1 GB). That is ~5 800× faster than real time for all 47
  channels together.
- The climatology took 0.76 h.

**Not an independent test.** The two configurations were chosen with E2, whose episodes come from this same mission. E3 shows what happens with the real base rate
and without a break; it does not confirm the choice on new data.

**Three ways to count false alarms.** They answer different operational questions:
- *Anomalies only*: an alarm on a rare nominal event is a false alarm. This is stricter than the ESA-ADB paper, whose "anomalies only"
  tables ignore the alarms on rare nominal events (§6.1).
- *Known events dropped*: alarms that overlap an annotated rare nominal event are discarded, as
  an operator with a calendar of planned events would. This uses those labels, so it is an
  optimistic view. It is the closest to the paper's "anomalies only". The real calendar is tested in §6.1.
- *All annotations*: every annotated event, anomaly or nominal, counts as something worth
  flagging.

**Per channel** (pooled over 47 channels; FA/day is per channel):

| Detector | k | Recall (of 185) | FA/day, anomalies only | FA/day, known events dropped | Raw precision, known events dropped | F0.5, all annotations (recall) |
|---|---|---|---|---|---|---|
| climatology | 2 | 0.49 (91) | 0.53 | 0.36 | 0.5 % | 0.36 (0.86) |
| climatology | 3 | 0.46 (86) | 0.24 | **0.09** | **1.7 %** | **0.66** (0.81) |
| Timestral-5M H1024 | 2 | 0.51 (94) | 0.56 | 0.40 | 0.5 % | 0.33 (0.84) |
| Timestral-5M H1024 | 3 | 0.46 (86) | 0.29 | 0.15 | 1.0 % | 0.54 (0.80) |
| union | 3 | 0.50 (92) | 0.37 | 0.21 | 0.8 % | 0.48 (0.86) |

**System level** (the alarms of all 47 channels merged into one stream, against the 31 anomaly
IDs):

| Detector | k | Anomalies detected | FA/day, anomalies only | FA/day, known events dropped | Anomalies detected, known events dropped |
|---|---|---|---|---|---|
| climatology | 3 | 21 / 31 | 3.4 | 2.7 | 19 / 31 |
| Timestral-5M H1024 | 3 | 23 / 31 | 4.8 | 4.2 | 20 / 31 |
| union | 3 | 24 / 31 | 6.6 | 5.9 | 21 / 31 |

Dropping alarms that overlap known events also removes a few true detections at system level.
Merging all 47 channels produces long alarm intervals, and some of them touch a rare nominal
event on another channel.

**Reading:**
- **The E2 conclusion holds:** same recall, more false alarms.
  - Per channel, at k=3 both detectors catch exactly 86 of 185 channel-anomaly pairs.
  - Timestral raises 1.2× more false alarms in the anomalies-only view, and 1.65× more of the
    alarms no known event explains.
  - At system level, Timestral finds 2 more of the 31 anomalies at 1.4× the false-alarm rate.
  - The union adds 6 channel-anomaly pairs (+3 %) and 1 system-level anomaly, for +0.12 FA/day per
    channel.
- **Precision collapses over the whole mission.**
  - With the strict count, the raw precision is 0.6 % (climatology) and 0.5 % (Timestral) at
    k=3. That is about 170 alarms per detected anomaly, and the corrected F0.5 is ≈ 0.01 for
    every detector.
  - The cause is the base rate, not the detectors. 185 channel-anomaly events in 59 952
    channel-days is one per 324 channel-days, while E2 packed 94 anomaly episodes into 144
    channel-days. E2's F0.5 ranks detectors, but it is not an estimate of production precision.
- **Most alarms are real events.**
  - 62 % of the climatology's alarms at k=3 overlap an annotated rare nominal event (14 339 → 5 408
    once those are dropped).
  - With all annotations counted as events, the climatology reaches F0.5 0.66 and recall 0.81,
    and Timestral 0.54 and 0.80.
  - Both detectors are good *event* detectors. What they cannot do, without labels or a calendar,
    is tell an anomaly apart from a planned rare event.
- **Detection delay:** when a channel-anomaly pair is detected, the first alarm arrives at the
  anomaly's onset. The median delay is 0 min, the 75th percentile 0.9-1.5 min and the 90th
  percentile 2.7-3 min, for every detector at k = 2-3.
- **Over time:**
  - The false-alarm rate stays flat (at k=3, 0.08-0.10 FA/day per channel for the climatology,
    0.13-0.16 for Timestral, with known events dropped). The online threshold does not drift.
  - Recall falls from 0.53-0.56 (2000) to 0.30-0.33 (2001) and 0.05 (2002). Most 2002 events belong
    to one anomaly (`id_635`, class 25, 16 channels, 25 h), which both detectors miss on all 16 channels.
    They also miss its 2001 class-25 sibling `id_637` on all 16 channels.
  - This class of anomaly is invisible to residual-based detection on single channels, whatever
    the forecaster.
- **The forecast advantage is stable over the whole mission.**
  - On nominal samples, Timestral's median nMAE is 0.046, against 0.071 for the climatology, and
    it improves slightly over the years (0.059 → 0.043).
  - Its 98 % coverage is 0.994, and 0.991 even for the worst 10 % of channels. For the climatology
    it is 0.974, and 0.62 for the worst 10 %.

### 6.1 Under the ESA-ADB protocol, and with the mission plan
The ESA-ADB paper (`papers/ESA-ADB.pdf`) was written with spacecraft operators and ranks what they need: (1) few false alarms and the events found, (2) the affected
subsystem, then the channels, (3) one alarm per event, (4) timing, where late is better than too early, (5) the exact range. The two E3 detectors were scored with its official code, on
its test half (from 2001-10-01) and its two channel sets. Script: `scripts/bench_esa_adb.py`; tables: `results/esa_adb/tables.md`.

**The control reproduces the paper, except for the channels.** GlobalSTD with the authors' preparation (18-s grid) was compared on every published metric in three cases: 3 sigma on the lightweight set and 5 sigma on both.
- Event-wise, alarming precision, timing and affiliation differ by at most 0.003, and subsystems by at most 0.007.
- **Channel recall is higher here** (0.45 against 0.37 on the lightweight set, 0.50 against 0.49 on the full one), and so is channel F0.5, by 0.02-0.05. Neither the preparation nor the way of matching intervals explains it.
- So the channel row below favours us by an unknown amount. The control checks the data, the labels and the metrics, not the other algorithms of the paper, whose figures are copied. Our detectors read the native samples, not the 18-s grid.
- "All events" means anomalies and rare events, as in the official code. Mission 2 has no communication gap or invalid segment.

| Event-wise F0.5, all events | Full set (47 channels) | Lightweight set (11) |
|---|---|---|
| **Climatology, k=3 (ours, online)** | **0.180** | 0.345 |
| Timestral 5M H1024, k=3 (online) | 0.124 | 0.279 |
| Best of the paper on the full set (PCC) | 0.079 | 0.036 |
| Telemanom-ESA-Pruned (paper) | 0.071 | 0.842 |
| Windowed iForest (paper) | out of memory | **0.949** |

| Other priorities, full set, k=3 | Climatology | Timestral 5M | Best of the paper |
|---|---|---|---|
| Subsystems, F0.5 | 0.947 | 0.931 | 0.969 |
| Channels, F0.5 (not reproduced exactly, see above) | 0.910 | 0.898 | 0.791 |
| One alarm per event (alarming precision) | 0.70 | 0.69 | 0.79 |
| Timing (ADTQC) | 0.96 | 0.93 | 0.99 |
| Anomalies only: F0.5 / found (of 6) | 0.003 / 5 | 0.002 / 6 | 0.001 / 6 |

- **On all channels both beat every published detector, without training or labels.** On the lightweight set they do not: detectors trained on 21 months win clearly.
- **The climatology still beats Timestral on the first priority,** as in E2 and E3. Timestral finds one more of the 6 anomalies and names their subsystems and channels better (0.66 against
  0.52, 0.38 against 0.27), which with 6 events proves nothing.
- **For anomalies alone nobody is useful**, in the paper or here: F0.5 is at most 0.003.
- Here an anomaly counts as found if any channel alarms during it. Requiring one of its own channels, the climatology finds 2 of 6 and Timestral 3.
- The settings were chosen on this same mission, so this comparison favours us. Many figures for subsystems are easy: always answering subsystem 1 is right in 98 % of the labelled events.

**The mission plan.** ESA-ADB includes the list of operations with their times (`events.csv`), which comes from the operators and is not a label. We had not used it. An alarm that starts during
an operation of up to 3 days (10 min of tolerance) is counted as explained. Test half, k=3:

| | Climatology | with the plan | Timestral 5M | with the plan |
|---|---|---|---|---|
| Rare events of a known class that alarm again | 0.99 | **0.07** | 0.99 | **0.07** |
| Alarms per channel-day | 0.27 | **0.09** | 0.33 | **0.15** |
| Anomalies found on their own channels (of 6) | 2 | 2 | 3 | 3 |

- **It does what the operators ask for**, that a known rare event does not alarm again, and what similarity to past alarms could not do safely (§7.13).
- **It only explains events that are already annotated.** Of the alarms without annotation, 11 % (climatology) and 8 % (Timestral) fall in the plan, against 12 % for the same alarms moved to other dates of the same
  period at the same hour (75 % and all of the dates give as much or more; a comparison with chance, not a confidence interval). And the
  annotations were made partly from this plan, so the benefit is somewhat circular.
- **It must inform, not silence:** 13 of the 31 anomalies overlap an operation (long phases included), and in 2000-2001 Timestral loses one of 16. The operator card now shows it.
- The hard anomaly `id_631` alarms in 5 of its 8 channels with Timestral at k=2 and in none with the climatology. Nobody sees `id_644`, visible only by comparing two channels.

## 7. E4: subtle, persistent changes (predictive maintenance)

**Question.** Can Timestral catch a slow, persistent change (a drift, a level shift, a change in variance or in the
seasonal shape) before it becomes an alarm, online and unsupervised? E1-E3 asked about anomalies that depart
sharply from recent behaviour. Predictive maintenance asks for the opposite: a small change that stays.

State of the art, sources and a wider comparison (PCA, matrix profile, PySAD, Chronos-Bolt, per-channel
attribution) are in `docs/SOTA_PM.md`. Every number below comes from `results/change/tables.md` unless stated.

**Correction (2026-12-22).** Two bugs in the change scoring were fixed and every affected detector was rescored; the
forecasts, the embedding detectors, the PCA detectors and E1-E3 are not affected.
- The within-bin standard deviation carried floating-point rounding noise on constant bins, but only after an injection.
  `ref-5min` reacted to that noise: its detection of amplitude, period and phase changes was 0.60 at every magnitude and is
  now 0-0.05.
- The spread term of the CUSUM clipped large positive scores but not large negative ones, so single downward outliers
  raised alarms. Fixing it lowers the false alarms of the lagged forecasts (28M-1h-lag at 1 day: 0.186 to 0.029; 5M-1h-lag at
  7 days: 0.443 to 0.021), which the earlier version of this report had dismissed for that reason.

### 7.1 Design
- **Hosts.** 66 channel windows of Mission 2: 40 synthetic (nominal windows of 27 distinct channels, 20 periodic and
  20 not; 20 for calibration, 20 for test) and 26 channels of the two real slow anomalies id_633 and id_635.
- **Changes** (620 injected scenarios, magnitudes in units of the host's short-term sigma): ramp, level, variance,
  seasonal amplitude, period and phase, each at 3-4 magnitudes. Each host also has a null twin with no change.
  35 of 40 hosts are sample-and-hold (98 % of consecutive samples equal), so the injection only changes where the
  host value changes (`INJECT_VERSION = 2`); a smooth injected delta created within-hold variance that the variance
  and native detectors flagged whatever the size.
- **Detectors**, all online and unsupervised, all scored with the same CUSUM-with-restart pipeline:
  - classical CUSUM on the value (`ref-*`, no model);
  - residual of the forecast median against its IQR (`:res`), for Timestral at native, 1 min, 5 min and 1 h, and for
    the climatology;
  - embedding drift (`:emb`): Hotelling T² plus SPE of the model's context embedding against a lagged 7-day bank;
  - lagged forecasts (`-lag`): daily origins with an 8-day horizon, compared 1 or 7 days ahead.
- **Calibration.** Each channel takes the smallest CUSUM threshold that stays silent over its own 26 nominal days
  before monitoring (a channel with none is muted). One margin k per detector is fitted on the 20 calibration hosts'
  null test week to hit 1 false alarm per 30 days (also 1 per 100 days). The 20 test hosts then give the false-alarm
  rate actually obtained. Both rates are reported: they differ a lot for some detectors.
- **Paired attribution.** A detection counts only if it precedes the first alarm of the scenario's null twin (same
  channel, same threshold, identical data before the change), so a nominal alarm is never credited as a detection.
- **Metrics.** Detection within 24 h and 7 days after onset, median delay, minimum detectable magnitude, prognostics
  on ramps (time to cross the reference p99.9 limit, α-λ accuracy, prognostic horizon) and the real cases.

- **Split.** Windows were split, not channels: 7 channels have one window on each side, at different dates. §7.18 repeats the comparison without that.

### 7.2 Does the benchmark measure what it claims?
Checked in `scripts/e4_sanity_injection_calibration.py` and `scripts/e4_sanity_baselines.py`:
- **The injection is exact.** At day 7 the median level shift equals the requested magnitude (0.25 / 0.5 / 1 / 2 sigma)
  and no scenario falls below half of it. Ramps reach 1.6 / 3.2 / 6.5 / 13 sigma.
- **Muted channels are few** (0-8 of 66 per detector).
- **On steady hosts it is sensitive.** The 29 steady synthetic hosts (nominal wander <= 1 sigma) are detected
  at 0.7-0.8 by simple detectors for large level and ramp changes.
- **The 11 wandering hosts are almost undetectable by any detector** (<= 0.09): sawtooth trends, quantised steps and
  counters wander more than 1 sigma around their own lagged reference. That caps every global mean (27 % of hosts),
  so the table below reports steady hosts separately.

### 7.3 Results
Detection within 7 days of the **largest level and ramp changes (2 sigma) on the 29 steady hosts**, at a target of
1 false alarm per 30 days. `mean` is the detection over all kinds, magnitudes and hosts.

| Detector | Large, steady | Mean (all) | FA calib | **FA test** | CPU s / channel-day |
|---|---|---|---|---|---|
| **Timestral 28M, 1 h, forecast 1 day ahead** | 0.83 | 0.19 | 0.029 | **0.029** | n/m |
| Timestral 28M, 1 h, forecast 7 days ahead | 0.81 | 0.23 | 0.029 | 0.050 | n/m |
| Timestral 5M, 1 h, forecast 1 day ahead | 0.81 | 0.17 | 0.029 | 0.064 | 0.31 |
| PCA on 24 h windows, fixed bank 7 d (not Timestral) | 0.79 | 0.38 | 0.014 | 0.079 | ~0 |
| Classical CUSUM, 1 h (`ref-1h`) | 0.78 | 0.23 | 0.029 | 0.064 | ~0 |
| **PCA, fixed bank 26 d (not Timestral)** | 0.74 | 0.33 | 0.029 | **0.043** | ~0 |
| **Timestral 5M, 1 h, forecast 7 days ahead** | 0.74 | 0.18 | 0.021 | **0.021** | 0.31 |
| Climatology residual, 1 h | 0.72 | 0.16 | 0.029 | **0.014** | 0.01 |
| Classical CUSUM, 1 min (`ref-1min`) | 0.71 | 0.32 | 0.029 | 0.057 | ~0 |
| **Timestral 5M, 5 min, embeddings** | 0.67 | 0.19 | 0.029 | **0.029** | 1.33 |
| Timestral 5M, 5 min, context 512, embeddings | 0.66 | 0.17 | 0.029 | 0.021 | 0.62 |
| Timestral 5M, native, embeddings | 0.62 | 0.16 | 0.021 | 0.057 | 1.26 |
| Timestral 5M, 1 h, embeddings | 0.59 | 0.12 | 0.014 | 0.007 | 0.91 |
| Timestral 28M, 5 min, embeddings | 0.50 | 0.15 | 0.029 | 0.007 | 4.87 |
| Chronos-Bolt-small, 1 h, residual (not Timestral) | 0.43 | 0.10 | 0.029 | 0.064 | n/m |
| Timestral 28M, 1 h, residuals | 0.36 | 0.10 | 0.029 | 0.086 | 2.95 |
| Timestral 5M, 1 h, residuals | 0.26 | 0.05 | 0.021 | 0.071 | 0.91 |
| Timestral 5M, 5 min, residuals | 0.17 | 0.02 | 0.029 | 0.179 | 1.33 |

(n/m: not measured on a comparable machine. `Mean (all)` averages the 20 kind-magnitude cells with equal weight; per
scenario the values are slightly higher.) The PCA and Chronos-Bolt rows come from `results/change/baselines/`. **The test
false-alarm rate matters as much as the detection**: the 5-min, 1-min and native residual detectors of the models raise
0.18 to 0.64 false alarms per channel-day on the test hosts, and the 1-min climatology 0.99, against a target of 0.033.

Paired bootstrap over hosts (95 % CI at the fitted operating points; the calibration uncertainty is not included),
difference against the PCA with a 26-day bank:

| Detector | Large, steady | All 620 scenarios |
|---|---|---|
| 28M-1h, 1 day ahead | +0.02 to +0.16 | -0.20 to -0.05 |
| 5M-1h, 7 days ahead | -0.09 to +0.10 | -0.21 to -0.05 |
| 5M-5min, embeddings | -0.21 to +0.05 | -0.21 to -0.05 |
| `ref-1min` | -0.12 to +0.05 | -0.11 to +0.08 |

What the results say:
1. **No detector of the main run reaches 80 % detection within 7 days at any magnitude of any change type at FA
   1/30 d**: the minimum-detectable-magnitude table is empty.
2. **Level and ramp are detectable; amplitude, period, phase and variance much less.** At the largest magnitude on steady
   hosts the PCA reaches 0.37-0.45 and `ref-1min` 0.35 (shape) and 0.66 (variance); the Timestral embeddings reach 0.17
   and 0.24, and the lagged forecasts 0.06-0.11 and 0.03-0.38.
3. **Timestral is competitive on large level and ramp changes, in two variants**: the forecast made 1 or 7 days ahead, and
   the embedding drift. The best lagged forecast is slightly above the 26-day PCA there and level with the 7-day PCA (0.79), at
   a lower false-alarm rate than the latter. Over all changes, every Timestral detector is worse than the PCA.
   - Residuals of a rolling forecast fail because the forecaster absorbs the change. In the 40 hosts with a +2 sigma level
     change, the forecast median follows the new level by days 3-7 (median per host 100 % for Timestral 5M, 28M and 5M
     with context 512, 106 % for Chronos-Bolt). The residual only sees the change during that adaptation.
   - The lagged forecasts are slow on the real anomalies, where the embeddings are clearly better (§7.5).
4. **Size does not help.** 28M lagged forecasts (0.81-0.83) are level with 5M (0.74-0.81), and 28M embeddings (0.50) are below 5M
   (0.67). 123M (0.31) and 209M (0.47) embeddings are below 5M too (§7.9).
5. **Resolution.** For embeddings, 5 min (0.67) is better than native (0.62), 1 h (0.59) and 1 min (0.59).
   Context 512 halves the cost for the same detection (0.66 at 0.62 CPU s per channel-day).

### 7.4 Prognostics (ramps, 1-h resolution)
Time to cross the reference limit predicted from the lagged forecasts of Timestral, against a Theil-Sen line over
the last 3 days. Median absolute error of the crossing time (h):

| Ramp magnitude (sigma) | Ramps that cross | n compared | 5M-1h-lag | Theil-Sen 3 d | n compared | 28M-1h-lag | Theil-Sen 3 d |
|---|---|---|---|---|---|---|---|
| 0.25 | 15 | 6 | 15.0 | 20.2 | 8 | 9.5 | 14.1 |
| 0.5 | 27 | 10 | 7.0 | 8.9 | 10 | 7.5 | 8.9 |
| 1 | 29 | 10 | 3.0 | 8.4 | 10 | 2.5 | 8.4 |
| 2 | 30 | 2 | 1.8 | 14.1 | 3 | 8.5 | 14.6 |

Each comparison uses only the ramps where both methods predict a crossing. **The model gives a crossing time for only 2-10 of the
15-30 ramps per magnitude** (Theil-Sen for 6-25), so an earlier version of this table, which compared different sets of
ramps, overstated the advantage. The clearest case is 1 sigma: about 3 h against 8 h, with 5M better in 8 of 10 ramps. The
α-λ accuracy is low for both (0-0.14 for Timestral, 0-0.24 for Theil-Sen). **There is no run-to-failure data in ESA-ADB, so
remaining useful life is not validated**: this measures how well a forecast continues an injected ramp.

### 7.5 Real slow anomalies (id_633: 10 channels, id_635: 16)
Delay from the labelled start at FA 1/30 d (channels detected / within 24 h):

| Detector | id_633 | id_635 |
|---|---|---|
| Timestral 5M, native, embeddings | 4 / 3 | 16 / 16 (median 9 h) |
| Timestral 5M, 1 min, embeddings | 4 / 1 | 16 / 16 (median 11 h) |
| Timestral 5M, 5 min, embeddings | 3 / 2 | 14 / 14 (median 16 h) |
| Climatology 1 h | 4 / 1 | 13 / 0 (median 60 h) |
| Classical CUSUM, 1 h | 4 / 0 | 14 / 14 (median 1.9 h) |
| Timestral 5M, 1 h, residuals | 3 / 3 | 16 / 0 (median 26 h) |
| Timestral 5M, 1 h, forecast 1 day ahead | 2 / 2 | 12 / 1 (median 56 h) |
| Timestral 5M, 1 h, forecast 7 days ahead | 3 / 1 | 0 / 0 |
| Timestral 28M, 1 h, forecast 1 day ahead | 2 / 2 | 15 / 2 (median 51 h) |

Two cases only. The first alarm of id_635 appears at 25.5 h for several residual detectors of different size and
resolution, which points to a common event in the data and not to the model. The classical CUSUM is the fastest on
id_635, and Timestral's embeddings detect 14-16 of the 16 channels within a day. The lagged forecasts, the best variant on injected
changes, are slow or blind here. The cases do not separate Timestral from the baselines.

### 7.6 Cost
Costs of the whole E4 runs. §3.1 compares every method on the same footing.

Measured on the laptop (i5-8350U, 4 cores), whole run of 66 hosts (7 112 channel-days):

| Configuration | CPU s / channel-day | Peak RSS |
|---|---|---|
| Climatology (any resolution) | 0.01-0.02 | 0.2 GB |
| 5M, 1 h, context 512 | 0.27 | 0.6 GB |
| 5M, 5 min, context 512 | 0.62 | 0.6 GB |
| 5M, 5 min | 1.33 | 0.5 GB |
| 5M, 1 min | 1.56 | 0.5 GB |
| 28M, 5 min | 4.87 | 0.6 GB |
| 28M, 1 h | 2.95 | 0.7 GB |

A second machine ran the last 28M lag configurations and the 123M/209M runs, with the CPU shared with other jobs; those
timings are not comparable and the cost table uses the laptop rows.

### 7.7 If Timestral is used for persistent changes
This is the best Timestral setup, not the overall recommendation: that is §7.15 (trend tests and a fixed PCA, without Timestral).

- **Detector:** per-channel CUSUM on the **embedding drift of Timestral 5M at 5 min, context 512**, calibrated per
  channel on its own nominal past (0.66 detection at FA test 0.021 for 0.62 CPU s per channel-day). The lagged 1-h forecast
  detects more injected level and ramp changes (0.74-0.83) but was slow on the two real cases. Do not use the residual of a
  rolling forecast for persistent changes.
- **Cadence:** one forecast origin per 48 five-minute bins (4 h, 6 per day). 1-h bins (origin every 6 h) are cheaper
  but detect less (0.59).
- **Context:** 512 five-minute bins (~43 h) for the same detection at half the cost; 2048 is not needed.
- **Embedding storage:** one vector of 194-386 floats per origin and channel (~1 to 9 KB per channel-day),
  enough for the lagged 7-day bank. Under 1 GB per year for the 47 target channels.
- **Alarm fusion: not tested here.** A model-free CUSUM or a PCA catches the cases the embedding misses (id_635 in
  the first hours); combining them is the obvious next step, but no fusion rule was evaluated.
- **Wandering channels** (sawtooth, quantised, counters) need their own treatment: none of the detectors tested
  handles them.
- **Not Timestral-specific advice:** a PCA fitted once on 26 days of nominal data detects as much at a lower cost,
  and more over all change types. For drifts over weeks, add a trend test on daily medians (§7.12). The advantage found for Timestral is the forecasting skill of §4.

### 7.8 Limitations
- 20 test hosts: the false-alarm rate is resolved to one alarm (1/140 channel-days), and the detection rates have
  wide intervals. 1/100 d is resolved only to about one alarm.
- One mission, synthetic injected changes on real windows, two real cases.
- Most hosts are sample-and-hold, which favours detectors that track the level and penalises the ones that need
  smooth variance.
- 11 of 40 synthetic hosts are not detectable by any detector tested.
- The `period` scenario adds a second oscillation more than it changes the host's own one: after a 10 % change, 19 of the 20
  periodic hosts keep at least 70 % of the nominal cycle, because the real cycle is weak and drifts in phase
  (`scripts/e4_sanity_period.py`). It is the same for every detector, but period detection should be read that way.
- The multichannel PCA with per-channel attribution (`results/change/mv/`) did not work as a detector because the
  nominal score drifts; as a diagnostic it ranks the injected channel first in 25 % of the scenarios (chance 2 %).
  See `docs/SOTA_PM.md` §6.

### 7.9 Larger embeddings (123M, 209M) at 5 min
Same protocol as the rest of §7.3: large level and ramp changes (2 sigma) on the 29 steady hosts, 7 days, FA target 1/30 d.

| Model | Embeddings | FA test | Residuals | FA test | CPU s / channel-day (shared machine) |
|---|---|---|---|---|---|
| 5M | 0.67 | 0.029 | 0.17 | 0.179 | 1.3 (laptop) |
| 28M | 0.50 | 0.007 | 0.10 | 0.179 | 4.9 (laptop) |
| 123M | 0.31 | 0.021 | 0.09 | 0.193 | 5.9 |
| 209M | 0.47 | 0.014 | 0.09 | 0.186 | 9.2 |

- **No larger model beats 5M**, and the residual detectors stay at 0.09-0.17 at every size with a test false-alarm rate of
  about 0.19 against a target of 0.033. The CPU cost rises 4-7x for 123M and 209M.
- The embedding result is not monotonic (123M is below 209M and 28M). With 29 steady hosts and 20 test hosts the differences between
  28M, 123M and 209M are within noise; the robust statement is that none of them reaches 5M.
- The CPU figures of 123M and 209M were measured on a second machine shared with other jobs, so they are not comparable with the laptop rows.
- Reproducibility note: the first 209M run produced NaN forecasts because the local weights file did not match the published
  sha256; after re-downloading it (hash verified) the model works. One 209M forecast file also failed its zip CRC when scoring and was
  regenerated. Check the weights against the Hugging Face revision pinned in `tsbench.models`, and read every forecast file fully before scoring.

### 7.10 Dynamic mode decomposition (DMD) across time windows
Dynamic mode decomposition fits the delay-embedded series as a sum of modes, each with a frequency and a decay rate. Exact DMD is
biased by noise, so `src/tsbench/dmd.py` uses a total least-squares start, optimized DMD with no growing modes (the variant that
works in arXiv 2404.12396) and bagging, all from PyDMD's BOP-DMD. Script: `scripts/bench_change_dmd.py`; all 156 configurations are in
`results/change/dmd/tables.md`. The configuration of each family is chosen on the calibration hosts. FA target 1/30 d; columns as in
§7.3, `shape` is amplitude, period and phase.

| Detector | Large | Shape | Variance | Mean (all) | Mean (test hosts) | FA test |
|---|---|---|---|---|---|---|
| DMD fitted once, 1 h (48 h delays, 26 d training, 24 h ahead) | 0.81 | 0.26 | 0.28 | 0.26 | 0.25 | 0.036 |
| DMD fitted once, 5 min (1 h delays, 60 d training, 5 min ahead) | 0.66 | 0.39 | 0.79 | 0.34 | 0.35 | 0.071 |
| DMD refitted daily, 1 h (last 14 d, 24 h ahead) | 0.72 | 0.19 | 0.24 | 0.23 | 0.23 | 0.043 |
| DMD of the 47 channels, 1 h | 0.47 | 0.09 | 0.10 | 0.14 | 0.11 | 0.029 |
| Amplitude and frequency of the main oscillation | 0.57 | 0.13 | 0.03 | 0.15 | 0.13 | 0.036 |
| PCA, fixed bank 26 d, 1 h | 0.74 | 0.37 | 0.38 | 0.33 | 0.37 | 0.043 |
| PCA, fixed bank 7 d, 1 h | 0.79 | 0.41 | 0.45 | 0.38 | 0.44 | 0.079 |

- **Most of the gap with the PCA comes from the score, not from DMD** (correction of 2026-12-23). The PCA scores the 24 values of the window together; these DMD detectors score only the error of
  the newest one. With both scores for both models (same hosts and rules, 1 h, mean over all changes; `scripts/bench_change_dmd_pca.py`, `results/change/dmd_pca/tables.md`):

  | Model | Newest value only | Whole 24-h window |
  |---|---|---|
  | PCA, 5 components | 0.19 | **0.33** |
  | DMD, up to 20 modes, 24 h ahead or subspace | 0.22 | **0.31** |
  | DMD, up to 5 modes, 24 h ahead or subspace | 0.25 | **0.30** |

  - With the whole window no difference is shown between DMD and PCA (-0.01, 95 % CI -0.04 to +0.02). With the newest value only, the PCA falls by 0.11 (CI 0.06 to 0.18).
  - The implementation shows no fault: 24 h ahead DMD detects as much as the best linear forecast from the same lags (-0.01, CI -0.04 to +0.03). Its forecasts are somewhat worse (median error +7 % 24 h
    ahead, +23 % 1 h ahead), as expected from a few oscillations that can only persist or decay.
  - Forecasting the whole window 24 h ahead reaches 0.32 (0.39 on the test hosts, against 0.37 for the PCA) but with twice the false alarms (0.09 against 0.04), so it proves no gain.
  - This was done after seeing the results, at 1 h only. The advice does not change: DMD ties with the PCA at best, and is slower and more complex.
- **As first tested, DMD does not beat the fixed PCA.** At 1 h it is clearly below PCA 26 d on the test hosts (-0.11, 95 % CI -0.19 to -0.02); at 5 min no
  difference is shown (-0.05, CI -0.15 to +0.06). The 5 min version does beat the short AR (+0.12, CI +0.03 to +0.20).
- **The window matters less than its noise.** Averaged over the configurations fitted once, forecasts a day or more ahead and the free run detect
  0.77-0.84 of the large changes, against 0.65-0.73 for one step or 1 h ahead. 26 training days are slightly better than 7 or 60.
- **An earlier hint was not confirmed.** With a first implementation in numpy the 5 min free run (24 h delays, 26 d training) looked level with
  PCA; with PyDMD it scores 0.24 and is 0.11 below (CI -0.25 to 0.00). Over the 156 configurations both implementations agree on average (+0.006), but
  a single one moves by 0.05 (standard deviation): choosing the best window out of so many is mostly luck.
- **Noise correction helps at 1 h only.** Same windows, robust against exact DMD: mean 0.23 against 0.20 at 1 h, 0.24 against 0.24 at 5 min
  (no significance test).
- **Multichannel DMD and mode tracking do not work here.** The 47 channels share at most 20 modes, which describe a change in one channel
  poorly; and the oscillations are weak and unstable, so their amplitude and frequency vary a lot in nominal data.
- **Real cases:** DMD flags at most 8 of 10 `id_633` channels and 2 of 16 `id_635` channels within a day, depending on the window.

### 7.11 Which detector gives the operator the most context?
Every change caught at 1 false alarm / 30 d (1 411 alarms, 40 synthetic hosts) was replayed with data up to the alarm only. Script:
`scripts/explain_change.py`; full tables: `results/change/explain/tables.md`. "Own" is what the detector says by itself (the CUSUM branch
that fired, or the signed deviations from the PCA bank); "card" is a context card that works with any detector: level, short-term noise,
cycle amplitude and cycle timing of the last 24 h against the nominal days. Both must name the change as up, down or shape.

| Detector (1 h) | Caught | Own, all | Own, level and ramp | Card, all | Card, level and ramp | Onset dated within 24 h |
|---|---|---|---|---|---|---|
| PCA, fixed bank 26 d | 214 | **0.82** | **0.81** | 0.85 | 0.97 | 0.56 |
| PCA, fixed bank 7 d | 246 | 0.72 | 0.69 | 0.80 | 0.97 | 0.50 |
| Local-level Kalman (q/r 1e-2) | 95 | 0.74 | 0.57 | 0.87 | 0.93 | 0.57 |
| Plain CUSUM (`ref-1h`) | 164 | 0.34 | 0.13 | 0.87 | 0.99 | 0.72 |
| DMD (48 h delays, 7 d, 6 h ahead) | 150 | 0.25 | 0.02 | 0.85 | 0.99 | 0.93 |
| Short AR | 119 | 0.21 | 0.18 | 0.94 | 1.00 | 0.73 |
| Climatology | 120 | 0.16 | 0.11 | 0.95 | 1.00 | 0.79 |
| Timestral 28M residual | 60 | 0.42 | 0.00 | 0.78 | 0.86 | 0.62 |
| Timestral 5M embeddings | 89 | none | none | 0.97 | 0.98 | 0.44 |

- **The fixed PCA explains itself best**, and it also detects the most. It shows expected against observed values hour by hour.
- **The residual detectors are not opaque, but their alarm is misleading:** the branch on squared residuals usually fires first, so a drift
  is announced as "more spread". The sign has to be read from the residuals or from the card.
- **The card gives the direction of a drift for any detector** (0.97 with PCA 26 d on level changes and ramps). The detector can therefore be
  chosen by its detection, and the context added afterwards.
- **The card does not identify cycle changes:** at most 24 % of the amplitude, period and phase alarms get the right kind, and half of them
  are called a level change. Variance changes are named correctly in 27 % (x1.25) to 83 % (x2) of the cases.
- **"Since when" is approximate:** half of the PCA 26 d alarms date the onset within a day.
- Embeddings, matrix profile, half-space trees and LODA only give a score.
- Limits: only true detections were examined, not false alarms; the detectors catch different changes, so small differences between
  rows mean little; the rules are simple and were not tuned; no operator has evaluated the usefulness.

### 7.12 Drifts that take weeks
The tests above watch 7 days. Here ramps of 0.02, 0.05 and 0.1 sigma/day, in both directions, are watched for 60 days: 141 windows of real
telemetry (up to 3 for each of the 47 channels), 846 ramps, 1-h means. Channels are split into calibration (24) and test (23). A ramp counts as
detected only if its null twin (same data, no ramp) never alarms in the 60 days. Script: `scripts/bench_change_slow.py`; tables:
`results/change/slow/tables.md`. Target 1 false alarm / 100 d per channel:

| Detector | Test channels | All | 0.02 | 0.05 | 0.1 sigma/day | Median day at 0.05 | FA / 30 d, test | Muted channels |
|---|---|---|---|---|---|---|---|---|
| **Mann-Kendall trend on 28 daily medians** | **0.28** | **0.30** | 0.24 | 0.32 | 0.35 | 23 | 0.11 | 0 |
| Fixed hourly profile, 26 d | 0.17 | 0.25 | 0.12 | 0.29 | 0.33 | 37 | 0.16 | 0.03 |
| AR with daily lags, fixed, 26 d | 0.17 | 0.22 | 0.10 | 0.26 | 0.32 | 37 | 0.29 | 0.03 |
| DMD free run, 1 h, 26 d | 0.14 | 0.21 | 0.10 | 0.25 | 0.29 | 35 | 0.18 | 0.03 |
| CUSUM, 7-day reference lagged 28 d | 0.12 | 0.20 | 0.10 | 0.22 | 0.28 | 28 | 0.21 | 0.08 |
| PCA, fixed bank 26 d | 0.06 | 0.15 | 0.07 | 0.16 | 0.21 | 36 | 0.28 | 0.25 |
| Plain CUSUM, 7-day rolling reference | 0.02 | 0.07 | 0.03 | 0.05 | 0.12 | 42 | 0.28 | 0.01 |
| PCA refitted weekly | 0.01 | 0.03 | 0.01 | 0.02 | 0.05 | 43 | 0.41 | 0.26 |

- **A plain trend test is the best detector of slow drifts:** +0.22 over the fixed PCA on the test channels (95 % CI +0.10 to +0.36).
  With the stricter split of §7.18 it still beats the PCA (+0.13, CI +0.05 to +0.26), but its lead over the fixed profile is not significant (+0.05, CI -0.01 to +0.12), and
  its false alarms are 0.26 per 30 days, not the 0.11 of this table.
- **The fixed PCA, the best detector over 7 days, is poor here.** It leaves 25 % of the channels without a usable threshold, and its score
  grows with the square of the deviation, which probably hides small shifts.
- **References that follow the signal absorb the drift:** the weekly PCA and the plain CUSUM detect 0.03-0.07.
- **The limit is the telemetry itself.** In 54 % of the windows the channel had already moved more than 3 sigma before the ramp. On the
  other 65 windows the trend test detects 0.62 (0.69 on test channels); this split was made after seeing the results.
- The trend test hardly speeds up with the slope (day 23-24 in all three cases), since it uses ranks and a 28-day window. It should complement a
  detector of faster changes, not replace it. A natural seasonal trend also triggers it: 26 % of the nominal windows alarm in 60 days.
- Timestral was tested later, up to 60 days ahead (§7.19): it reaches the trend test and does not beat it.

#### Reference from the other channels
Each channel is predicted from the other 46 at the same hour (fitted once on the same 26 days) and the difference is watched, so that a shared
movement cancels. `Top 5` is the median of the five most correlated channels; `auto` keeps, per channel, whichever of the raw series, a ridge
regression on all channels and `top 5` moves least in the nominal calibration days. `Auto` with the trend test was the comparison chosen beforehand.
Target 1 / 100 d:

| Detector | Test channels | All | 0.02 | 0.05 | 0.1 sigma/day | Median day at 0.05 | FA / 30 d, test | Nominal windows that alarm |
|---|---|---|---|---|---|---|---|---|
| Trend test, raw series (above) | 0.28 | 0.30 | 0.24 | 0.32 | 0.35 | 23 | 0.11 | 0.26 |
| Auto + trend test | 0.33 | 0.38 | 0.35 | 0.39 | 0.41 | 15 | 0.28 | 0.33 |
| Top 5 + trend test | 0.36 | 0.36 | 0.33 | 0.36 | 0.39 | 20 | 0.27 | 0.37 |
| Top 5 + fixed profile | 0.30 | 0.39 | 0.33 | 0.40 | 0.43 | 16 | 0.08 | 0.11 |
| Top 5 without near-copies + trend test | 0.22 | 0.23 | 0.19 | 0.25 | 0.26 | 29 | 0.13 | 0.26 |
| Top 5 without near-copies + fixed profile | 0.21 | 0.26 | 0.17 | 0.28 | 0.34 | 29 | 0.07 | 0.11 |

- **The planned comparison is not conclusive:** `auto` with the trend test gains 0.05 on the test channels (95 % CI -0.05 to +0.14), with more
  false alarms.
- **The apparent gain comes from near-copies of the channel.** In 55 % of the windows the best peer has |r| > 0.99, and the ramp is injected only in
  the watched channel. Leaving out peers with |r| > 0.95, the gain disappears: against the raw trend test, -0.07 (CI -0.17 to +0.02) with the fixed
  profile and -0.06 (CI -0.12 to -0.02) with the trend test.
- **So this reference finds a faulty sensor among redundant ones, not physical degradation**, which would probably move the near-copies as well.
- The difference moves less than the raw channel in 76 % of the windows (median ratio 0.50), but 42 % of the windows still move more than 3 sigma
  with the best option: a good part of the wander is not shared.
- It assumes that only one channel degrades. A fault that also moves its peers would partly cancel, so both the raw and the peer view should be kept.

#### ATHMoS-like monitor and trends of other daily descriptors
Same 141 windows, with a second kind of slow change: the deviations from the mean grow 1, 2 or 4 % per day (cycle and noise get larger).
`src/tsbench/athmos.py` follows the published descriptions of DLR's ATHMoS; it is our version, not their system. Script:
`scripts/bench_change_athmos.py`; tables: `results/change/athmos/tables.md`. The 113 windows with a year of history, target 1 / 100 d:

| Detector | Level ramps, test | Growing deviations, test | FA / 30 d, test |
|---|---|---|---|
| Trend of daily medians (hourly data, as above) | **0.30** | 0.13 | 0.10 |
| Trend of the daily minute-scale noise | 0.00 | **0.65** | 0.18 |
| Trend of the daily amplitude | 0.07 | 0.46 | 0.37 |
| Any of level, noise and amplitude | 0.29 | 0.39 | 0.19 |
| Fixed hourly profile, 26 d | 0.17 | 0.15 | 0.13 |
| PCA, fixed bank 26 d | 0.06 | 0.08 | 0.01 |
| ATHMoS-like, yearly model refitted weekly | 0.03 | 0.18 | 0.13 |
| ATHMoS-like, 30-day model refitted daily | 0.00 | 0.04 | 0.31 |

- **The ATHMoS-like monitor is not recommended for slow drifts:** 0.27 below the trend test on level ramps (95 % CI 0.14 to 0.43). It was designed
  to find new behaviour, not changes of weeks.
- **The noise trend covers what the level trend cannot see.** Its 0.65 is optimistic: the injected change makes exactly the watched quantity grow.
- The 30-day model detects fewer growing deviations than the yearly one, which fits the idea that it learns the degradation. The level ramps cannot tell,
  because both models miss them.

#### History, model age, refitting and windows
122 windows with 270 days of earlier data. Script: `scripts/bench_change_deploy.py`; tables: `results/change/deploy/tables.md`. Test channels, target
1 / 30 d (profile fitted once on 26 days: 0.14 detected, 0.67 FA / 30 d):

| Choice | Detected | FA / 30 d |
|---|---|---|
| Profile fitted on 7 / 60 / 120 / 180 days | 0.14 / 0.15 / 0.17 / 0.17 | 1.14 / 0.45 / 0.35 / 0.37 |
| Profile already 30 / 90 / 180 days old | 0.15 / 0.17 / 0.20 | 0.62 / 0.45 / 0.64 |
| Refitted weekly on the latest 26 days | **0.05** | 0.53 |
| Refitted weekly, latest 30 / 60 days left out | 0.15 / 0.15 | 0.50 / 0.20 |
| Refitted every 28 days, no gap / 30 / 60 days left out | 0.12 / 0.13 / 0.18 | 0.34 / 0.25 / 0.80 |
| Trend window of 14 / 21 / 28 / 42 / 56 days | 0.23 / 0.27 / 0.26 / 0.20 / 0.16 | 0.26 / 0.27 / 0.27 / 0.39 / 0.56 |
| Trend 28 d, threshold set on 14 / 30 / 60 silent days | 0.26 / 0.26 / 0.26 | 0.52 / 0.60 / 0.27 |

- **Refitting often on the latest data loses the drift** (-0.09, 95 % CI -0.17 to -0.02). Leaving out the latest 30-60 days avoids the loss. Measured on
  the profile only; the weekly PCA above fails in the same way, but a PCA with a gap is tested in §7.19.
- No loss was seen with a profile 180 days old. Most other differences are within the error, so these are guidelines, not optimal values.

**Consequence for the design:** a fixed PCA for changes over days, and for drifts over weeks a trend test on daily medians. The difference from
redundant channels is only worth adding as a separate check of sensor faults. The combination itself was not evaluated.

### 7.13 Can the operator be told "this has already happened"?
Every event is compared only with earlier ones, on all 47 channels. Choices were made on 2000-2001; results are for 2002-2003. `src/tsbench/patterns.py`
implements the matchers of the DLR paper "Generic Approach for Pattern Detection in Time Series Data" (2021): DTW, APCA, Haar, GMM and HMM. Script: `scripts/bench_patterns.py`; tables:
`results/patterns/tables.md`. "Operator's case" uses 288 events that raised a Timestral-5M alarm (279 with an earlier alarm of the same class),
with no labelled limits or channels. Only labelled alarms count as reviewed. An alarm without a label is just not annotated in ESA-ADB: nobody may have looked at it.

| Method | Labelled events: top-1 / per class | Operator's case: top-1 / per class | Operator's case: top-3 / per class |
|---|---|---|---|
| Most common class (or three classes) so far | 0.67 / 0.05 | 0.69 / 0.07 | 0.86 / 0.20 |
| **Which channels move, and how much** | 0.77 / 0.32 | 0.78 / 0.47 | 0.88 / 0.70 |
| DTW | 0.80 / 0.35 | 0.79 / 0.51 | 0.89 / 0.61 |
| DTW + APCA | 0.78 / 0.35 | 0.81 / 0.52 | 0.89 / 0.58 |
| DTW + APCA + GMM (paper) | 0.76 / 0.30 | not run (cost) | |
| Timestral-5M embedding | 0.78 / 0.42 | not run | |

- **The answer is no: only "the most similar case is...".** No similarity threshold gave 90 % correct claims on the alarms of 2000-2001, so no
  method would ever claim a repetition. On labelled events the paper's ensemble does claim, in 7 % of the cases, and is right in 86 %.
- **Shape matching does not beat a plain comparison of which channels move:** DTW + APCA gains 0.04 in top-1 (95 % CI -0.01 to +0.09) and 0.05 per class
  (CI -0.14 to +0.24). The cards therefore use the plain comparison, which is much cheaper.
- **The overall top-3 says little:** the right class is among the three most similar alarms in 0.88 of the cases, but always naming the three most common classes already gives 0.86.
  Of the 279 queries, 191 are of one class.
- **The value shows per class:** 0.70 against 0.20, so it helps with the uncommon events. That average is fragile: 9 of its 15 classes have four queries or fewer.
- **Do not silence alarms because they resemble nominal ones.** Silencing every alarm whose best match is a nominal event would remove 35 % of them, but
  would hide completely 6 of the 15 anomalies that raise an alarm in 2000-2003 (9 of 15 with DTW).
- **Slow drifts:** the earlier drift planted in the same channel is found first in 27-49 % of the cases (DTW, APCA, Euclidean and Haar; chance 7 %), but the
  score hardly tells whether there was one (AUROC 0.56-0.69).
- Limits: only 2 anomalies raise an alarm in the test years, so this measures rare nominal events, not faults.

**What we conclude about pattern matching:** it is a way to look up precedents, not a diagnosis.
1. The similarity is real, but one class dominates the data: always naming it is already right 69 % of the time.
2. The shape of the curve adds little to knowing which channels react and how much.
3. Of the matchers in the paper DTW is the best; GMM (0.36) and HMM (0.20) are poor on their own, and adding GMM lowers the result.
4. Similar is not the same: events of different classes can have almost identical curves, so no threshold supports a claim.
5. It does not recognise faults: in 13 of the 15 anomalies none of the three most similar alarms is an anomaly. There are few and they hardly repeat.
6. A slow ramp looks like any other ramp, so it helps little with drifts.

Use it to show the three most similar cases with their dates, never to silence an alarm or rule out a fault. It would gain value with an archive of reviewed incidents.

### 7.14 What else helps to find the cause
- **Unusual telecommands just before.** A command is unusual if it ran at that time of day on at most one of the previous 28 days
  (`src/tsbench/commands.py`). In the 5 minutes before the alarm there is one in 36 % of the rare nominal events, against 8 % in quiet moments at the
  same time of day; in anomalies 7 % against 7 % (only 15), in unlabelled alarms 13 % against 11 %. It suggests a commanded operation; it is not proof. The
  15-minute window is much noisier. Adding telecommands to the similarity gave no clear gain.
- **Which channel to look at first.** The channel with the largest jump from the previous 6 h is a labelled one in 98 % of the alarms. The test is easy: always
  naming the channels most often labelled gives 96 %. Per class, the average precision is 0.86 against 0.77.
- **Operator card.** `scripts/operator_card.py` puts it together: channels to look at, slow drift under way, unusual telecommands, the three most similar past
  alarms with the outcome of their review, and a reading that admits "no known explanation". Random examples, hits and misses:
  `results/patterns/cards.md` and `results/patterns/figures/cards.png`. No operator has assessed it.
- **The card must not reassure.** For the first alarm of the 15 anomalies, the most similar past alarm has no annotation in 7, is a nominal event in 7 and an anomaly
  in only 1. The card therefore says that similarity does not rule out a fault whenever none of the similar cases is an anomaly.
- **From symptom to failure mode** the failure-mode table (FMECA) of the spacecraft is needed, and ESA-ADB does not include it (`docs/SOTA_PM.md` §13).

### 7.15 Proposal for production
**Tested as a whole in §7.16: it does not work unattended.** Only the two trend tests are worth keeping running, as a watch list. This table collects what each piece
showed on its own.

| Decision | Proposal | Basis |
|---|---|---|
| Slow drifts | Trend tests on 21-28 daily values: one on the level, one on the noise, each with its own threshold | measured: 0.53 alarms / 30 d per channel together (§7.16) |
| Changes over days | PCA fitted once on 26 days | §7.3 |
| Data to start | About 3 months: 28 days of window and 60 to set the threshold | measured |
| Better | 4-6 months for the profile; one year to cover the seasons | fewer false alarms, measured; ATHMoS practice |
| Refit | Not needed for 6 months (profile). If refitted, leave out the latest 30-60 days | measured on the profile |
| After a repair or configuration change | Refit once it is verified, never because of a drift alarm | literature, `docs/SOTA_PM.md` §14 |
| Each alarm | Operator card, never automatic silencing | §7.13-7.14 |

**What the validation does not show:** the drifts are injected and Mission 2 has no documented wear failure; there is one spacecraft with 23 test channels, which
have been looked at many times. Before trusting it, freeze the method and run it once on Mission 1, and then on data with real faults such as CARE to Compare. Mission 1
suits this use better than Mission 2, according to the ESA-ADB paper: 118 anomalies against 31, 14 years, an 11-day event with "very slow changes" (`id_155`) and a severe concept drift in the last
18 months of three channel groups.

### 7.16 The whole system, unattended, over the whole mission
The proposal of §7.15 was built as one system (`src/tsbench/monitor.py`) and run day by day over the 47 channels and 3.5 years, with no labels, no tuning and
no reset (`scripts/run_monitor.py`; tables: `results/monitor/tables.md`; example cards: `results/monitor/cards.md`). Each channel learns for 88 days
and then runs alone. The margins are those of §7.12, fixed before this test but on windows of the same mission and dates, so this is not an independent test (§7.18). The fast detector is a PCA fitted once, plus a second one refitted weekly without the
latest 60 days and without the days under alarm; a profile by hour replaces the PCA where it finds no threshold. Alarms are grouped into incidents: two
channels within a day, or the same channel on several days or with two kinds of detector. The drifts of §7.12 were injected in the running system.

| | Trends only | + fixed PCA | + refitted PCA | All (as proposed) |
|---|---|---|---|---|
| Alarms / 30 d per channel, test | **0.50** | 1.34 | 1.99 | 2.82 |
| Incidents / 30 d, whole spacecraft | **5.3** | 6.0 | 5.9 | 6.1 |
| Share of time with an open incident | 0.87 | 0.98 | 0.98 | 0.98 |
| Slow drifts that open an incident, test | 0.22 | 0.24 | 0.23 | 0.21 |
| Growing noise that opens an incident, test | **0.41** | 0.38 | 0.37 | 0.34 |
| Labelled anomalies with an incident (at random dates) | 0.24 (0.22) | 0.38 (0.24) | 0.31 (0.25) | 0.38 (0.25) |

- **The proposed system does not work unattended.** Some incident is open 98 % of the time, so an open incident says nothing.
- **The fast detectors add alarms and no slow drifts** (+0.02 at best, 95 % CI -0.04 to +0.07). Five channels give 71 % of their alarms, and in 17 of the 47
  channels neither the PCA nor the profile found a usable threshold in the first months.
- **The thresholds of the trend tests hold their false-alarm target** (0.29 and 0.24 alarms per 30 days and channel, for a target of 0.30), but not
  their sight: in 14 of the 47 channels the level threshold learned in the first months is higher than any 60-day drift can reach. The
  self-check, which adds a known drift to a copy of the data, finds 67 % of the channel-months blind; it is conservative (it starts from zero and
  asks for both directions), and tells when not to trust the silence.
- **Refitting with the latest 60 days left out does not fix it:** that version raises the most alarms (1.99 per 30 days and channel against 1.34 with the PCA fitted once).
- **It is no detector of sudden anomalies:** with the trends alone it does no better than incidents at random dates. With everything it does a little better
  (0.38 against 0.25, 29 anomalies); whether that difference is significant was not tested.
- **Even the trends alone are only a watch list:** about 5 incidents a month, and they miss 78 % of the drifts.
- Limits: the labelled anomalies are mostly short, not the target of this system. An injected change counts only if the same channel is silent in those 60 days without it.
  Changes longer than 60 days, where the fixed reference should matter most, were not injected.

**What we would run now:** the two trend tests, level and noise, with the monthly self-check, as a watch list that somebody reviews once a week, not as an
autonomous system. Leaving out the PCA was decided after seeing these results, so it has to be confirmed on other data.

**The underlying problem** is that the channels move by themselves in normal operation. The next step is to discount that movement (operating state, telecommands,
season) before adding any detector: develop it on Mission 2 and test it once on Mission 1.

### 7.17 Discounting the normal movement of each channel
Many channels wander by themselves, and that hides the drifts. Here the daily level was corrected, before the trend test, with what is known about the state of the
spacecraft: the 123 telecommands and the 53 channels that are not monitored. The primary variant (`context`) was fixed before seeing any result. The correction is linear,
is fitted once on the past, and works on 7-day changes, because two series that wander on their own look related. Script: `scripts/bench_change_context.py`; tables:
`results/change/context/tables.md`. All 141 windows, cross-fitted margins (§7.18), target 1 / 100 d:

| Correction | Slow drifts found | Against no correction (95 % CI) | FA / 30 d |
|---|---|---|---|
| None | 0.27 | | 0.28 |
| Telecommands | 0.30 | +0.03 (-0.02 to +0.08) | 0.27 |
| **Telecommands and auxiliary channels (primary)** | 0.32 | +0.04 (-0.04 to +0.10) | 0.32 |
| Mission plan: hours with an operation left out | 0.29 | +0.01 (-0.03 to +0.07) | 0.27 |
| Mission plan: linear effect of each kind of operation | 0.31 | +0.03 (0.00 to +0.10) | 0.27 |
| The same, with the drift also in the auxiliary channels of the subsystem | 0.32 | +0.05 (-0.03 to +0.10) | 0.32 |

- **Not conclusive.** The gain is small and compatible with zero. On the 109 windows with more history it reaches +0.08 (+0.01 to +0.13) at 1 / 30 d and +0.06 (-0.01 to +0.11) at
  1 / 100 d; one favourable result among several comparisons is not a confirmation.
- **The idea behind it is not confirmed either.** The context explains 27 % of the weekly changes (median), but the channels wander as much as before over the watched period (median
  ratio 1.0). What moves them for months is not in the commands or in the auxiliary channels, at least not linearly.
- **The mission plan does not solve it either** (added later, after reading the ESA-ADB paper): the channels move as much without the hours of the operations (median ratio 1.0).
- **Subtracting the same dates of the previous year does not help** (-0.02, CI -0.10 to +0.04) and makes the series move 1.4 times as much.
- Not tried: non-linear relations and orbital information (eclipses, distance to the Sun), which ESA-ADB does not give.

### 7.18 Audit of the validation
An external audit (2026-12-23) raised eight points. Each was checked against the code and the data. Script: `scripts/audit_checks.py`; tables: `results/change/audit.md`.

| Point | Verdict | What was done |
|---|---|---|
| E4 has seven channels in calibration and test | **True** for the 7-day experiment, not for the slow drifts | Comparison repeated with a stricter split (below) |
| E2 is case-control and overstates precision | True, and already stated in §6 | None needed: precision must be read in E3 |
| E3 reuses the mission that chose the configurations | **True**, and it was not stated | Stated in §6. Only another mission can fix it |
| Some thresholds see the test distribution indirectly | **True, and worse than reported:** 10 of the 23 test channels of the slow drifts have a near-copy (r above 0.95) in calibration, and the dates overlap. One scale of the telecommand mix also used all the queries | Stricter split; the scale now uses 2000-2001 only |
| The yearly E3 metric miscounts clipped alarms | **True:** alarms of other years stayed as empty alarms on the edges of the year | Fixed and recomputed; whole-mission figures and E2 do not change. At k=3, recall in 2001 falls from 0.41 to 0.30 (climatology) and from 0.46 to 0.33 (Timestral), because empty alarms at the year edge had counted as detections; yearly false alarms fall by 2-7 % |
| Top-3 is inflated by class imbalance | **True:** always naming the three most common classes gives 0.86, against 0.88 for our method | Per-class top-3 and that baseline added to §7.13 (0.70 against 0.20) |
| `none` is read as "reviewed, not an event" | **True** | Wording fixed in the code, the cards and the report |
| Dependencies missing in `uv.lock` | **True** | Added; no other version changed |

**Stricter split.** Channels are grouped with their near-copies (27 groups), and the margin that scores a group is fitted without it. Intervals are over groups.

| 7 days, all changes, target 1 / 30 d | Original test | Stricter split | Against the PCA (95 % CI) |
|---|---|---|---|
| PCA, fixed 26 d | 0.39 | 0.34 | |
| Plain CUSUM | 0.27 | 0.24 | -0.10 (-0.19 to 0.00) |
| Timestral 28M, 1 day ahead | 0.26 | 0.21 | -0.14 (-0.22 to 0.00) |
| Timestral 5M, embeddings at 5 min | 0.22 | 0.20 | -0.14 (-0.20 to -0.05) |

| 60 days, target 1 / 100 d | Original test | Stricter split | FA / 30 d, original | FA / 30 d, stricter |
|---|---|---|---|---|
| Mann-Kendall, level: slow drifts | 0.28 | 0.28 | 0.11 | 0.26 |
| Fixed profile: slow drifts | 0.17 | 0.23 | 0.16 | 0.26 |
| PCA, fixed 26 d: slow drifts | 0.06 | 0.15 | 0.28 | 0.33 |
| ATHMoS-like, 30 d: slow drifts | 0.01 | 0.02 | 0.38 | 0.31 |
| Mann-Kendall, noise: growing noise | 0.65 | 0.68 | 0.21 | 0.26 |

- **The main conclusions hold:** the PCA beats Timestral over a week, the trend test beats the PCA over weeks, and the noise trend is by far the best for growing noise.
- **Two statements were too strong and are corrected:** the lead of the trend test over the fixed profile is not significant, and its false-alarm rate is about 0.26, not 0.11.
- **What a better split cannot fix:** every experiment uses the same mission and overlapping dates, and many methods were compared on it. The method has to be frozen and
  tested once on Mission 1.

### 7.19 References of several ages: a Timestral ensemble, and whether a PCA ages
Same 141 windows, ramps and strict rule as §7.12, with the stricter split of §7.18, target 1 / 100 d. The primary variant and the decision rule were fixed before the results. Script:
`scripts/bench_change_ages.py`; tables: `results/change/ages/tables.md`.

**Part 1: Timestral 5M, four ages in one score.** Each daily median is compared with the forecasts issued 1, 7, 30 and 60 days before. Each residual is divided by the uncertainty that the model
gives at that horizon and clipped to +-5. The primary score is their mean, with one CUSUM and one threshold.

*Daily or hourly steps.* Chosen by forecast error on eight channels, without looking at detection. Sixty days are 60 daily steps, which the model gives in one pass, or 1440 hourly ones, over its
1024 per pass; 2048 hours of context are only 85 days, while daily steps can use up to 512. Hourly steps are better 1 and 7 days ahead and daily ones 30 and 60 days ahead; on average they tie (2.54 and 2.58
day-to-day changes) and daily steps cost 12 times less CPU. Daily was chosen.

| Detector | Drifts found | 0.02 | 0.05 | 0.1 sigma/day | FA / 30 d | Against Mann-Kendall (95 % CI) |
|---|---|---|---|---|---|---|
| **Mann-Kendall, 28 daily medians** | **0.28** | 0.23 | 0.29 | 0.31 | 0.26 | |
| **Ensemble, 1+7+30+60 d (primary)** | 0.25 | 0.18 | 0.27 | 0.30 | 0.28 | -0.03 (-0.10 to +0.05) |
| Same ensemble with `NaiveEmpirical` instead of Timestral | 0.25 | 0.16 | 0.28 | 0.32 | 0.28 | -0.02 (-0.09 to +0.06) |
| Exploratory: same ensemble, exactly the last value | 0.27 | 0.18 | 0.30 | 0.33 | 0.29 | 0.00 (-0.08 to +0.08) |
| Timestral, 1 d ahead | 0.16 | 0.10 | 0.17 | 0.22 | 0.25 | -0.11 (-0.21 to -0.02) |
| Timestral, 7 d ahead | 0.19 | 0.13 | 0.20 | 0.24 | 0.25 | -0.09 (-0.19 to 0.00) |
| Timestral, 30 d ahead | 0.26 | 0.18 | 0.27 | 0.33 | 0.32 | -0.02 (-0.10 to +0.05) |
| Timestral, 60 d ahead | 0.27 | 0.21 | 0.28 | 0.31 | 0.29 | -0.01 (-0.07 to +0.05) |
| Exploratory: age with the largest residual | 0.27 | 0.19 | 0.28 | 0.32 | 0.27 | -0.01 (-0.08 to +0.06) |
| Exploratory: old minus recent residuals | 0.26 | 0.20 | 0.26 | 0.30 | 0.28 | -0.02 (-0.09 to +0.05) |
| Exploratory: gap between the forecasts of 60 and 1 days before | 0.28 | 0.21 | 0.30 | 0.33 | 0.28 | 0.00 (-0.06 to +0.08) |
| Fixed hourly profile, 26 d | 0.23 | 0.11 | 0.27 | 0.31 | 0.26 | -0.05 (-0.12 to +0.01) |
| PCA, fixed 26 d | 0.15 | 0.07 | 0.15 | 0.22 | 0.33 | -0.13 (-0.26 to -0.05) |

- **The ensemble is discarded.** It does not beat Mann-Kendall, and no exploratory variant does.
- **The idea is right, the model is not what makes it work.** Old forecasts see slow drifts better than recent ones (0.27 at 60 days against 0.16 at 1 day), because a recent forecast has already learned the
  drift. But `NaiveEmpirical` (last value plus the quantiles of the past changes at each horizon, §2) gives the same ensemble (difference 0.00, CI -0.06 to +0.04), and exactly
  the last value with the same spread finds 0.27 (exploratory, added after an external audit)
- That agrees with the pilot: Timestral forecasts the daily level better than the last value 1 day ahead, and worse 7, 30 and 60 days ahead (median of eight channels).
- **Combining ages adds nothing** to the 60-day forecast alone.
- At the looser target of 1 / 30 d the ensemble finds 0.21 against 0.25, with 0.84 false alarms per 30 days against 0.39. There
  the `NaiveEmpirical` ensemble is slightly better than the Timestral one (0.26 against 0.21, difference 0.05, CI 0.00 to 0.11).
- All methods stop near 0.28. Methods this different reaching the same ceiling points again at the wander of the channels (§7.12), not at the detector.

| Cost, one thread | CPU ms per channel-day | 47 channels, one day | Peak RAM of the process |
|---|---|---|---|
| Mann-Kendall | 0.19 | 0.01 s | 255 MB |
| PCA, even if refitted every day | 3.1 | 0.14 s | 257 MB |
| Timestral 5M, four ages (one forecast a day) | 21 | 1.0 s | 494 MB |

**Part 2: does the model age, with a recent threshold?** 24-h windows, 26 days of data, fitted 1 to 24 months before the 61 days that set the threshold (so it is two months older when the drift starts). Only 61 of the 141 windows have
24 months of history; every row uses those same windows, from 45 channels in 27 groups.

| PCA | Drifts found (95 % CI) | FA / 30 d | Against the one just fitted (95 % CI) | FA / 30 d at the channel's own threshold (95 % CI) |
|---|---|---|---|---|
| Just fitted | 0.03 (0.00 to 0.08) | 0.61 | | 4.4 (2.1 to 8.2) |
| 1 month old | 0.08 (0.01 to 0.16) | 0.29 | +0.05 (-0.02 to +0.13) | 6.5 (2.9 to 13.3) |
| 3 months old | 0.02 (0.00 to 0.05) | 0.53 | -0.01 (-0.07 to +0.04) | 4.9 (1.6 to 11.8) |
| 6 months old | 0.05 (0.01 to 0.11) | 0.35 | +0.02 (0.00 to +0.05) | 3.2 (1.5 to 6.1) |
| 12 months old | 0.07 (0.01 to 0.12) | 0.61 | +0.04 (-0.02 to +0.09) | 3.5 (2.0 to 6.1) |
| 24 months old | 0.03 (0.01 to 0.06) | 0.95 | 0.00 (-0.04 to +0.03) | 2.8 (1.6 to 4.3) |
| First 26 days of the mission | 0.08 (0.02 to 0.14) | 0.37 | +0.05 (0.00 to +0.10) | 4.3 (2.2 to 8.4) |
| Refitted every 7 d, latest 60 d left out | 0.06 (0.00 to 0.13) | 0.29 | +0.03 (-0.03 to +0.08) | 9.3 (5.2 to 16.6) |
| Refitted every 28 d, latest 60 d left out | 0.06 (0.00 to 0.14) | 0.42 | +0.03 (-0.03 to +0.08) | 9.3 (4.5 to 18.5) |
| Mann-Kendall, same windows | **0.20** (0.08 to 0.34) | 0.24 | +0.17 (+0.07 to +0.29) | 0.4 (0.3 to 0.6) |

- **No ageing can be seen up to 24 months, but the test can barely show it:** a PCA just fitted already finds almost none of these drifts, so there is little to lose. This does not measure a useful life:
  the threshold is always recent, the false-alarm rate changes from row to row (0.29 to 0.95), and the 20-33 % of windows without a silent threshold count as misses in the detection and as silent in the common margin.
- **The one sign of ageing is not consistent.** With 12 months of history (109 windows) a PCA of 12 months finds 0.03 against 0.17 just fitted (-0.14, CI -0.28 to 0.00). One fitted at the start of the mission, at least
  as old in every window, finds 0.15; and at 1 / 30 d the loss disappears (0.15 against 0.14).
- **This is an old PCA with a recent threshold.** Every PCA here, however old, sets its threshold on the 61 days before the drift; part 3 also freezes the threshold. With the recent threshold alone (last column, added after seeing the other results), an old PCA does
  not raise more false alarms than a new one.
- **Refitting without the latest 60 days brings no gain,** and with the threshold of the channel alone it raises about twice as many alarms (the intervals overlap).
- In 20-33 % of the windows no threshold is silent. For slow drifts, a PCA of any age is worse than Mann-Kendall.
- Not measured: the ageing of the PCA on changes of a few days, where it is the best detector (§7.3).

**Part 3: and if nothing is touched again?** Added after an external audit. Model and threshold are both set 0 to 24 months before and left alone, without the common margin. False alarms are now the outcome. Same 61 windows;
differences use only the windows with a threshold on both dates. Mann-Kendall has no model, so only its threshold ages.

| Months since set up | PCA: windows with a threshold | PCA: FA / 30 d in them | Against just set up (95 % CI) | Mann-Kendall: FA / 30 d | Against just set up (95 % CI) |
|---|---|---|---|---|---|
| 0 | 43 of 61 | 4.4 | | 0.39 | |
| 1 | 41 | 7.7 | +2.1 (-0.5 to +6.2) | 0.43 | +0.04 (-0.09 to +0.21) |
| 3 | 45 | 4.7 | -1.6 (-5.3 to +0.7) | 0.30 | -0.09 (-0.28 to +0.13) |
| 6 | 40 | 9.1 | +5.9 (-3.1 to +12.7) | 1.07 | +0.67 (-0.07 to +2.09) |
| 12 | 50 | 10.0 | +3.0 (-4.1 to +9.6) | 0.48 | +0.08 (-0.23 to +0.64) |
| 24 | 44 | 1.9 | -2.3 (-6.8 to +0.1) | 0.39 | 0.00 (-0.18 to +0.27) |

- **The PCA is not usable from the first day, so it has no useful life to measure** on slow drifts: 3 to 4 false alarms per 30 days just set up and about 30 % of windows without a threshold.
- **No steady ageing appears,** but the intervals are so wide that a doubling of the false alarms cannot be ruled out. With 109 windows and 12 months the only clear difference is at 1 month (+1.8, CI +0.3 to +4.4), which later
  ages do not confirm.
- **The threshold of Mann-Kendall holds for 24 months** without a measurable change, neither in false alarms nor in drifts found (+0.04, CI -0.06 to +0.11).

## 8. Recommended workflow (if adopted)

1. **Ingest** at native sampling into one parquet file per channel (`scripts/ingest_native.py`).
   No grid is needed.
2. **Run a resident process** with the model loaded once (this avoids 10-25 s of start-up), 4 torch
   threads, and batches of 8 channels or windows.
3. **For each channel, every N samples.** N = 1024 (~4 h) for detection, the best and cheapest
   option in E2. N = 128 (~32 min) if the forecast itself is what you need.
   1. Take the last 2048 native samples (~8.5 h) as context. 8192 gains +0.03-0.05 of skill at
      ~3× the cost.
   2. Standardise each series with the median and standard deviation of its context, forecast,
      and de-standardise. This step is mandatory.
   3. For forecasting, set `symmetric_averaging=False`: half the cost for ≤ 0.01 of skill. For
      detection, keep it on, because turning it off costs ~0.04 of F0.5.
4. **On each incoming sample**, compute `exceed98`: the distance outside the 98 % interval, in
   interval widths.
5. **Online threshold per channel:** k × the 99.9th percentile of the channel's own scores over
   the last 12 h, excluding samples already alarmed, with 6 h of warm-up. k = 2-3 gives about
   0.4-0.6 FA/day per channel. Merge alarms closer than 30 min.
6. **No covariates and no multivariate mode.** They add nothing on this telemetry and multiply the
   cost (multivariate: 3-4.5× CPU, about 2× RAM, no significant detection gain; §5.1).

## 9. When Timestral does make sense, and next steps

- **Forecasting itself** is where it adds real value (−30 % CRPS): trend prediction, on-board
  resource planning, or filling telemetry gaps. Recommendation: 5M or 28M, context 2048-8192, no
  covariates.
- **As a second detector alongside the limit check**, not instead of it. At a fixed FA/day it
  catches some anomalies the climatology misses. In E3, the union adds 3 % recall for +0.12
  FA/day per channel. It is worth it only if alarms are triaged anyway.
- **Whatever the detector, telling anomalies from rare nominal events is the real bottleneck.**
  Over the mission, most alarms are real but nominal events. Masking planned events with a
  command or operations calendar, or a supervised second stage on top of the alarms, would raise
  precision far more than a better forecaster would.
- **Before ruling it out completely:**
  1. Repeat the evaluation on Missions 1 and 3, whose anomalies may be subtler. There, forecast
     precision could matter more.
  2. Try a combined score (for example, the maximum of both normalised scores) instead of the
     alarm union.
- **Do not use 123M or 209M** on CPU. They neither forecast nor detect better than 28M, and they
  cost 4-40× more.

**Limitations:**
- There are only 31 anomalies, hence the wide CIs.
- E1/E2 evaluate episodes. E3 removes that restriction, but its main view is still per channel;
  the system-level view merges the per-channel alarms. Neither is directly comparable to the
  ESA-ADB-anomaly-detection leaderboard, which uses multivariate detectors and its own
  subset-specific evaluation.
- In E3, the context padding and 6 h warm-up cover only up to 2000-01-02 16:08; the first
  anomaly starts on 2000-03-01, so none is excluded. The known-events view
  uses the rare-event labels, so it is an optimistic bound, not an unsupervised result.
- The 123M/209M latencies in the thread and horizon sweeps overlapped with the data ingest
  (`nice 19`). The idle re-measure was not possible, because an unrelated process was running, so
  those rows may be overestimated by 10-30 %.

## Reproducibility

See `README.md`. The seeds are fixed (origins, episodes, bootstrap). The forecasts of every
configuration are stored in `results/*/raw/` and `results/raw/full_mission/`, so scores,
thresholds and post-processing can be re-evaluated without re-running inference.

Known bias: the first-sweep latencies of 123M/209M were measured while the ingest ran in
parallel (with `nice 19`). `scripts/recheck_resources.sh` re-measures those points, but it must
run on an idle machine, and that was not possible in this session.
