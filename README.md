# Timestral benchmark on ESA-ADB Mission 2 (native sampling, CPU)

Benchmark of Mistral's **Timestral** time-series foundation models (5M, 28M, 123M and 209M
parameters) on real spacecraft telemetry from the [ESA Anomaly Detection Benchmark](https://zenodo.org/records/15237121),
Mission 2, at the **original sampling of the data** (no resampling grid, no interpolation).
It answers whether this model family is worth using for telemetry forecasting and forecast-residual
anomaly detection on a laptop CPU, and if so in which configuration.

Results, figures and the recommendation: [`REPORT.md`](REPORT.md). All numeric tables: `results/tables.md`
(E1/E2) and `results/full_mission/tables.md` (E3).

## Key findings

- **Forecasting: worth it.** CRPS 25-34 % lower than a naive baseline at every lead, well-calibrated
  intervals. Context matters more than size: 5M or 28M with 8192 steps (~34 h) is the sweet spot.
- **Anomaly detection: not as the main detector.** Online and unsupervised, Timestral ties with or
  loses to an adaptive limit check (climatology) that costs almost nothing, and raises more false alarms.
- **Bigger is not better.** 123M/209M detect no better than 5M/28M at 4-40x the CPU cost.
- **Covariates and multivariate mode add nothing** (covariates tested on forecasting, multivariate on
  both), at 3-7x the cost.
- **Subtle persistent changes (E4): competitive on large changes, not better overall.** The residual of a rolling forecast
  fails because the forecaster absorbs the change within days. Forecasts made 1-7 days ahead (0.74-0.83) and the embedding drift (0.67)
  are close to a PCA fitted once (0.74-0.79) on large level/ramp changes; over all changes the PCA detects more, almost for free.
  Nothing detects small changes reliably. A noise-robust DMD ties with that PCA at best, when both score the whole window (`REPORT.md` §7.10).
- **Drifts over weeks need another tool.** A Mann-Kendall trend test on daily medians detects twice as many slow ramps as the fixed PCA
  (0.30 against 0.15 in 60 days, `REPORT.md` §7.12); most are still missed, because many channels wander by themselves.
- **Past events help as a hint, not as a verdict.** The right class is among the three most similar past alarms in 0.70 of the cases per class (0.20 for the three most common classes), but no threshold
  supports "this has already happened" (`REPORT.md` §7.13). An unusual telecommand just before suggests a commanded operation (§7.14).
- **Cost:** Timestral 5M needs about 1000 to 10 000 times the CPU of a PCA, yet follows the 47 channels in 24 s per day of telemetry (`REPORT.md` §3.1).
- **The complete system does not run well unattended** (`REPORT.md` §7.16): some incident is open 98 % of the time. The trend tests alone give about 5 incidents a
  month and see 0.22 of the slow drifts.
- **Over the whole mission, the bottleneck is rare nominal events**, not the forecaster: with them
  counted as events, F0.5 is 0.54-0.66; for anomalies alone it is < 0.02.

## Setup

```bash
uv sync --extra dev                       # CPU-only torch, timestral from GitHub
scripts/download_mission.sh 2             # 4.1 GB from Zenodo, md5-verified, unzipped to data/raw/
.venv/bin/python scripts/ingest_native.py --mission 2   # ~12 min, peak 2.1 GB RAM
.venv/bin/python scripts/download_models.py             # 1.4 GB, pinned HF revisions, into models/hf
```

Model weights are cached in `models/hf` (`HF_HOME` is set by `tsbench/__init__.py`) at the revisions
pinned in `tsbench.models.MODEL_REVISIONS`; every benchmark then loads them offline. The `timestral`
package is pinned to a git commit in `uv.lock`. Mission data, model weights, the extracted benchmark
sets and the forecast caches are not tracked by git (see `.gitignore`); only code, metrics, tables
and figures are.

## Pipeline

```bash
.venv/bin/python scripts/bench_resources.py            # resource profile (fresh process per model, RSS watchdog)
.venv/bin/python scripts/bench_forecast.py build       # E1: 376 forecast origins (8 per target channel)
.venv/bin/python scripts/bench_anomaly.py build        # E2: 94 anomaly + 60 control channel-episodes
scripts/run_all.sh                                     # E1 + E2 runs and scoring, sequential, resumable
.venv/bin/python scripts/bench_anomaly.py run --only mv   # E2 multivariate ablation (~2.5 h), then `score`
.venv/bin/python scripts/run_full_mission.py run      # E3: whole mission, 47 channels (~6 h for 5M), resumable
.venv/bin/python scripts/run_full_mission.py score    # E3: online thresholds + metrics (~20 min)
.venv/bin/python scripts/run_full_mission.py report   # E3: results/full_mission/tables.md
.venv/bin/python scripts/make_report.py                # results/tables.md + results/figures/*.png
.venv/bin/python scripts/bench_change.py build      # E4: 66 hosts, 620 injected changes (needs data/; ~5 min)
.venv/bin/python scripts/bench_change.py run        # E4: forecasts, 16 configs (~11 h on a 4-core laptop), resumable
.venv/bin/python scripts/bench_change.py score      # E4: per-channel CUSUM calibration + alarms (~2.5 h, --workers 2)
.venv/bin/python scripts/bench_change.py report     # E4: results/change/tables.md + figures
.venv/bin/python -m pytest -q                          # metric / engine / change-detection unit tests
```

Every run caches its forecasts (`results/*/raw/`, `results/raw/full_mission/`), so scores, thresholds and post-processing can be
re-evaluated without inference. Only one model-heavy process runs at a time (15 GB laptop).
To move an unfinished E4 run to another machine, copy `results/change/` whole (forecast caches in `raw/`, ~3.8 GB):
`run` skips every host whose forecasts are current and writes each host atomically, so it can be stopped at any time.

## Reproducibility check

A clean copy holding only the git-tracked files was rebuilt from scratch on 2026-12-18:
- `uv sync`, the tests, and the pinned weight download all worked.
- The Mission 2 download passed its md5 check, and the unzipped files are byte-identical to the
  original.
- The processed parquet files (103) and the E1/E2 benchmark sets (4 files) came out identical.
- The baselines and Timestral-5M were rerun on E1, E2 and an E3 sample, and their forecasts are
  **bit-identical** to the cached ones. CPU inference is deterministic with the pinned versions.
- Re-scoring every cached forecast reproduced every E1/E2/E3 metric table exactly.

The only differences were the measured CPU-time columns of the rerun configurations, and the
cost-axis figure built from them.

**Second check, 2026-12-22.** All weights match the SHA-256 published on Hugging Face. Re-scoring the cached forecasts reproduced
E1, E2 and E3 exactly. Forecasts recomputed for eight E4 host files are bit-identical for the files produced on the same laptop, and
within 5e-4 standard deviations for the ones produced on a second machine. One corrupt E4 cache (Chronos-Bolt, `chb-5min/h050`,
readable but all NaN) was regenerated. Two bugs in the E4 change scoring were fixed and the affected detectors rescored
(see the correction note in `REPORT.md` section 7). A readable file is not necessarily a good one: check for NaN too.

The DMD study runs with `scripts/bench_change_dmd.py run` and then `report` (~4 h with 7 workers; PyDMD); `scripts/bench_change_dmd_pca.py run` and `report` (~3 min) compare it with the PCA under the same score. The context
given with each alarm is measured afterwards with `scripts/explain_change.py` (`REPORT.md` §7.11).
Slow drifts: `scripts/bench_change_slow.py build`, `run`, `peers` and `report` (~45 min).
ATHMoS-like monitor and trends of daily descriptors: `scripts/bench_change_athmos.py run` and `report` (several hours; needs `bench_patterns.py prepare`).
History, model age and refitting: `scripts/bench_change_deploy.py run` and `report` (~4 h with 1 worker, not resumable).
Pattern memory: `scripts/bench_patterns.py prepare`, `pairs`, `embed`, `scan`, `drifts`, `alarms` and `report` (several hours; `alarms` needs the E3 scores of
Timestral-5M). Example cards for the operator: `scripts/operator_card.py`.
Unattended monitor over the whole mission: `scripts/run_monitor.py prepare`, `run` and `report` (~6 min; needs the steps above).
Discounting the normal movement of each channel: `scripts/bench_change_context.py build`, `run` and `report` (~20 min).
Effect of the split between calibration and test: `scripts/audit_checks.py` (~1 min; `REPORT.md` §7.18).
Official ESA-ADB protocol and the mission plan: `scripts/bench_esa_adb.py alarms` (~15 min), `score` (~30 min), `plan` and `report` (`REPORT.md` §6.1).
References of several ages, Timestral ensemble and ageing PCA: `scripts/bench_change_ages.py pilot`, `timestral` (~25 min), `naive`, `pca`, `frozen`, `cost` and `report` (`REPORT.md` §7.19).
Time and memory of every method: `scripts/bench_profile.py run` (~10 min, on an idle machine; `REPORT.md` §3.1, `results/profile.md`).
The E4 baselines need extra packages that are not in the lock file (see `scripts/bench_change_baselines.py`).

## Layout

| Path | What |
|---|---|
| `src/tsbench/data.py` | ESA-ADB ingestion at native sampling (adapted from JSempereH/ESA-ADB-anomaly-detection) |
| `src/tsbench/models.py` | Timestral wrapper (input standardisation, knobs) + naive and climatology baselines |
| `src/tsbench/engine.py` | causal rolling-origin forecasting on native samples, gap handling |
| `src/tsbench/metrics.py` | forecast metrics, anomaly scores, time-weighted corrected event-wise F0.5, online threshold |
| `src/tsbench/profiling.py` | wall/CPU time and sampled peak RSS per code block |
| `src/tsbench/inject.py` | E4: host reference statistics and subtle-change generators (trend, level, variance, seasonal) |
| `src/tsbench/changepoint.py` | E4: CUSUM with restart, lagged references, embedding drift score, prognostic metrics |
| `src/tsbench/dmd.py` | E4: noise-robust dynamic mode decomposition with PyDMD (optimized DMD, total least-squares start, bagging) |
| `src/tsbench/athmos.py` | E4: novelty monitor that follows the published descriptions of ATHMoS (DLR) |
| `src/tsbench/patterns.py` | pattern matchers of the DLR paper (DTW, APCA, Haar, GMM, HMM) and the usual daily profile |
| `src/tsbench/commands.py` | telecommands as context: which unusual command was executed just before? |
| `src/tsbench/monitor.py` | E4: the whole system, unattended: trends, PCA, incidents and self-check |
| `scripts/` | download (data, weights), ingest, the four benchmarks, report |

## Design decisions worth knowing

- **Native sampling.** Every native sample is one model step. Gaps longer than 5x the median period
  are inserted as missing (NaN) steps, capped at a quarter of the context; values are never moved or
  interpolated. The 47 target channels of Mission 2 share one timeline: 18 s with a second stream
  interleaved every 270 s (15.75 s + 2.25 s), and almost no communication gaps.
- **Input standardisation is mandatory.** Timestral clamps its internal scale at 1e-6; channels 25-28
  have values ~1e-11 and without per-series standardisation their quantiles come out ~2000x too wide.
  `TimestralModel(normalize=True)` (default) standardises with the context median/std and maps back.
- **Metrics on time, not rows.** Native sampling is irregular, so the paper's corrected event-wise
  F0.5 is computed with TNR measured in seconds.
- **Online, unsupervised detection.** Forecasts only use past samples; the production (L2) threshold
  is k x the rolling 99.9% quantile of the channel's own past non-alarmed scores (12 h window,
  6 h warm-up), with k fixed a priori.
