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
- **Over the whole mission, the bottleneck is rare nominal events**, not the forecaster: with them
  counted as events, F0.5 is 0.54-0.66; for anomalies alone it is < 0.02.

## Setup

```bash
uv sync --extra dev                       # CPU-only torch, timestral from GitHub
scripts/download_mission.sh 2             # 4.1 GB from Zenodo, md5-verified, unzipped to data/raw/
.venv/bin/python scripts/ingest_native.py --mission 2   # ~11 min, peak 2.2 GB RAM
```

```bash
.venv/bin/python scripts/download_models.py   # 1.4 GB, pinned HF revisions, into models/hf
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
.venv/bin/python -m pytest -q                          # metric / engine unit tests
```

Every run caches its forecasts (`results/*/raw/`, `results/raw/full_mission/`), so scores, thresholds and post-processing can be
re-evaluated without inference. Only one model-heavy process runs at a time (15 GB laptop).

## Layout

| Path | What |
|---|---|
| `src/tsbench/data.py` | ESA-ADB ingestion at native sampling (adapted from JSempereH/ESA-ADB-anomaly-detection) |
| `src/tsbench/models.py` | Timestral wrapper (input standardisation, knobs) + naive and climatology baselines |
| `src/tsbench/engine.py` | causal rolling-origin forecasting on native samples, gap handling |
| `src/tsbench/metrics.py` | forecast metrics, anomaly scores, time-weighted corrected event-wise F0.5, online threshold |
| `src/tsbench/profiling.py` | wall/CPU time and sampled peak RSS per code block |
| `scripts/` | download, ingest, the three benchmarks, report |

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
