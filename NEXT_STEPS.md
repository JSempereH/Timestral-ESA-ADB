# E4 hand-off (delete this file once E4 is written up)

State on 2026-12-19, 16:45: E4 forecasts are done except the last two 28M configs.

| Config | Forecasts |
|---|---|
| clim-*, 5M-*, 28M-5min, 28M-1h | all 66 hosts current |
| 28M-5min-lag | 52/66 hosts current |
| 28M-1h-lag | 0/66 (old files present, injected scenarios are redone) |

## Resume

1. Same setup as the README: `uv sync --extra cpu`, `.venv/bin/python scripts/download_models.py`.
2. Either copy `results/change/` from the laptop (fast path, ~3.8 GB), or rebuild from scratch:
   download + ingest Mission 2, then `bench_change.py build` and a full `run` (~11 h on a 4-core CPU).
3. Then:
   ```bash
   .venv/bin/python scripts/bench_change.py run        # finishes the 28M lag configs (~1 h)
   .venv/bin/python scripts/bench_change.py score --workers 2   # ~2.5 h; ~3-4 GB RAM per worker on native/1-min detectors
   .venv/bin/python scripts/bench_change.py report
   ```
   Cost rows in `tables.md` come from full (non-partial) runs in `runs.jsonl`; those were measured on the laptop
   (i5-8350U, 4 cores). Runs finished on another machine add `partial` records, which the cost table skips.

## Decisions taken during the E4 run (for the write-up)

- **28M at 1 min dropped**: about 6x the 5M cost (~6 h here) at the resolution least suited to slow drifts.
- **Per-channel calibration**: one global threshold was dominated by a few noisy channels (98, 19, 21, 28), which
  blinded the rest. Each channel now takes the smallest CUSUM threshold silent over its own 26 nominal days
  before monitoring; one margin k per detector is fitted on the calibration hosts' null test week.
- **Paired attribution**: a detection counts only if it precedes the first alarm of the scenario's null twin
  (same channel and threshold, identical data before onset).
- **Hold-preserving injection** (`INJECT_VERSION = 2`): 35/40 hosts are sample-and-hold (98 % of consecutive
  samples equal). A smooth injected delta created within-hold variation that variance and native detectors
  flagged regardless of change size. The delta now only changes where the host value does. All injected
  scenarios were re-forecast after this fix.
- **Nominal wander**: changes are scaled by short-term sigma, but 1-h means wander around the lagged 7-day
  reference by a median 0.6 sigma (periodic) to 0.9 sigma (others, IQR up to 2.5; sawtooth channels 60-130).
  Report detection separately for steady (<= 1 sigma) and wandering hosts.
- Test-split FA can be far above the calibrated rate for high-resolution residual detectors (nominal regime
  changes in the test week); report both.

## Still to do

- Sanity checks on the new results: large level/ramp changes detected on steady hosts; test FA vs calibrated.
- REPORT.md: E4 section (state of the art and sources, design, metrics, results by change type and resolution,
  MDM, prognostics, real cases id_633/id_635, cost, production design: cadence per resolution, context,
  embedding storage, alarm fusion) and a verdict item.
- README key findings: one E4 line.
