#!/bin/sh
# Full benchmark pipeline, strictly sequential (one model-heavy process at a time).
# Every step is resumable: finished configurations are cached under results/.
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*"; }

log "E1 forecast run";            $PY scripts/bench_forecast.py run
log "E1 score";                   $PY scripts/bench_forecast.py score
for m in naive climatology 5M 28M 123M 209M; do
  log "E2 anomaly run $m";        $PY scripts/bench_anomaly.py run --only "$m"
done
log "E2 score";                   $PY scripts/bench_anomaly.py score
log "re-profile fixed naive baseline + idle consistency check"
$PY scripts/bench_resources.py --models naive-empirical 28M --quick --out results/resources_check.jsonl
log "done"
