#!/usr/bin/env bash
# E4: Timestral 123M and 209M at 5 min (embedding detectors), then score only the new detectors and rebuild the report.
# Resumable: every step skips what is already done. Progress: results/change/emb_queue.log (+ run lines per host).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
log() { echo "$(date '+%F %T') $*" | tee -a results/change/emb_queue.log; }
log "start"
for cfg in 123M-5min 209M-5min; do
  log "forecasts $cfg"; $PY scripts/bench_change.py run --only "$cfg" || { log "FAILED run $cfg"; exit 1; }
done
log "scoring new detectors"
$PY scripts/bench_change.py score --workers 2 --names 123M-5min:res 123M-5min:emb 209M-5min:res 209M-5min:emb || { log "FAILED score"; exit 1; }
log "report"; $PY scripts/bench_change.py report > results/change/report_run2.log 2>&1 || { log "FAILED report"; exit 1; }
log "finished"
