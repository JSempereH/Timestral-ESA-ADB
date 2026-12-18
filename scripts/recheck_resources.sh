#!/bin/sh
# Idle re-measurement of resource points that overlapped with other work during the
# first profiling run (ingestion was running while 123M/209M were profiled).
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/bench_resources.py --models 123M 209M --out results/resources_check.jsonl \
  --filter "ctx == 2048 and batch == 8"
$PY scripts/bench_resources.py --models 123M --out results/resources_check.jsonl \
  --filter "ctx == 32768 and sweep == 'ctx_x_batch' and batch > 1"
