#!/usr/bin/env bash
# One-shot progress of every E4 background job. Usage: scripts/e4_status.sh
cd "$(dirname "$0")/.." || exit 1
echo "== E4 scoring (Timestral detectors)"; ls results/change/raw/score 2>/dev/null | wc -l | xargs echo "detector files (of ~46):"; tail -1 results/change/score.log 2>/dev/null
echo "== Baselines"; .venv/bin/python scripts/bench_change_baselines.py status
echo "== Chronos-Bolt"; .venv/bin/python scripts/bench_change_tsfm.py status
echo "== Follow-ups (PCA shape, GLR, BOCPD, CNN)"; .venv/bin/python scripts/bench_change_next.py status
echo "== Embeddings 123M/209M queue"; tail -2 results/change/emb_queue.log 2>/dev/null; for c in 123M-5min 209M-5min; do echo "$c: $(ls results/change/raw/fc/$c 2>/dev/null | grep -vc tmp)/66 hosts"; done; tail -c 400 results/change/emb_queue_stdout.log 2>/dev/null | tr '\r' '\n' | grep "(" | tail -1
echo "== Processes"; pgrep -fa "bench_change" | grep -v pgrep | cut -c1-110
