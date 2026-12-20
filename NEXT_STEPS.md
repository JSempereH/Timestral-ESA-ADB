# E4 hand-off (delete this file once section 7.9 of REPORT.md is filled)

State on 2026-12-20: E4 is run, scored and written up (REPORT.md section 7, README key findings, docs/SOTA_PM.md for the
non-Timestral comparison). The last piece is the 209M embedding detectors.

## To do
1. Fill REPORT.md section 7.9 and item 4 of section 7.3 with the 209M rows (`results/change/tables.md` after
   `scripts/e4_embeddings_queue.sh` finishes: scores `123M-5min:*` and `209M-5min:*`, then rebuilds the report).
   Compare with 5M (0.67), 28M (0.50) and 123M (0.31) embeddings on large level/ramp changes in steady hosts.
2. Add one line to the REPORT verdict if 209M changes the picture ("bigger is not better").
3. Delete this file.

## Not done
- Fusion rules for production (embedding drift + PCA): only an OR of two detectors was evaluated, and the gain is within noise.
- Drift-triggered retraining (ADWIN / Page-Hinkley): not evaluated; only calendar and train-size variants of PCA.
- Wandering channels (11 of 40 synthetic hosts): no detector tested handles them.
- BOCPD with a robust likelihood (the Gaussian version saturates, see docs/SOTA_PM.md section 9).
