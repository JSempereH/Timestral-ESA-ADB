# E4 hand-off (can be deleted)

State on 2026-12-20: E4 is run, scored and written up (REPORT.md section 7, README key findings, docs/SOTA_PM.md for the
non-Timestral comparison). All E4 runs are finished.

## Done
Section 7.9 and item 4 of section 7.3 are filled with the 123M and 209M rows. 209M did not change the picture
(embeddings 0.47, residuals 0.09). This file can be deleted.

## Not done
- Fusion rules for production (embedding drift + PCA): only an OR of two detectors was evaluated, and the gain is within noise.
- Drift-triggered retraining (ADWIN / Page-Hinkley): not evaluated; only calendar and train-size variants of PCA.
- Wandering channels (11 of 40 synthetic hosts): no detector tested handles them.
- BOCPD with a robust likelihood (the Gaussian version saturates, see docs/SOTA_PM.md section 9).
