# State of the art in predictive maintenance and anomaly detection vs Timestral (draft 1)

Status: **draft**. Every claim carries its confidence level:
- **[V]** read in the primary source during this research.
- **[R]** read in a model-generated summary of the source (not verbatim).
- **[N]** not confirmed: it comes from searches or prior knowledge and must be verified before use.

## 1. What could be verified

### 1.1 TimeCopilot
Sources: [repo](https://github.com/TimeCopilot/timecopilot), [docs](https://docs.timecopilot.dev/), [paper 2509.00616](https://arxiv.org/abs/2509.00616) (abstract only).

- They are **two products**. `TimeCopilot` is the LLM agent, and requires an `llm` parameter with no default value (the docs use `openai:gpt-4o-mini`). `FoundationForecast` is the LLM-free library, Apache-2.0, with 17-18 wrappers: Chronos, Moirai, TimesFM, TiRex, Toto, Sundial, FlowState, TabPFN, TimeGPT and **Timestral**, among others. [V]
- All models share `forecast`, `cross_validation` and `detect_anomalies(df, h=None, freq=None, n_windows=None, level=99)`. [V]
- Detection is **by prediction interval**: each model backtests the history and flags the values outside the `level` interval. It works per series (`unique_id`), with no per-channel attribution, no confirmed covariate parameter and **no online mode** (it reruns backtests over the whole history). [V]
- It is zero-shot by default. Only Chronos-2 and TimeGPT support fine-tuning, which is done on the fly in every window. Chronos-3 does not support fine-tuning. [V]
- Explainability is **LLM text** ("natural language explanations"), not attribution to channels. [V]
- Licences: Moirai, Tabby, PatchTST-FM r1 and TimeH2O are non-commercial; TimesFM 3.0 weights are non-commercial; Timestral has a revenue threshold; TimeGPT requires a Nixtla key. [V]
- Unconfirmed: CPU timings, version and date of the latest release, whether `detect_anomalies` uses a fine-tuned model, and the content of the full paper. [N]

**Provisional conclusion.** TimeCopilot is not a new detector. It is an orchestration layer and a common adapter to 18 models. It does not fit online, unsupervised, locally deployed production: the agent requires an external LLM, its anomaly detection is neither online nor multichannel, and its criterion (99 % interval) is equivalent to the one we already use with Timestral. **It does make sense as a comparison harness**: it can run Chronos, TimesFM, TiRex, Moirai or Toto through the same API on our hosts and compare them with Timestral, as long as each model's licence allows the intended use.

### 1.2 General benchmarks
- **mTSBench** ([2506.21550](https://arxiv.org/abs/2506.21550)): 344 multivariate series, 19 datasets, 12 domains, 24 detectors, 3 model selectors. **No detector dominates**. In VUS-PR, the PCA selector (0.348) beats Orthus (0.333), FMMS (0.326) and MetaOD (0.229). The best possible in hindsight (Oracle) is 0.524. [V for the Table 2 row; R for the rest]
- **TSB-AD**: the README lists OFA, Lag-Llama, Chronos, TimesFM and MOMENT as foundation-model detectors. SAND is the only one described as streaming. KShapeAD is its offline version. M2N2 updates with normal instances of the test set. [V]
- **TSB-AD-M, mean VUS-PR** computed by the author from `multi_mergedTable_VUS-PR.csv` in the official repo (180 series, no NaN) [V, own calculation]:
  CNN 0.313; OmniAnomaly 0.312; PCA 0.310; LSTMAD 0.307; USAD 0.304; AutoEncoder 0.295; KMeansAD 0.295; CBLOF 0.273; MCD 0.271; OCSVM 0.265; Donut 0.260; RobustPCA 0.239; FITS 0.215; OFA 0.211; EIF 0.210; COPOD 0.203; IForest 0.203; HBOS 0.190; TimesNet 0.186; KNN 0.184; TranAD 0.176; LOF 0.139; AnomalyTransformer 0.118.
  - This matches the table in the MMPAD paper ([2604.02445](https://arxiv.org/abs/2604.02445)), which adds its own method (0.354) on top. That page is not the ranking of the official website, which could not be read; there are later submissions (AxonAD, CHARM, StreamVAE, TSPulse, Time-RCD, xLSTMAD) in `leaderboard_results/` that were not reviewed.
  - **The fashionable deep models (TimesNet, TranAD, AnomalyTransformer) rank below PCA.** The only foundation model with a multivariate column, OFA, scores 0.211. Chronos, TimesFM, MOMENT and Lag-Llama **have no multivariate result** (MOMENT univariate only: 0.386 fine-tuned and 0.379 zero-shot, according to the MMPAD paper).
  - It is another domain, another metric (VUS-PR) and has no online detection: useful as context, not as a direct comparison with E4.

### 1.3 ESA-ADB
- The original paper ([2406.17826](https://arxiv.org/abs/2406.17826), HTML 404) could not be read. Its baseline tables are missing. [N]
- Later study ([2607.07335](https://arxiv.org/abs/2607.07335)), Mission 2, all channels, event-wise F0.5: multiscale CNN 0.279; GCN 0.199; GAT 0.172; ECOD 0.062; Elliptic Envelope 0.073. On the subset of channels 18-28, the CNN reaches 0.712. [V]
  - The supervised models train with labels, and ECOD and EE with the first half of the series and a threshold at the 99.9th percentile of the validation set. It does not mention retraining or drift handling. [V]
  - The text has inconsistencies: the text and Table VI disagree on timings, and the GCN row for Mission 2 is identical to the one for Mission 1, probably a copy error. **Treat with caution.** [V]
- Those figures are not comparable with the ones in this repo: event-wise F0.5 without the time correction (TNR in seconds) used here, and supervised models.

### 1.4 Diagnosis (channel attribution)
[Garg et al. 2109.11428](https://arxiv.org/abs/2109.11428): diagnosis is defined as predicting the channels that deviate, and is scored with RC-top-3 and HitRate@150. The best was the fully connected univariate autoencoder (UAE) with dynamic Gaussian scoring (mean RC-top-3 0.77), against 0.62 for the raw signal; the difference between methods was not statistically significant. [R]

**Resulting idea:** a **per-channel** detector (such as our per-channel CUSUM on residuals) already gives attribution naturally. Multivariate methods need an extra diagnosis step and, according to this study, did not clearly beat the univariate one.

### 1.5 Libraries (README/PyPI read; last-commit dates not confirmed)
| Library | Version (PyPI) | Licence | Online | Drift | Multivariate | Attribution |
|---|---|---|---|---|---|---|
| [PySAD](https://github.com/selimfirat/pysad) | 0.10.1 | BSD-3 | yes, one point at a time | ADWIN, Page-Hinkley, `DriftAdaptiveDetector` | yes | only `LODA.explain_partial` |
| [River](https://github.com/online-ml/river) | not confirmed | BSD-3 | yes | "drift" family (no detail) | not explicit | no |
| [STUMPY](https://github.com/stumpy-dev/stumpy) | 1.14.1 | BSD-3 | streaming mentioned, `stumpi` not confirmed | no | yes (`mstump`) | no |
| [PyOD](https://github.com/yzhao062/pyod) | **3.6.10** | BSD-2 | no (only SAND, experimental) | only SAND | yes | not confirmed |
| [aeon](https://github.com/aeon-toolkit/aeon) | 1.7.0 | BSD-3 | not confirmed | no | not confirmed | AD module "in development" |
| [DeepOD](https://github.com/xuhongzuo/DeepOD) | 0.4.1 (2023) | BSD-2 (PyPI says otherwise) | no | no | yes (USAD, TranAD) | no |
| [TimeEval](https://github.com/TimeEval/TimeEval) | not confirmed | MIT | no | no | adapter | no |
| [Merlion](https://github.com/salesforce/Merlion) | 2.0.4 (Jun 2024) | BSD-3 | streaming evaluation mode | change point | yes | no |

Notes: PyOD is on the 3.x line, not 2. **Merlion is archived** (read-only since 2026-03-11), so it is not a suitable base. DeepOD has had no PyPI release since 2023. No library offers ready-to-use per-channel attribution. [V for the table; commit dates and API docs not read]

### 1.6 Predictive maintenance, trends and RUL (summaries and abstracts only)
- There is no RUL benchmark for ESA-ADB, which covers anomalies only. The usual RUL benchmarks (C-MAPSS, PHM) are run-to-failure data from another domain.
- Label-free method with an online phase: Peters et al., [arXiv 2411.12159](https://arxiv.org/abs/2411.12159), unsupervised RUL for a space habitat with unknown failure modes (EM on a mixture of Gaussian regressions). Evaluated on simulation and C-MAPSS. [R, abstract]
- Label-free health indices: Bajarunas et al., [arXiv 2405.04990](https://arxiv.org/abs/2405.04990). [N, snippet]
- Recent reviews: [arXiv 2506.20090](https://arxiv.org/pdf/2506.20090) (prognostics by classification and regression) and [Sensors 24(11):3454](https://www.mdpi.com/1424-8220/24/11/3454) (deep RUL). No recent review of unsupervised health indices was found. [N]
- Implication for E4: the 66 hosts have injected perturbations, not real degradation to failure. The E4 prognostics measure how early the change is detected and the extrapolation of the drift, **not validated RUL**. ESA-ADB has no real failure data to validate it.

### 1.7 Per-channel attribution after 2021 (abstracts and snippets)
- GDN (Deng and Hooi, AAAI 2021, [code](https://github.com/d-ailin/GDN)): sensor graph with attention, diagnosis by ranking the deviation per sensor. Maintenance not verified. [N]
- ChInf ([arXiv 2408.14763](https://arxiv.org/abs/2408.14763), NeurIPS 2025): per-channel influence; no code link. [R, abstract]
- Integrated gradients on reconstruction in industrial control ([Applied Sciences 15(13):7479](https://mdpi.com/2076-3417/15/13/7479)) and saliency methods with LSTM-AE (DFKI, AIAI 2022). [N]
- There is no direct SHAP / IG / counterfactual / causal comparison on multivariate telemetry. Snippets warn that many labelled anomalies are explained by a single channel and that point-adjusted F1 inflates the results (arXiv 2604.17616 and others from 2026, not opened). [N]
- **For our case**: the evaluation is simple, because in E4 the injected channel is known. The top-k hit rate of each detector can be measured against that channel.

### 1.8 Evidence on training data and retraining
- Poenaru-Olaru et al., [arXiv 2311.10421](https://arxiv.org/abs/2311.10421) (AIOps): compares periodic (blind) retraining with drift-triggered retraining, and sliding window with full history. The quantitative results were not read (the PDF could not be extracted). A snippet says that more than 50 % of the Yahoo and NAB series have drift. [R, abstract]
- [arXiv 2510.10320](https://arxiv.org/abs/2510.10320): in capacity forecasting (not anomalies), drift-triggered retraining needed ~50 % fewer retrainings than monthly retraining, with no significant MASE difference on most series. [N, snippet]
- [arXiv 2506.15831](https://arxiv.org/abs/2506.15831): drift detectors usually assume that anomalies are rare or absent. [N, snippet]
- ESA-ADB and its follow-up study give no retraining cadence. There is only an anecdotal recommendation from Sandia (regenerate the model periodically because of degradation and seasonality). [N]
- **No study was found that measures how much data an unsupervised detector needs in production.** There is no literature figure to cite: it must come from the experiment in section 3.

## 2. Candidates to compare with Timestral (proposal, not run)
| Family | Candidate | Library | Online | Training | Channel attribution |
|---|---|---|---|---|---|
| Reference already measured | Climatology, Timestral 5M/28M | this repo | yes | none | yes (per channel) |
| Statistical/PCA | PCA/SPE with contributions | scikit-learn / TSB-AD | yes (window) | 7-60 nominal days | per-channel contribution |
| Matrix profile | streaming STUMPY | stumpy [N] | yes | none | per channel |
| Streaming | Half-Space Trees, xStream, LODA | River, PySAD [N] | yes | incremental | limited |
| Other TSFM | Chronos-Bolt, TimesFM, TiRex | FoundationForecast | not native | none | per channel |
| Light deep model | CNN / OmniAnomaly / DC-VAE | TSB-AD, TimeEval [N] | retrain | weeks of data | per channel (residual) |
| Drift | ADWIN / Page-Hinkley on the score | River [N] | yes | none | n/a |

The library, version and maintenance details marked [N] must be verified before choosing (PyOD 2, TimeEval, DeepOD, Merlion, River, PySAD, STUMPY).

## 3. Training and retraining policy (design, to be measured)
Models that are not zero-shot need a policy justified with data, not with the literature. Proposed experiment on the 66 E4 hosts, which already calibrate with 26 nominal days:
1. **How much data**: learning curve with 7, 14, 26 and 60 days of nominal training. Choose the smallest number of days beyond which detection and false-alarm rate stop improving. The useful maximum is limited by the current 26 nominal calibration days, so 60 requires hosts with more history.
2. **When to retrain**: compare a fixed calendar (weekly / monthly) with drift triggering (ADWIN / Page-Hinkley on the unsupervised score). The metric is the loss of detection and the false alarms against the CPU cost.
3. **Hyperparameters**: per-channel threshold and margin k per detector, as `bench_change.py` already does; they are recalibrated at every retraining. Still to decide: whether the architecture hyperparameters are fixed once.
4. **Contamination**: unsupervised retraining can learn the anomalies themselves. The ESA-ADB study does not say whether it cleans the training data. Measuring the effect is part of the experiment (the paired detection of E4 helps).

## 4. What is missing
- Read the original ESA-ADB paper (the HTML gave a 404; try the PDF) and the recent TSB-AD submissions (`leaderboard_results/`).
- Verify last-commit dates and the API of River (`HalfSpaceTrees`, ADWIN), STUMPY (`stumpi`) and aeon.
- Read the full text of 2311.10421 and 2411.12159. Only the abstracts were read.
- Decide the harness candidates and run them after `score` finishes.

## 5. Provisional reading (hypotheses to test with E4, not conclusions)
1. In TSB-AD-M the simple methods (PCA, CNN, LSTMAD) match or beat the recent deep models and the foundation models; this is consistent with what E4 already shows, where the climatology ties with Timestral.
2. The best fit for unsupervised online production looks like a **cheap combination**: a per-channel detector with an adaptive threshold (what we already do), PCA/SPE as a multichannel view with per-channel contributions, and a drift detector (ADWIN or Page-Hinkley from PySAD) on the score to decide retraining. It must be tested on E4.
3. TimeCopilot provides the common harness and the optional LLM for text explanations, but not a better detector.

## 6. Results measured in E4 (2026-12-19)
> **Correction (2026-12-22).** Sections 6-9 keep the figures measured before two scoring bugs were fixed (see `REPORT.md` section 7).
> PCA, embedding, GLR, BOCPD, HST, LODA and matrix-profile rows are unaffected. The CUSUM on the value, residual, lagged-forecast,
> AR, Kalman and CNN rows changed; the current values are in the generated tables. The main changes: the "shape" detection of the
> 5-min CUSUM (0.67) was a rounding artefact and is now 0.00; `ref-1h` has a test FA of 0.064 instead of 0.271; the 5-min climatology
> 0.036 instead of 3.0; the lagged Timestral forecasts are usable (0.74-0.83 on large changes at a test FA of 0.02-0.06). The 5-min
> CNN goes from 0.62 / 0.15 / 0.62 / 0.23 (test FA 0.036) to 0.69 / 0.11 / 0.59 / 0.27 (0.057), and the 5-min AR with 1-day lags from
> 0.71 / 0.13 / 0.52 / 0.09 (0.686) to 0.74 / 0.13 / 0.52 / 0.09 (0.057), so its false alarms were an artefact. Columns as in section 9.

Sources: `results/change/tables.md` (Timestral), `results/change/baselines/tables.md` (baselines and Chronos-Bolt), `results/change/mv/tables.md` (multichannel PCA). Same pipeline: per-channel calibration, paired attribution, 20 calibration hosts and 20 test hosts. The intervals are wide (the test FA is resolved to a single alarm) and these figures **had not yet passed the sanity checks of `NEXT_STEPS.md`** when this section was written (see section 7).

**Detection within 7 days at a target FA of 1/30 d.** Only detectors whose test FA stays close to the target (<= ~0.08 alarms/channel-day):

| Detector | Mean detection | Test FA |
|---|---|---|
| PCA, fixed bank 7 days | 0.38 | 0.079 |
| PCA, fixed bank 26 days | 0.33 | 0.043 |
| PCA, fixed bank 60 days | 0.28 | 0.021 |
| LODA (PySAD) | 0.20 | 0.050 |
| Timestral 5M-5min, embeddings | 0.19 | 0.029 |
| Climatology 1 h | 0.16 | 0.007 |
| Chronos-Bolt-small 1 h | 0.10 | 0.036 |
| Timestral 28M-1h, residuals | 0.10 | 0.079 |
| Timestral 5M-1h, residuals | 0.03 | 0.043 |

- The 5-min residual detectors (Timestral, Chronos-Bolt and climatology) give a test FA of 0.19 to 3.0 against a target of 0.033, because of nominal regime changes in the test week. They are not usable under this criterion.
- Matrix profile (m = 24 h) detects 0.06 with a test FA of 0.17. It is insensitive to the level by construction.
- More training data does not help: 60 days detects less than 7 or 14. With 14 days the test FA rises to 0.23, so 26 days is the stable point of the three that meet the FA. **With 20 test hosts this is indicative, not a rule.**
- Detection of amplitude changes is low for all of them (<= 0.17).

**Multichannel PCA (47 channels, per-channel contributions).**
- **It does not work as a detector** with this scheme: with a fixed bank the nominal score blows up during calibration (median z = 39, p95 = 223, maximum in the millions) because of the nominal drift of the channels, and the per-channel calibration mutes them: detection ~0. Standardising each channel first with its lagged 7-day reference does not fix it (detection 0-0.02). Periodic refitting of the bank was not tried.
- **It does carry signal as a diagnosis.** With the standardised variant, the injected channel is the top-1 contribution in 25 % of the injected scenarios (median rank 8 of 47), against 0 % in the null twins and 2.1 % by chance. In ramps of magnitude >= 1 it reaches 55-58 % and in level changes of magnitude 2, 42 %. It does not locate changes in variance, amplitude, period or phase.
- That measure averages the 7-day window after the change **without requiring that an alarm fired**. Only ~5 scenarios were detected with this detector, so there is no reliable attribution figure at alarm time.

**Reading.** (1) A cheap per-channel PCA beats Timestral and Chronos-Bolt at detecting slow changes at a comparable FA. (2) Timestral brings no detection advantage in exchange for its cost in this benchmark. (3) Channel attribution requires a multichannel view: the reasonable combination is a per-channel detector to raise alarms and the multichannel PCA contributions to locate them afterwards, still to be measured end to end. (4) The cost measured in these runs is not comparable with the laptop: the CPU was shared with other jobs.

## 7. E4 sanity checks (2026-12-19)
Scripts: `scripts/e4_sanity_injection_calibration.py` and `scripts/e4_sanity_baselines.py`. "Steady" = hosts with nominal wander <= 1 sigma (29 of the 40 synthetic ones); "wandering" = the remaining 11 (sawtooth, quantised steps, counters).

1. **The injection is correct.** After 7 days the shift of the hourly mean is exactly the requested magnitude for level changes (0.25 / 0.5 / 1 / 2 sigma, in steady hosts and in all hosts) and no scenario falls below half of it. Ramps reach 1.6 / 3.2 / 6.5 / 13 sigma at day 7.
2. **Muted channels** (no threshold in the grid stays silent over 26 days): 0-8 of 66 hosts per detector. It barely changes the results.
3. **Test vs calibrated false alarms.** Most stay close to the target, but `ref-1h` and `ref-5min` give 0.27 and 0.23 in test against 0.03 calibrated (x8), and the 5-min residuals and `pca` with sliding banks even more. Always look at both.
4. **Detection of large changes in steady hosts** (level and ramp of magnitude 2, 7 days, FA 1/30 d):

| Detector | Level+ramp | Amplitude/period/phase (max) | Variance (max) | Test FA |
|---|---|---|---|---|
| Fixed PCA 7 d | 0.79 | 0.41 | 0.45 | 0.079 |
| Fixed PCA 26 d | 0.74 | 0.37 | 0.38 | 0.043 |
| Fixed PCA 60 d | 0.72 | 0.31 | 0.31 | 0.021 |
| ref-1h (model-free CUSUM) | 0.74 | 0.09 | 0.45 | 0.271 |
| Climatology 1 h | 0.71 | 0.06 | 0.00 | 0.007 |
| HST | 0.69 | 0.11 | 0.14 | 0.100 |
| Timestral 5M-5min, embeddings | 0.67 | 0.17 | 0.24 | 0.029 |
| LODA | 0.64 | 0.13 | 0.10 | 0.050 |
| Chronos-Bolt 1 h | 0.43 | 0.15 | 0.03 | 0.036 |
| Timestral 5M-1h, residuals | 0.22 | 0.04 | 0.03 | 0.043 |

   - On steady hosts the benchmark is sensitive: simple detectors detect ~0.7-0.8 of the large changes. **It is not broken.**
   - On the **11 hosts with nominal wander** no detector exceeds ~0.09 on large changes. 27 % of the hosts are practically undetectable for all of them, and that ceiling lowers the global means. The two groups must be reported separately.
   - **Timestral with embeddings matches the climatology and the model-free CUSUMs on large changes** (0.67) with a test FA of 0.029, and beats Chronos-Bolt and its own residuals. Its global mean (0.19) was dragged down by the wandering hosts and by amplitude/variance.
   - **Timestral with residuals** loses: 0.22 on large changes, with 28 % of its alarms discarded by the null-twin rule.
5. **Absorption.** For level changes of +2 sigma, the rolling forecast follows the new level at 100 % (median per host, days 3-7) in Timestral 5M, 28M and 5M with context 512, and at 106 % in Chronos-Bolt. This is the structural reason why rolling residuals detect little of a persistent change.

**Conclusion of the checks.** The E4 figures hold. The conclusion "Timestral does not detect better than a cheap detector" stands, but needs nuance: with embeddings it is competitive with the simple baselines on large level and ramp changes, still does not beat PCA, and all of them fail on small amplitude, period, phase and variance changes.

## 8. Is it worth trying more architectures? (2026-12-19)
Two literature sweeps (tags: [read] text read, [snippet] extract only; the ESA-ADB and TSB-AD PDFs could not be extracted, so **there are no per-detector tables** from those sources) and an own measurement with AR and Kalman.

**Measured here** (same hosts and pipeline; 29 steady hosts, large level and ramp changes, target FA 1/30 d):

| Detector (1 h) | Level+ramp | Amplitude/period/phase | Variance | Test FA |
|---|---|---|---|---|
| Fixed AR, lags 1-3 and 24, 48 (SARIMAX-like), 26 d bank | 0.64 | 0.06 | 0.07 | 0.014 |
| Fixed AR, lags 24-168 | 0.69 | 0.17 | 0.14 | 0.179 |
| Local-level Kalman + hourly profile, q/r 1e-2 / 1e-3 / 1e-4 | 0.62 / 0.62 / 0.67 | 0.19 / 0.15 / 0.11 | 0.17 / 0.14 / 0.10 | 0.157 / 0.314 / 0.200 |
| References: fixed PCA 26 d / climatology / Timestral emb. / Timestral residual | 0.74 / 0.71 / 0.67 / 0.22 | 0.37 / 0.06 / 0.17 / 0.04 | 0.38 / 0.00 / 0.24 / 0.03 | 0.043 / 0.007 / 0.029 / 0.043 |

- An AR with **fixed** coefficients fitted to the nominal past does not absorb the change: the one-step residual keeps (1 - sum of coefficients) x shift. It detects as much as the climatology and the Timestral embeddings on large changes, and **three times** as much as the Timestral residuals (0.64 against 0.22), with a test FA of 0.014.
- The Kalman filter with near-stationary gain follows the new level (same absorption, slower for smaller q/r) and gives a test FA of 0.16-0.31: not usable as is.
- **None improves the subtle changes** (amplitude, period, phase, variance: <= 0.19 against 0.37-0.45 for PCA).

**Deep architectures (LSTM, CNN, TCN, autoencoders, transformers).**
- TSB-AD-M, computed from the official data (section 1.2): CNN 0.313, LSTMAD 0.307, USAD 0.304 and OmniAnomaly 0.312 **tie with PCA (0.310)**; TranAD 0.176, TimesNet 0.186 and Anomaly Transformer 0.118 rank below.
- On ESA-ADB Mission 2, the supervised deep models (multiscale CNN F0.5 0.28) beat ECOD and Elliptic Envelope (0.06-0.07) [read, with copy errors in the paper], but they need labels and are not unsupervised online detectors.
- Rankings with point-adjusted F1 are unreliable: Kim et al., AAAI 2022 (arXiv 2109.05257) and Wu and Keogh, TKDE (arXiv 2009.13807) [snippets]; Herrmann et al., CEAS Space J. 2024, find that the performance of deep detectors on space telemetry is overestimated and that simple methods sometimes win [snippet]. A PCA beats many deep models in arXiv 2308.13068 [snippet].
- **No work was found that measures whether these models absorb persistent changes**. That they do is an inference (they are forecasters or reconstructors conditioned on a recent window, like Timestral).
- StrAD (arXiv 2609.39215, KDD 2026) [read, partial]: under continuous drift, CNN, USAD and TimesNet trained once beat the versions that update in streaming. Training on contaminated data degrades LSTM-AE and Seq2SeqPred (arXiv 2208.01841) [read].
- Cost: on 8 cores without a GPU, 82 channels x 13 architectures took from ~3 h to more than 1 day in total (Ferreira et al., arXiv 2403.12864) [read]. Repos: `telemanom` (last push 2025-01), `TranAD` (2024-07) and DeepOD (2025-07) inactive; Merlion archived; TSB-AD, TimeEval and PyOD 3 active [GitHub, read].

**State space and change detection.**
- A well-established principle, but without comparisons: the no-jump filter is kept as a non-absorbing reference and GLR or CUSUM is applied to its innovations (Willsky and Jones, IEEE TAC 1976; Gustafsson 2000; Basseville and Nikiforov 1993) [snippets]. **No benchmark was found** of Kalman, ARIMA, BOCPD, PELT or ADWIN against forecaster-residual detectors on space telemetry.
- Libraries: statsmodels (SARIMAX, UnobservedComponents), statsforecast 2.1.1 (batch only), dynamax 1.0.3, pykalman 0.11.2, filterpy 2.0.0, river 0.27.0 (streaming), ruptures 1.1.10 (offline), `bayesian_changepoint_detection` (online BOCPD, MIT, little maintenance). `aeon` has its anomaly module "in development" [PyPI/GitHub, read].

**Conclusion.** Adding one more architecture (LSTM/CNN/transformer) does not look worthwhile: the available evidence places them at the level of PCA at best, there is no sign that they overcome absorption, they cost more and they need retraining on clean data. What is missing is not the type of forecaster, but **sensitivity to shape** (amplitude, period, phase, variance) and to hosts with nominal wander. Tests with the highest expected return (the author's judgement, untested): (1) PCA on windows with shape and spectrum features; (2) GLR or BOCPD on the residuals or the PCA score to estimate onset and magnitude, also useful for prognostics; (3) fusion of PCA with Timestral embeddings; (4) one CNN or USAD from TSB-AD as the only deep representative, to close the question.

## 9. The four proposed tests (2026-12-20)
Script: `scripts/bench_change_next.py`; tables: `results/change/baselines/next/tables.md`. Same pipeline and hosts; 29 steady and 11 wandering; 20 test hosts. Detection within 7 days for changes of magnitude 2 (level and ramp), and for amplitude/period/phase and variance at the largest magnitude, target FA 1/30 d.

| Detector | Level+ramp (steady) | Shape | Variance | Level+ramp (wandering) | Test FA |
|---|---|---|---|---|---|
| Fixed PCA 26 d (reference) | 0.74 | 0.37 | 0.38 | 0.05 | 0.043 |
| Fixed PCA 7 d (reference) | 0.79 | 0.41 | 0.45 | 0.09 | 0.079 |
| **PCA with shape features**, 7 / 26 / 60 d bank | 0.78 / 0.71 / 0.71 | 0.30 / 0.28 / 0.30 | 0.31 / 0.28 / 0.28 | 0.14 / 0.14 / 0.05 | 0.071 / 0.014 / 0.014 |
| **GLR** on the AR residual | 0.66 | 0.00 | 0.00 | 0.00 | 0.021 |
| **GLR** on the PCA-shape score | 0.57 | 0.17 | 0.14 | 0.00 | 0.000 |
| **BOCPD** (AR and PCA-shape) | not valid (see below) | | | | |
| **CNN** (forecaster, 5 min, trained once) | 0.62 | 0.15 | **0.62** | **0.23** | 0.036 |
| Timestral 5M 5 min embeddings (reference) | 0.67 | 0.17 | 0.24 | 0.00 | 0.029 |

1. **PCA with shape features: no improvement.** It detects the same for level and ramp (0.71-0.78) and **less** for amplitude, period, phase and variance (0.28-0.31 against 0.37-0.45). It does lower the test FA of the 26 d variant (0.014 against 0.043).
2. **GLR adds nothing over CUSUM.** On the AR residual it detects 0.66 (CUSUM: 0.64) and zero for shape and variance.
3. **BOCPD did not work.** With a Gaussian likelihood (NIG), the statistic (logit of P(change in the last 24 h)) saturates (~27.6) on nominal data too (2-3 alarms per channel in 26 days up to threshold 25), so no threshold in the grid calibrates it and every channel is muted. It is a failure of this specific model (sample-and-hold data with jumps, heavy tails), **not a conclusion about BOCPD in general**; a robust likelihood would be needed.
4. **The CNN is the only clear improvement in two places**: variance (0.62 against 0.24-0.45) and wandering hosts (0.23 against <= 0.14), with a test FA of 0.036. Two caveats: it works at 5 min and the others at 1 h, and its variance alarms come from the spread component of the CUSUM on a residual with many samples; it is not proven that this is due to the architecture rather than the resolution. On level and ramp it loses to PCA (0.62 against 0.74). Cost: ~20 min of training and inference for 66 hosts with 2 threads.
5. **Fusion (OR of two detectors, each at FA 1/100 d)**: fixed PCA 26 d with Timestral embeddings gives level+ramp 0.69, variance 0.28 and mean 0.27 with a test FA of 0.007. The best single detector at that same FA (fixed PCA 26 d at 1/100 d) gives 0.67, 0.21 and 0.25. **The gain is ~0.02-0.07 with 20 test hosts: indistinguishable from noise.** Fusions with climatology and AR gain nothing.

**Reading.** After the four tests, **no detector clearly beats the fixed PCA** in overall detection, and the only one with a different advantage is the 5-min CNN on variance and wandering hosts. To continue, the most useful step would be to check whether that advantage comes from the resolution (PCA and AR at 5 min), not to try another architecture.

### 9.1 Resolution check (2026-12-20)
PCA and AR at 5 min, to see whether the CNN's advantage (variance and wandering hosts) comes from the resolution or from the architecture. Same protocol (steady hosts except the wandering column; FA 1/30 d).

| Detector | Level+ramp | Shape | Variance | Level+ramp (wandering) | Test FA |
|---|---|---|---|---|---|
| Fixed PCA 26 d, 1 h | 0.74 | 0.37 | 0.38 | 0.05 | 0.043 |
| **Fixed PCA 26 d, 5 min** | 0.71 | 0.35 | **0.59** | 0.00 | 0.050 |
| **Fixed PCA 7 d, 5 min** | 0.71 | 0.33 | 0.55 | 0.00 | 0.014 |
| CNN, 5 min | 0.62 | 0.15 | 0.62 | **0.23** | 0.036 |
| AR lags 1-3 and 288, 576 (5 min) | 0.31 | 0.04 | 0.31 | 0.00 | 0.029 |
| AR lags 288-2016 (5 min) | 0.71 | 0.13 | 0.52 | 0.09 | **0.686** |
| CUSUM on the value, 5 min | 0.69 | 0.67 | 0.17 | 0.09 | **0.229** |

- **The CNN's variance advantage comes from the resolution**: PCA at 5 min matches it (0.55-0.59 against 0.62) and keeps shape detection better (0.33-0.35 against 0.15). 5 min is better than 1 h for PCA too (variance 0.38 to 0.59).
- **The CNN's advantage on wandering hosts (0.23 against 0 / 0.09) is not explained by the resolution**, but it is 22 scenarios from 11 hosts (5 detections): not conclusive.
- AR at 5 min with short lags loses the change (0.31): at this resolution the coefficients sum to ~1 and the model absorbs it; with 1-day lags it detects large changes and variance well (0.74 and 0.52). Its test FA of 0.69 was an artefact of the scoring bug: the corrected value is 0.057, so it is usable.
- At 5 min the CUSUM on the value seemed to detect shape (0.67, test FA 0.23); this was the rounding artefact, and the corrected values are 0.00 and 0.029.

**Final result of the proposed tests:** no alternative architecture beats the fixed PCA; the only hint of an advantage (CNN on wandering hosts) is weak.

## 10. Dynamic mode decomposition (2026-12-22)
**Literature.** [read] = read in the source, [snippet] = seen only in search excerpts.
- Optimized DMD for atmospheric chemistry (arXiv 2404.12396) [read]: exact DMD decays to zero on noisy data; optimized DMD with Re(w) <= 0
  reconstructs 40 days and forecasts 20. No comparison with other forecasters and no anomaly detection; the authors say that it is not
  designed to capture unusual events, but that it could flag them when compared with observations.
- CPDMD (arXiv 2405.15576) [read]: reconstruction error of a sliding Hankel DMD, F1 0.93 on synthetic seasonal series; the advantage is
  smaller on real data (HASC, Digits, Yahoo).
- Online DMD with control (arXiv 2407.05976) [read, through a summary]: ratio of errors between two windows, industrial data and SKAB; no
  general defaults, and the threshold is hard to set. Code: `MarekWadinger/odmd-subid-cpd` (MIT).
- CHASM (arXiv 2605.07852) [read, main text]: monitors the DMD eigenvalues, for changes in the dynamics and not in the mean.
- Koopman model for machinery health with total least squares and delays (Neurocomputing 2020, S0925231220305646) [snippet].
- No use of DMD for anomaly detection on satellite housekeeping telemetry was found.
- Software: PyDMD (MIT) implements BOP-DMD. It is used here through `src/tsbench/dmd.py`, which documents the settings that
  were needed (start, rank, conditioning, and a bug in version 2025.8.1 that breaks bagging with an odd number of modes).

**Measured in E4:** `REPORT.md` section 7.10 and `results/change/dmd/tables.md`. A noise-robust DMD fitted once is a usable linear baseline: it
matches the best detectors on large slow changes and beats the short AR, but at 1 h it is clearly below the fixed PCA when it scores
only the newest value. When both score the whole window they tie (`results/change/dmd_pca/tables.md`). Remaining useful life was not tested.

## 11. Are the models of `tsai` worth trying? (2026-12-22)
`tsai` (github.com/timeseriesAI/tsai, v1.0.1, Apache-2.0) is a PyTorch/fastai library [README, changelog and package metadata read; nothing
was installed or run]. It covers classification, regression, forecasting, imputation and self-supervised pretraining. **Neither its
documentation nor its changelog describes an anomaly-detection task**, so scoring, thresholds and the online loop would have to come from E4.

| Group in `tsai` | Fits "unsupervised and online"? | What E4 or the literature already says | Verdict |
|---|---|---|---|
| Classifiers: InceptionTime, XceptionTime, OmniScale, ResNet, FCN, XCM, LSTM/GRU-FCN | No: they need labelled changes | - | Discard |
| MiniRocket / MultiRocket features + a fixed PCA | Yes: the kernels need no labels | Closest to what works (PCA on windows) and sensitive to shape; no result found on persistent changes | Only cheap candidate |
| Forecasters: LSTM, GRU, TCN, PatchTST, trained once | Yes, if never retrained on the change | The CNN forecaster trained once does not beat PCA here (large 0.69, shape 0.11, variance 0.59); Timestral forecast residuals do worse | Low priority |
| Masked reconstruction: TST / PatchTST with the `MVP` callback | Yes | TSB-AD VUS-PR as listed in arXiv 2602.01359: PatchTST 0.30 against 0.42 for Sub-PCA (univariate), 0.30 against 0.31 for PCA (multivariate) | One representative at most |

- **Cost.** It adds fastai and requires scikit-learn below 1.8 and a recent PyTorch, so it needs its own environment. MiniRocket also exists in
  `aeon` and `sktime`.
- **Explainability.** `feature_importance` and `step_importance` permute inputs and measure the loss of a trained, supervised model. XCM adds
  activation maps, also for classification. None of them explains an unsupervised alarm.
- **Recommendation: do not adopt `tsai` now.** Nothing points to it solving what is missing (small changes in shape, hosts that wander). If one
  more test is wanted, the best value is MiniRocket features with the fixed PCA bank, with a stopping rule set beforehand: keep it only if it beats
  PCA 26 d on the test hosts with a 95 % interval that excludes 0 at a similar false-alarm rate. Its features are harder to explain than PCA's.

## 12. Predictive maintenance: slow drifts, operators' tools and remaining life (2026-12-22)
[read] = relevant passages of the source read; [summary] = read through a model-generated summary; [snippet] = search extract only.

**What space operators use.**
- ATHMoS (DLR/GSOC, in operation since 2022) scores new data with **two models, one of a year and one of 30 days**, to separate sudden deviations
  from long-term drifts; it is semi-supervised, and engineers can mark a novelty as nominal ([SPAICE 2026](https://elib.dlr.de/231724/1/SPAICE26_Helmsauer_ATHMoS.pdf)) [read].
  Its on-board variant retrains after a second alert if the anomaly persists: for a real degradation, that would teach the fault to the model (our reading).
- AISHGO / SMAI (DLR, long-term monitoring still being integrated) has a separate layer for slow changes: statistics of the telemetry are fitted with linear and seasonal terms,
  and a KPSS test decides when the trend has broken ([SpaceOps 2025 #49](https://elib.dlr.de/218837/1/1762886178_49__09h2yhm1.pdf)) [read]. The passages read give no detection or false-alarm rates.
- ESA Novelty Detection: up to about two months of warning over limit alarms in a retrospective XMM test
  ([AI Magazine 2014](https://www.aaai.org/ojs/index.php/aimagazine/article/view/2553/2453)) [snippet].

**Closest experiment to ours.** [wind-thermal-nbm](https://github.com/kwwaleszczynski-del/wind-thermal-nbm) (personal repository, not peer reviewed) [summary]
injects drifts into real wind-turbine temperatures and watches them for 60 days with a CUSUM:
- +2 °C drifts are detected in 76 % (physical model), 86 % (gradient boosting) and 79 % (median of the other turbines); adding that median to the physical model raises it to 87 %.
- Weeks-long nominal wander limits every method, not daily noise. A fixed reference gives 7-13 false alarms per turbine-year; a trailing one about half,
  but its author warns that it partly absorbs faults that grow over months.

**Methods.**

| Line | Example | Unsupervised and online? | Use here |
|---|---|---|---|
| Fixed normal-behaviour model + CUSUM | fixed PCA, AR, regression | Yes | Base for changes over days |
| Trend test on daily medians | Mann-Kendall, 28 days | Yes | **Best on slow drifts here** (`REPORT.md` §7.12) |
| Reference from similar units or channels | fleet median (above) | Yes | Tested in `REPORT.md` §7.12: the gain comes from near-copies of the channel and disappears without them. Useful for sensor faults, not for physical degradation |
| Online change-in-slope tests | FLOC ([2503.05270](https://arxiv.org/html/2503.05270v1)) [summary]; FOCuS with AR(p) noise ([2607.19961](https://arxiv.org/abs/2607.19961)) [read], change in mean only as far as read | Yes | Cheap last stage on the residuals; FLOC assumes independent noise, which telemetry does not have |
| Learned health indicator | H-CDE ([2509.00639](https://arxiv.org/abs/2509.00639)) [read]: separates slow wear from fast operation with a monotonic state | Unsupervised; online use not checked | Needs operating inputs, and forces wear to be monotonic; later stage |
| Remaining life, pretrained | RULix ([2611.36076](https://arxiv.org/abs/2611.36076)) [read]: skill 0.22 with two failed units, against at most 0.09 for trained models | Needs a failure threshold or failed units | Not applicable: ESA-ADB has no failures |
| Remaining life with foundation-model embeddings | Chronos-2 ([2606.11990](https://arxiv.org/html/2606.11990v1)) [summary]; frozen Timestral 28M and TiRex-2 in RULix (skill 0.20-0.27 from 8 failed units, LSTM up to 0.46) [read] | No: needs repair or failure labels | Not applicable |

**Gap.** No benchmark was found that compares unsupervised online methods by detection delay on slow drifts. `scripts/bench_change_slow.py` measures it here: a trend test
on daily medians wins and the fixed PCA, the best over 7 days, does poorly.

**What it suggests for this project.**
1. Use two layers: a **fixed** reference for changes over days and a trend test over weeks (ATHMoS also uses two time scales).
2. Use a **peer-channel reference** only to check redundant sensors; it does not help with physical degradation (`REPORT.md` §7.12).
3. Retrain only after an operator confirms that the change is nominal.
4. Report time to a limit, not remaining life, until there are real failures.

## 13. Diagnosis, explanation and pattern recall at ESA and DLR (2026-12-23)
[read] = relevant passages of the source read; [summary] = read through a model-generated summary; [snippet] = search extract only.

**Nobody in the sources read automates "the cause is X" from telemetry alone.** What is described as useful is a short list of candidates
with evidence: what moved, what was commanded, what it resembles, and which channels deserve a look.

| System | What it tells the operator | What it needs | Reported evidence |
|---|---|---|---|
| **DrMUST**, ESA ([US8346505](https://patents.google.com/patent/US8346505B2/en)) [summary, first half] | Past periods with a similar shape (DTW), and parameters whose simple statistics are alike in all the anomalous periods but different in nominal ones | One or more anomalous periods and some nominal ones chosen by the engineer | A worked example on Venus Express; no rates in the part read |
| **SMAI**, ESA and DLR ([SpaceOps 2025 #49](https://elib.dlr.de/218837/1/1762886178_49__09h2yhm1.pdf)) [read] | Occurrences of a *signature* the operator defines from events, telecommands and telemetry; pattern matching (MASS, DTW); *context suggestion*: a classifier separates the time before the matches from other times and SHAP ranks the parameters | Signatures written by the operator | None; described as in operation inside WebMUST and ViDA |
| **AIIA**, same paper, ground stations [read] | Similar past incidents (always on display, at the users' request), a root-cause category by vote among the most similar ones, and an LLM assistant that cites its sources | An archive of written incident reports | Benchmarking under way; hallucination is still being reduced |
| **CausalAnomalies**, DLR ([CEAS Space J. 2026](https://elib.dlr.de/226984/1/s12567-026-00767-3.pdf)) [read] | Candidate root-cause parameters: those whose departure is not explained by their parents in a causal graph (PCMCI+, conditional z-scores) | 26 parameters picked by experts, 27 relations imposed by experts, further pruning by hand | F1 0.48 against 0.34 without the graph, on 17 candidates of 690 image acquisitions; about 3 significant candidates per anomaly |
| **AIKO and DLR** ([SpaceOps 2023 #336](https://publications.spaceops.org/2023/download_by_id.php?id=0336)) [read] | Parameters that are *not* yet alarming, ranked by prediction error, as possible origin | Nominal training data | The authors ask for further assessment |
| **ATHMoS relabelling** ([SpaceOps 2025 #217](https://elib.dlr.de/219575/1/SpaceOps25-Three_years_of_ATHMoS.pdf)) [read] | Under development: compare a detection with cases already reviewed and silence it if it is very similar | Labels given by engineers in ViDA | None yet |

- **A causal graph is fragile.** Changing 5 % of the edges (3 of 68) leaves an agreement of F1 0.47 in the anomalies and 0.37 in the root causes
  (same paper) [read]. The authors call the method "very sensitive to the correctness" of the graph. ESA-ADB is anonymised, so there is no
  engineering knowledge with which to correct one: we do not recommend building it on this data set.
- **Simple ranking is a strong rival outside space.** In RCAEval (microservices), BARO, which ranks by the largest departure from the median in IQR units,
  puts the right service first in 0.67 of the cases, against 0.32 for the best causal method shown ([2412.17015](https://arxiv.org/html/2412.17015v5)) [snippet].
  BARO and the benchmark share authors.
- **PCA contributions smear.** A healthy channel can look guilty when channels are correlated; reconstruction-based contributions reduce it without
  removing it ([S0005109809001277](https://www.sciencedirect.com/science/article/abs/pii/S0005109809001277),
  [S0009250913005502](https://www.sciencedirect.com/science/article/abs/pii/S0009250913005502)) [snippet]. Contributions say where the deviation shows, not where it starts.
- **From symptom to failure mode** the standard route is a table of failure modes and symptoms with confidence ratings (FMSA, ISO 13379-1) [snippet].
  It needs the FMECA of the spacecraft, which is not part of ESA-ADB.

## 14. Validation and deployment in the literature (2026-12-23)

**Validation.**
- CARE to Compare ([2404.10320](https://arxiv.org/html/2404.10320v2)) [summary] is the closest public benchmark with real faults: 95 cases of 36 wind turbines, one year of
  training each. It scores coverage, accuracy on normal data, false alarms per event and earliness, and an alarm needs about 12 h of persistent detections.
- A PCA calibrated in time order on that benchmark ([WES 2026-145](https://wes.copernicus.org/preprints/wes-2026-145/wes-2026-145.pdf), preprint) [read in part]: 5 of 18 anomalies detected in the held-out turbines, with
  4 false events. Its lead time counts only detected cases and is explicitly not a remaining-life estimate.
- On our data set, five detectors trained with labels or without them reach a full-channel F0.5 between 0.06 and 0.28 on Mission 2 ([2607.07335](https://arxiv.org/pdf/2607.07335)) [read in part]. It does not look at slow drifts.

**History and refitting.**
- ATHMoS: one year of data to start, because of seasons; the yearly model is refitted weekly without its own high-priority detections, and the monthly one daily [read].
- Wind turbines ([WES 2023](https://wes.copernicus.org/articles/8/893/2023/)) [read in part]: going from 6 to 2 months of healthy data barely matters in frequent regimes, hurts in rare ones and lowers the separation of
  faults. Refitting after every bearing replacement gave no clear improvement [summary].
- Refitting on a schedule can teach the fault to the model. The measures described are a gap between the training data and today, leaving out confirmed detections, and refitting after a
  verified repair rather than after a drift alarm ([2611.02251](https://arxiv.org/pdf/2611.02251), [ATHMoS](https://elib.dlr.de/219575/1/SpaceOps25-Three_years_of_ATHMoS.pdf)) [snippet; read]. Measured here (REPORT.md §7.19): for slow drifts, a PCA refitted with a 60-day gap was not measurably better than
  one fitted once, at any age up to 24 months.
- Normalising by operating condition mattered much more than the choice of detector in one sensor-integrity study (15-19 points against 0.09) ([PMC13604888](https://pmc.ncbi.nlm.nih.gov/articles/PMC13604888)) [snippet].

**Techniques that remain untested here**, in the order in which we would try them:
1. **Conditioning on the operating state** (telecommands, modes, eclipses, season). It attacks the false alarms that limit every slow-drift detector.
2. **Seasonal comparison with the same time last year.** It needs more than one year before the test; Mission 2 has 3.5 years, so it can be tested in part.
3. **Methods for non-stationary processes** (cointegration, slow feature analysis, canonical variate dissimilarity). They target small faults in signals that wander, the case where all
   detectors fail here; the results found are on simulated or chemical plants ([S0959152426000594](https://www.sciencedirect.com/science/article/abs/pii/S0959152426000594)) [snippet].
4. **Physical health indicators** per component (battery capacity, wheel friction). They need to know what each channel is, and ESA-ADB hides it.
More forecasting architectures are not on the list: sections 8 to 11 give no reason to expect a gain.

## 15. Measured on Mission 2 (2026-12-23)
Details and limits in `REPORT.md` §7.12 to §7.15.
- **ATHMoS-like monitor** (our version): 0.03 of the slow level ramps with the yearly model, against 0.30 for a Mann-Kendall trend test. Not recommended for this use.
- **Pattern matching of the DLR paper:** DTW is its best single matcher (top-1 0.80 on labelled events); the full ensemble gives 0.76. On real alarms DTW + APCA does not
  clearly beat comparing which channels move, and no threshold supports the claim "this has already happened".
- **Silencing repeated nominal alarms** (the idea of the ATHMoS relabelling, §13): with the plain best match it would hide 6 of 15 anomalies. It should not be automatic.
- **Refitting:** weekly on the latest data loses the drift; leaving out the latest 30-60 days avoids it.
