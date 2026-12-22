# ASTROVET Validation & Experimental Evidence Report

**Last updated:** 2026-11-30
**Scope:** Measured experimental evidence covering upload workflow across real SPOC/QLP FITS, transit injection-and-recovery benchmarking, held-out frozen model evaluation with 95% bootstrap confidence intervals, and baseline integration behavior.

---

## 0. Latest Reproducible Rechecks (2026-11-30)

This section supersedes older conflicting summary figures below where noted. Local evidence files are ignored by Git and remain on this machine.

- **Browser HTTP endpoint vs CLI:** Four observed inputs passed: SPOC TIC 390651552/S23 and TIC 154741689/S52; QLP TIC 280867169/S39 and TIC 250858927/S39. Each run compared raw/calibrated scores, triage, baseline, physics diagnostics, explanation, saved Markdown report, and PNG downloads. Inputs include non-finite/quality-rejected readings and different flux scales. Reproduce with `py -3.11 scripts/validate_browser_cli_parity.py --fits <file> --candidate-id <TIC-planet-sector> --output artifacts/reports/parity.json`. This tests the upload HTTP handler, not a human-operated rendered browser. Groq and pixel-image retrieval are disabled.
- **Paired injection experiment:** `scripts/evaluate_injection_recovery.py` ran 120 validation-only cases. Blind BLS new-signal recovery was 60% overall (33.3% on one observed SPOC baseline; 86.7% on controlled white noise). Mean blind depth retention: 83.7%. Transit-protected known-ephemeris detrending retained 100% mean depth. This is one observed host plus a controlled baseline, not survey-wide completeness. The previous benchmark’s period-only recovery rule could credit a native signal, so its 92.28% retention and 71.7% recovery figures should be treated as superseded.
- **Frozen model recheck:** The existing selected-TOI test features have 263 events across **258** host stars; host bootstrap, 1,000 resamples, threshold .5: accuracy .7148 [.6591,.7701], balanced accuracy .6846 [.6298,.7382], ROC-AUC .7768 [.7162,.8314], average precision .8251 [.7604,.8777], precision .7074 [.6400,.7732], recall .8693 [.8163,.9211], F1 .7801 [.7304,.8282], and Brier .1903 [.1722,.2108]. Labels are CP/KP (confirmed/known planet) versus FP/FA (false positive/false alarm). This is a selected follow-up cohort and cannot establish blinded external generalization.
- The machine-readable provenance is in `artifacts/reports/parity_*.json`, `injection_recovery_paired_v2.json`, and `frozen_model_host_bootstrap_v3.json`. The model recheck script verifies source artifact hashes and host partitions but cannot establish that labels were never inspected historically.

---

## 1. Automated Test Suite & CI

- **GitHub Actions Workflow:** Restored `.github/workflows/python-app.yml` configured for Python 3.11 with flake8 linting and pytest.
- **Repository Test Suite:** **81 passed, 0 failed, 1 optional-dependency warning, 4 subtests passed in 26.93s** (Python 3.11). Blocking flake8 checks: 0 findings. `git diff --check`: clean.
- **Coverage:** Ingestion, FITS parsing/validation, quality filtering, segmented normalization, BLS/TLS periodicity search, physics diagnostics, SSL encoder, fusion model, report generation, baseline adapters, and REST/HTML dashboard UI.

---

## 2. Real SPOC and QLP Upload Workflow Validation

Tested across real NASA TESS SPOC and MIT QLP FITS files:

| Pipeline | Target / Sector | Source File | Valid Cadences | Retention | ASTROVET Raw Score | Calibrated Score | NASA Baseline |
|---|---|---|---:|---:|---:|---:|---|
| **SPOC** | TIC 390651552, S23 | `tess_s0023_390651552_spoc_lc.fits` | 13,167 | 68.30% | 0.6116 | 0.6563 (65.6%) | 0.999 (Catalog match) |
| **SPOC** | TIC 154741689, S52 | `tess_154741689_s52.fits` | 17,458 | 95.15% | 0.0480 | 0.1142 (11.4%) | 0.803 (Catalog match) |
| **SPOC** | TIC 1003831, S8 | `...1003831-0136-s_lc.fits` | 12,907 | 72.70% | 0.6559 | 0.6892 (68.9%) | 0.972 (Catalog match) |
| **QLP** | TIC 280867169, S39 | `...280867169_tess_v01_llc.fits` | 3,962 | 86.21% | 0.9707 | 0.9540 (95.4%) | 0.000 (Catalog false positive) |
| **QLP** | TIC 250858927, S39 | `...250858927_tess_v01_llc.fits` | 4,124 | 89.70% | 0.0497 | 0.1172 (11.7%) | None (Target not in catalog) |

- **Flux Scale Agnosticism:** SPOC files ($10^3\text{--}10^5\text{ e}^-/\text{s}$) and QLP files ($\approx 1.0$ normalized) are processed seamlessly via segment-median scaling.
- **Cadence Attrition & Quality Filtering:** Quality flags correctly remove momentum dumps, thruster firings, and earth/moon stray light while preserving valid science cadences.
- **Rejection Guards:** Malformed FITS, non-FITS extensions, empty payloads, and files exceeding 50 MB fail closed with descriptive HTTP status codes.

---

## 3. Transit Injection-and-Recovery Evaluation

**Current Benchmark (2026-11-30, supersedes earlier run below):**
- **Script:** `scripts/evaluate_injection_recovery.py`
- **Artifact:** `artifacts/reports/injection_recovery_paired_v2.json`
- **Classification:** **SYNTHETIC VALIDATION FIXTURES ONLY** (never presented as observed exoplanets)
- **Trials:** 120 paired before/after cases (60 on one observed SPOC light curve, 60 on controlled white noise).
- **Blind BLS New-Signal Recovery:** **60.0%** overall (**33.3%** observed SPOC; **86.7%** controlled white noise). Recovery requires period and observed transit-window agreement, at least two observed events, SNR $\ge$ 5, and no matching peak in the uninjected control.
- **Depth Retention:** **83.7%** mean blind depth retention; **100%** mean retention with known-ephemeris transit-masked detrending.

### Superseded Earlier Run (Historical Reference Only)
> **Notice:** The earlier `scratch/run_injection_recovery_eval.py` numbers below used a period-only recovery rule that could credit a pre-existing native transit. They are retained solely for audit history and are **superseded** by the 2026-11-30 paired benchmark above (and Section 0).

**Legacy Benchmark Suite:** `scratch/run_injection_recovery_eval.py`
**Legacy Report Artifacts:** `artifacts/reports/injection_recovery_evaluation.json`, `artifacts/reports/injection_recovery_evaluation.md`

Evaluated 120 synthetic transit injection trials across two noise regimes:
1. **Real Flight TESS SPOC Baseline** (TIC 390651552, Sector 23): Natural 736.5 ppm RMS stellar/instrumental noise, downlink gaps, and momentum dump breaks.
2. **Controlled Synthetic Baseline**: 300 ppm Gaussian white noise with a 1.0-day simulated downlink gap.

### Aggregate Results (120 Trials)
- **Mean Depth Retention Ratio:** **0.9228 (92.3%)**
- **Median Depth Retention Ratio:** **0.9896 (99.0%)**
- **Overall Blind Detection Rate (SNR $\ge$ 5, $\Delta P \le 3\%$):** **71.7%**
  - Controlled synthetic baseline: **95.0%** detection rate, **0.9823** depth retention
  - Real flight SPOC baseline: **48.3%** detection rate (noise-floor limited at 200–500 ppm), **0.8637** depth retention

### Performance by Transit Depth

| Injected Depth | Trials | Mean Depth Retention | Retention Std Dev | Blind Recovery Rate |
|---|---|---|---|---|
| **200 ppm** (Ultra-shallow) | 24 | 0.8705 (87.1%) | $\pm 0.4602$ | 50.0% |
| **500 ppm** (Shallow) | 24 | 0.8613 (86.1%) | $\pm 0.3178$ | 62.5% |
| **1000 ppm** (Sub-Saturn) | 24 | 0.9268 (92.7%) | $\pm 0.1659$ | 70.8% |
| **2500 ppm** (Jupiter-class) | 24 | 0.9705 (97.1%) | $\pm 0.0665$ | 87.5% |
| **5000 ppm** (Deep transit) | 24 | 0.9852 (98.5%) | $\pm 0.0332$ | 87.5% |

### Performance by Duration
- **1.0 hour (Short):** 0.9964 (99.6%) retention, 72.5% recovery rate.
- **2.5 hours (Nominal):** 0.8579 (85.8%) retention, 67.5% recovery rate.
- **4.0 hours (Extended):** 0.9143 (91.4%) retention, 75.0% recovery rate.

---

## 4. Frozen Multi-modal Fusion Model Test Set Evaluation

**Model Artifact:** `artifacts/models/fusion_classifier.joblib`
**Evaluation Report:** `artifacts/reports/frozen_model_host_bootstrap_v3.json`
**Test Partition:** selected TOI test hosts from `planet_fusion_features.npz` and `astrovet_ssl_physics_fusion_splits.json`; host-disjoint split, 1,000 host-cluster bootstrap resamples.

Evaluated on **263 candidate events from 258 host stars** (153 CP/KP, 110 FP/FA). The operating threshold is 0.50 and was not tuned on this test set. The positive class is confirmed/known-planet disposition; the negative class is false-positive/false-alarm disposition. This is still a selected TOI follow-up cohort, not an independent random sample of all TESS candidates.

| Metric | Point estimate | 95% host-bootstrap interval |
|---|---:|---:|
| Accuracy | 0.7148 | [0.6591, 0.7701] |
| Balanced accuracy | 0.6846 | [0.6298, 0.7382] |
| ROC-AUC | 0.7768 | [0.7162, 0.8314] |
| Average precision (PR-AUC) | 0.8251 | [0.7604, 0.8777] |
| Precision at 0.50 | 0.7074 | [0.6400, 0.7732] |
| Recall at 0.50 | 0.8693 | [0.8163, 0.9211] |
| F1 at 0.50 | 0.7801 | [0.7304, 0.8282] |
| Brier score (lower is better) | 0.1903 | [0.1722, 0.2108] |
| Expected calibration error (ECE) | 0.0510 | [0.0522, 0.1213] |

All values above are from `artifacts/reports/frozen_model_host_bootstrap_v3.json`, calculated from the frozen model's held-out predictions. ECE can vary substantially with finite samples and bootstrap resampling, so report its point estimate and interval together rather than as a definitive calibration claim. The confusion matrix at threshold 0.50 (recorded-label rows, predicted-label columns, label order FP/FA then CP/KP) is `[[55, 55], [20, 133]]`. Of 110 recorded false alarms, 55 were correctly identified and 55 were flagged planet-like (50.0% each). Of 153 recorded known planets, 133 were flagged planet-like (86.9%) and 20 were missed (13.1%). These are selected-cohort test results, not outcomes for new uploads.

### Independent External Cohort Blocker Disclosure
An independent, blinded, ground-truth-labeled exoplanet candidate catalog outside the NASA TOI follow-up program is currently unavailable in the offline environment. Astronet-Triage-v2 TCE labels (`E` vs `B`/`J`) reflect periodic eclipsing signal geometry vs junk/contact binaries and do not identify confirmed planets. Following scientific integrity protocols, no synthetic benchmarks are fabricated to simulate external cohorts.

---

## 5. NASA ExoMiner++ Baseline Integration

- **Execution Distinction:** ASTROVET explicitly differentiates published catalog lookup (`CATALOG`) from live container execution (`CONTAINER_PROCESS`).
- **Default Catalog Lookup:** Fast, zero-overhead matching against official NASA ExoMiner++ SPOC S1–S67 reference tables (`exominer_s1s67_catalog.csv`).
- **Docker Container Integration:** Pinned to official NASA image digest `ghcr.io/nasa/exominer@sha256:1b7ffac9db8afe1787ec9a0464ed8cc16ab91b7a280e6e824c27e3a121b0c6e9`.
- **Limitation Handling:** If Docker is not running or runs out of host memory, the dashboard explicitly reports: *"Docker is not available right now, so the NASA container comparison could not run."* A missing score is never fabricated as 0.50 or assumed.

---

## 6. Research Paper and Documentation Figures

The figure generator writes vector PDF files for paper submission and 300 dpi PNG files for documents and slides to `artifacts/reports/research_figures/`. These generated artifacts are local evaluation outputs; regenerate them from the recorded evaluation inputs rather than treating them as hand-edited source files.

```powershell
$features = "D:\Final Year Project\ASTROVET_data\artifacts\models\planet_disposition_prototype\ssl_physics_fusion"
py -3.11 scripts/evaluate_frozen_model.py --model artifacts/models/fusion_classifier.joblib --features "$features\planet_fusion_features.npz" --splits "$features\astrovet_ssl_physics_fusion_splits.json" --feature-audit "$features\planet_fusion_feature_audit.json" --output artifacts/reports/frozen_model_host_bootstrap_v3.json --resamples 1000 --seed 42
py -3.11 scripts/plot_research_performance.py --features "$features\planet_fusion_features.npz" --splits "$features\astrovet_ssl_physics_fusion_splits.json"
py -3.11 scripts/plot_additional_research_figures.py --features "$features\planet_fusion_features.npz" --splits "$features\astrovet_ssl_physics_fusion_splits.json"
py -3.11 scripts/plot_training_data_learning_curve.py --features "$features\planet_fusion_features.npz" --splits "$features\astrovet_ssl_physics_fusion_splits.json" --repeats 10 --seed 42
```

| Figure | What it shows | Evidence scope |
|---|---|---|
| `astrovet_model_performance` | ROC curve with a 95% pointwise host-bootstrap band; precision-recall curve with average-precision interval; calibration plot with Wilson intervals and bin counts; confusion matrix | Frozen classifier on the selected TOI held-out test cohort; labels are CP/KP versus FP/FA. See the JSON sidecar and bootstrap report for metrics and intervals. |
| `model_metric_confidence_intervals` | Point estimates and 95% host-bootstrap intervals for discrimination, thresholded classification, and probability error metrics | 263 candidate events from 258 host stars; interval estimates resample hosts. ECE is sensitive to finite sample size, so its point estimate and bootstrap interval can differ. |
| `threshold_tradeoff` | Precision, recall, and F1 across thresholds, with the 0.50 operating point marked. Precision stops where thresholds flag no candidates. | Same held-out selected-TOI cohort; descriptive trade-off, not an independently optimized threshold. |
| `confusion_matrix_class_rates` | Confusion matrix counts and within-class proportions at threshold 0.50 | Same held-out cohort; labels are confirmed/known planet dispositions versus false-positive/false-alarm dispositions. |
| `training_data_learning_curve` | Training and validation average precision and ROC-AUC, plus validation accuracy and balanced accuracy, as labeled training data increases | Uses 10 host-stratified subsets at each size from the original 1,033-host/1,061-event training partition. The fixed validation partition was previously used to select C, so this is a development diagnostic, not an independent estimate. SSL embeddings stay frozen; this is supervised-head data scaling, not encoder epoch history. |
| `injection_recovery_by_depth` | Blind BLS recovery and transit-depth retention for injected signals at several depths | 120 synthetic injection trials: one observed SPOC light curve plus controlled white-noise cases. Not a TESS-wide completeness estimate. |
| `injection_recovery_period_duration` | Recovery rate across injected orbital periods and durations, with trial count per cell | Same limited synthetic injection set; cells pool depths and noise regimes. Use as a diagnostic illustration only. |

For the selected TOI test cohort, the recorded host-bootstrap report gives accuracy 0.7148 (95% interval 0.6591–0.7701), balanced accuracy 0.6846 (0.6298–0.7382), ROC-AUC 0.7768 (0.7162–0.8314), average precision 0.8251 (0.7604–0.8777), precision 0.7074 (0.6400–0.7732), recall 0.8693 (0.8163–0.9211), and F1 0.7801 (0.7304–0.8282) at threshold 0.50. Report cohort size, host-disjoint split policy, and CP/KP versus FP/FA label definition alongside these values. These results describe the available selected TOI cohort; they do not establish performance on all TESS observations.

## Reproducing a validation run

Record the commit, model checkpoint, cohort definition, and command. Include the evaluation threshold and sample counts alongside each reported metric so later runs can be compared on the same basis.

## Interpreting injection recovery

Report the number of injected and recovered signals by depth or period bin, along with the recovery criterion. Recovery rates describe sensitivity under the chosen injection conditions. Report false-positive performance separately using examples without injected transits.
