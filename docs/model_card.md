# ASTROVET Model Card

**Model Name:** ASTROVET TCE Catalog Baseline (E vs B/J)
**Version:** 0.1.0
**Date:** 2026-10-28
**Architecture:** Standardized tabular features, class-weighted logistic regression, and Platt calibration

---

## 1. Model Details

- **Developer:** ASTROVET Research & Engineering Team
- **Training Dataset:** `D:\Final Year Projet\tces_with_labels_v3.csv` (Astronet-Triage-v2 catalog of 24,926 Threshold-Crossing Events).
- **Source SHA-256:** `8c4412b073ac3fb02b8b8ee61be32d25d002cd569d4975f848cf8deddcadc1bb`
- **Trained Artifact:** `ASTROVET_data/artifacts/models/tce_e_vs_bj_classifier.joblib` (local run artifact; separate from the untrained hybrid fusion model).
- **Target Semantics:** Binary catalog triage, not planet identification:
  - Positive Class (1): `E`, periodic eclipsing signal (N=2,613). This category includes transiting planets and non-contact eclipsing binaries.
  - Negative Class (0): `B`, contact eclipsing binary (N=741), or `J`, junk/noise/systematics (N=15,803).
  - Excluded: `S`, single transit or incorrect period (N=275); `N`, inconclusive (N=154); and missing consensus label (N=5,340).
- **Partitioning:** 100% Group-Disjoint by Host Star (`TIC ID`) across Train (60%), Validation (15%), Calibration (10%), and Test (15%). Strictly verified zero host star overlap across all partition intersections.
- **Preprocessing:** `TabularFeaturePreprocessor` fitted strictly on the `train` partition (train medians for continuous features and `StandardScaler`). No test or calibration data was exposed during preprocessing.
- **Model Tuning:** Regularization parameter $C$ selected strictly on the `validation` partition based on PR-AUC ($C=10.0$).
- **Probability Calibration:** `PlattCalibrator` (logistic scaling) fitted strictly on the held-out `calibration` partition.
- **Test Evaluation:** Evaluated once on the untouched `test` partition (2,878 candidates across 2,873 host stars).

---

## 2. Test Set Evaluation Metrics

Evaluated on untouched test partition ($N=2,878$, Prevalence = 13.6%):
- **ROC-AUC:** `0.8901`
- **PR-AUC:** `0.5368`
- **Raw Brier Score:** `0.1417` $\rightarrow$ **Calibrated Brier Score:** `0.0825`
- **Raw Expected Calibration Error (ECE):** `0.2027` $\rightarrow$ **Calibrated ECE:** `0.0222` (order-of-magnitude calibration improvement)
- **Precision (at threshold 0.50):** `0.6069`
- **Recall (at threshold 0.50):** `0.4077`
- **F1 Score:** `0.4877`
- **Precision@10:** `0.5000` | **Precision@25:** `0.6000` | **Precision@50:** `0.6800`

---

## 3. Subgroup Performance & Physical Boundaries

- **Orbital Period:**
  - Short Period ($P < 3$ days): ROC-AUC = `0.7994`, PR-AUC = `0.5533`
  - Medium Period ($3 \le P < 15$ days): ROC-AUC = `0.8807`, PR-AUC = `0.5904`
  - Long Period ($P \ge 15$ days): ROC-AUC = `0.8790`, PR-AUC = `0.1296` (low prevalence, only 15 positives out of 969 candidates)
- **Transit Depth:**
  - Shallow ($< 500$ ppm): ROC-AUC = `0.8580`, PR-AUC = `0.1782`
  - Medium ($500 - 2,500$ ppm): ROC-AUC = `0.8454`, PR-AUC = `0.2151`
  - Deep ($\ge 2,500$ ppm): ROC-AUC = `0.8465`, PR-AUC = `0.6284`
- **Host Star Brightness:**
  - Bright Stars ($T_\text{mag} < 9$): ROC-AUC = `0.9174`, PR-AUC = `0.6227`
  - Faint Stars ($T_\text{mag} \ge 9$): ROC-AUC = `0.8613`, PR-AUC = `0.5034`

---

## 4. Scientific Safeguards & Data Discipline

1. **Host-Grouped Leakage Prevention:** All candidates for the same stellar host (`TIC ID`) are strictly grouped into the same partition. Zero cross-sector or multi-candidate leakage into test or calibration sets.
2. **Missing Stellar Values:** Missing stellar mass/radius values are represented by explicit missingness flags; imputation medians and scaling are fit only on training hosts.
3. **Target / Leakage Column Exclusion:** Identifier columns (`TIC ID`), human labeler annotations (`L1`–`L8`), notes, external split tags (`Split`), and temporal calendar boundaries (`Epoch`, `MinT`, `MaxT`, `Year`) are strictly excluded from predictive features.
4. **Disjoint Calibration:** E-versus-B/J probability calibration is fitted exclusively on an independent calibration partition. These calibrated values remain probabilities for the catalog label task only.
5. **Clear Scientific Scope:** The model estimates E versus B/J from catalog summary parameters only. E is not a planet disposition; this artifact is blocked from planet-vetting inference and is not the ASTROVET hybrid fusion model.

The dataset and taxonomy are documented by [Zenodo record 7411579](https://zenodo.org/records/7411579) and [Tey et al. (2023)](https://doi.org/10.3847/1538-3881/acad85). Tey et al. state that Astronet-Triage-v2 does not distinguish eclipsing binaries from transiting planets.

---

## 6. SSL + Physics Fusion Research Head (separate model)

- **Artifact:** `ASTROVET_data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion/astrovet_ssl_physics_fusion_research.joblib`
- **Target:** CP/KP TOI dispositions versus FP/FA; PC/APC/unset are excluded. This is a selected follow-up cohort, not a representative sample of all TESS targets.
- **Inputs:** 16-dimensional embedding from the real-data self-supervised encoder plus 11 physics/missingness features from the same feature-vector builder used by FITS upload inference. ExoMiner catalog score is deliberately omitted.
- **Cohort:** 1,771 real matched light curves from the 1,782-event hard-label cohort; 11 events without a matching downloaded FITS are audited and excluded.
- **Partitions:** Host-grouped and held out by TIC; after FITS availability filtering: 1,061 train, 270 validation, 177 calibration, 263 test events. Feature scaling is fit on train only; C is chosen on validation; Platt calibration is fit on calibration; test remains untouched.
- **Test results:** ROC-AUC `0.7768`, PR-AUC `0.8251` at test prevalence `0.5817`; raw Brier `0.1909`, ECE `0.0882`; calibrated Brier `0.1903`, ECE `0.0510`. At calibrated-score threshold 0.5: precision `0.7074`, recall `0.8693`, F1 `0.7801`.
- **Interpretation:** The calibrated output is a selected-TOI-cohort planet-like score, not a population-wide planet probability, statistical validation, or autonomous disposition. Always retain human review and test broader independent sectors/pipelines before making generalization claims.
- **Audit:** Feature failures, source/checkpoint hashes, split IDs and full metrics are stored beside the artifact. Rebuild with `scripts/train_ssl_physics_fusion.py`; launch the explicit dashboard path with `scripts/start_dashboard_with_trained_model.ps1`.

## 7. Full QLP Train-Host SSL Run (2026-10-30)

This is a separate, newer checkpoint and matching fusion head. The artifacts are local outputs and are not committed to Git because they depend on the downloaded FITS archive and local cohort files.

- **Unlabeled SSL input:** 11,511 QLP FITS files from `D:\Final Year Projet\ASTROVET_data\LC_train_hosts`, covering 11,487 unique TIC hosts in the `train` partition of the dataset host-split manifest. All 11,511 files were opened; 0 were skipped. Preprocessing yielded 1,171,623 normalized views, and the encoder trained for five epochs on CPU (batch size 16).
- **SSL loss:** Total `0.765910` at epoch 1 and `0.760074` at epoch 5; reconstruction `0.746607` to `0.741920`; view consistency `0.038607` to `0.036308`.
- **FITS warning:** Astropy warned that `hlsp_qlp_tess_ffi_s0039-0000000280867169_tess_v01_llc.fits` was 2,208 bytes shorter than its header's expected file length. It was parsed and included; the extractor recorded no skipped files. Review that source file if strict archive-integrity validation is required.
- **Encoder artifact:** `D:\Final Year Projet\ASTROVET_data\artifacts\models\ssl_encoder_all_qlp_trainhosts_20261030.npz`; SHA-256 `3182a913ce9cae3219f30c12ed1986a7f545793db075da251ee3900c28135ca6`.
- **Matching fusion head:** `D:\Final Year Projet\ASTROVET_data\artifacts\models\planet_disposition_prototype\ssl_physics_fusion_all_qlp_20261030\astrovet_ssl_physics_fusion_research.joblib`. Its checkpoint fingerprint was checked against the encoder before use.
- **Labeled cohort handling:** The original 1,782-event cohort had 20 validation/calibration/test hosts whose unlabeled curves were present in SSL pretraining (4 validation, 9 calibration, 7 test). All labeled events for those 20 held-out hosts were excluded before fitting/evaluation. The resulting 1,762-event cohort produced 1,751 feature rows; 11 rows had no matching FITS in the download manifest and were audited. Held-out host partitions have zero overlap with the SSL pretraining hosts.
- **Partitions after FITS extraction:** Train: 1,061 events / 1,033 hosts; validation: 266 / 256; calibration: 168 / 163; test: 256 / 251.
- **Held-out test metrics:** ROC-AUC `0.8039`; PR-AUC `0.8377` at test prevalence `0.5781`. Raw Brier `0.1819` and ECE `0.0983`; calibrated Brier `0.1795` and ECE `0.0825`. At calibrated-score threshold 0.50: precision `0.7322`, recall `0.9054`, F1 `0.8097` (confusion matrix `[[59, 49], [14, 134]]`).
- **Interpretation and limits:** These metrics describe the held-out portion of a selected TOI follow-up cohort. The calibrated output is not a population-wide planet probability or confirmation. The SSL encoder learns representations from unlabeled light-curve views; the labeled fusion head performs the CP/KP versus FP/FA vetting. Independent validation across broader targets, sectors, and pipelines is still needed.
- **Run artifacts:** The output directory also contains the feature-failure audit, cohort and split manifests, loss/provenance metadata, and evaluation JSON. Use `scripts/start_dashboard_with_all_qlp_model.ps1` to select this encoder/head pair while keeping the previous dashboard model available.


---

## 8. Frozen Multi-Modal Fusion Model: Test Evaluation with 95% Bootstrap Confidence Intervals

**Artifact:** `artifacts/models/fusion_classifier.joblib` (SHA-256 verified)
**Encoder Checkpoint:** `artifacts/models/ssl_encoder_trainhosts_v1.npz` (SHA-256 `ba0dc5ddb06429b947d67de5a73797fbb7025d1b8c7f7fdb58051fb276cb8606`)
**Test Partition:** Existing host-disjoint test split ($N=263$ events across 258 unique host stars; prevalence 58.17%). A fresh host-group bootstrap recheck is available at `artifacts/reports/frozen_model_host_bootstrap_v2.json`; it does not establish historical label blindness.

### Bootstrap 95% Confidence Intervals (1,000 Resamples)

| Metric | Mean Point Estimate | Median | 95% Confidence Interval |
|---|---|---|---|
| **ROC-AUC** | **0.7770** | 0.7765 | **[0.7210 – 0.8288]** |
| **PR-AUC** | **0.8272** | 0.8300 | **[0.7629 – 0.8774]** |
| **Brier Score** | **0.1899** | 0.1897 | **[0.1718 – 0.2093]** |
| **Expected Calibration Error (ECE)** | **0.0841** | 0.0827 | **[0.0525 – 0.1232]** |
| **Precision (@ threshold 0.5)** | **0.7088** | 0.7097 | **[0.6393 – 0.7744]** |
| **Recall (@ threshold 0.5)** | **0.8683** | 0.8687 | **[0.8105 – 0.9188]** |
| **F1 Score (@ threshold 0.5)** | **0.7800** | 0.7808 | **[0.7257 – 0.8292]** |

### Decision Threshold Sweep ($\tau \in [0.2, 0.8]$)

| Threshold ($\tau$) | Precision | Recall | F1 Score | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|
| **0.2** | 0.5961 | 0.9935 | 0.7451 | 152 | 103 | 7 | 1 |
| **0.3** | 0.6298 | 0.9673 | 0.7629 | 148 | 87 | 23 | 5 |
| **0.4** | 0.6728 | 0.9542 | 0.7892 | 146 | 71 | 39 | 7 |
| **0.5 (Default)** | 0.7074 | 0.8693 | 0.7801 | 133 | 55 | 55 | 20 |
| **0.6** | 0.7692 | 0.6536 | 0.7067 | 100 | 30 | 80 | 53 |
| **0.7** | 0.8472 | 0.3987 | 0.5422 | 61 | 11 | 99 | 92 |
| **0.8** | 0.9688 | 0.2026 | 0.3351 | 31 | 1 | 109 | 122 |

### Subgroup Performance

- **Shallow Transits ($< 1000$ ppm):** ROC-AUC `0.7453`, PR-AUC `0.7790`, Precision `0.6341`, Recall `0.7879`
- **Deep Transits ($\ge 1000$ ppm):** ROC-AUC `0.7857`, PR-AUC `0.8377`, Precision `0.7279`, Recall `0.8917`
- **Short Duration ($< 2.5$ h):** ROC-AUC `0.7906`, PR-AUC `0.8227`, Precision `0.6829`, Recall `0.8889`
- **Long Duration ($\ge 2.5$ h):** ROC-AUC `0.7688`, PR-AUC `0.8309`, Precision `0.7264`, Recall `0.8556`
- **Moderate SNR ($< 15$):** ROC-AUC `0.6917`, PR-AUC `0.7055`, Precision `0.5769`, Recall `0.7895`
- **High SNR ($\ge 15$):** ROC-AUC `0.8162`, PR-AUC `0.8696`, Precision `0.7574`, Recall `0.8957`

### Independent Non-TOI Cohort Blocker Disclosure

In accordance with strict scientific validation protocols, this evaluation is reported exclusively on the held-out host-disjoint test partition of the TOI disposition cohort. An independent, blinded ground-truth exoplanet catalog outside the NASA TOI follow-up program is currently unavailable in the offline environment. The calibrated score must be understood as a ranking score relative to the TOI follow-up distribution, not an absolute population-wide planet probability. Human review remains required for all candidates.


### Latest Host-Cluster Bootstrap Recheck (2026-11-30)

The frozen model was re-evaluated with 1,000 host-cluster resamples and no refitting. There were 263 test events from 258 hosts, 153 positive and 110 negative. Point estimates: ROC-AUC 0.7768, PR-AUC 0.8251, precision 0.7074, recall 0.8693, F1 0.7801, Brier 0.1903, ECE 0.0510. ECE bootstrap mean was 0.0842 [95% interval 0.0522–0.1213], showing finite-sample bias. See `artifacts/reports/frozen_model_host_bootstrap_v2.json` for intervals and provenance. This is a selected TOI cohort, not an independently blinded validation.

## Score provenance in comparisons

Record whether an ExoMiner++ score came from the published reference catalog or a container run. Report unavailable scores as missing and give the sample count used in any comparison.

## Catalog coverage in baseline comparisons

Report the fraction of evaluated candidates with a matching baseline score. When calculating paired metrics, evaluate both scores on the same matched candidates and report how many were excluded because a score or match was unavailable.
