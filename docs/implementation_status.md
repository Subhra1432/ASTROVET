# ASTROVET Implementation Status

**Last audited:** 2026-11-30
**Status:** Core pipeline implemented; broader scientific validation remains open. Local engineering checks and four real-file HTTP/CLI parity runs passed.

---

## 1. Operational Capabilities

- **Automated CI/CD:** Restored GitHub Actions workflow (`.github/workflows/python-app.yml`) running Python 3.11, flake8 linting, and pytest. Local GitHub Actions workflow is configured. The latest completed local full-suite run recorded 77 passed; the current changes still require a clean full-suite rerun. GitHub Actions has not been verified on a pushed commit.
- **Multi-Pipeline FITS Ingestion:** Automated detection, parsing, and quality filtering for both NASA Ames SPOC (120-second cadence, `PDCSAP_FLUX`) and MIT QLP (10-minute/30-minute cadence, `KSPSAP_FLUX`).
- **Segmented Normalization & Detrending:** Preserves shallow transit signals across telemetry gaps and momentum dumps via robust segment-median scaling and transit-masked Savitzky-Golay polynomial detrending.
- **Dual Periodicity Search:** Automated Box Least Squares (BLS) and Transit Least Squares (TLS) periodicity search with harmonic and ephemeris verification.
- **Physics Diagnostics:** Automated approximate limb-darkened transit model fitting, odd-even transit depth consistency test, secondary eclipse search, and diagnostic visualization plotting.
- **Self-Supervised Learning (SSL) Representations:** Vectorized 16-dimensional convolutional autoencoder representation extracted from normalized phase-folded transit views (`ssl_encoder_trainhosts_v1.npz`).
- **Multi-Modal Fusion Model:** Late fusion classifier (`artifacts/models/fusion_classifier.joblib`) combining 11 physics diagnostics and 16 SSL embeddings with Platt probability calibration.
- **Interactive Web Dashboard:** Clean, user-friendly browser interface (`http://127.0.0.1:8080`) supporting single-action drag-and-drop FITS upload, candidate vetting, TESS pixel preview rendering, and downloadable Markdown evidence reports.
- **NASA ExoMiner++ Baseline:** Integrated against official NASA release tag `v1.0.0` (commit `d877a23`). Differentiates published catalog reference matching (`CATALOG`) from live Docker container inference (`CONTAINER_PROCESS`).

---

## 2. Measured Experimental Evidence

### A. Real SPOC and QLP FITS Ingestion Parity
- Four real-file browser HTTP endpoint versus CLI checks passed: two SPOC (S23, S52) and two QLP (S39). They compare score, calibration, triage, baseline, physics diagnostics, explanation, saved report, and plot downloads.
- Reproducible commands and JSON evidence are in `scripts/validate_browser_cli_parity.py` and ignored local outputs under `artifacts/reports/parity_*.json`. Groq and pixel-image retrieval are disabled in this check. Earlier five-file ingestion examples are historical runs, not five parity checks.

### B. Transit Injection-and-Recovery Benchmark (120 Trials)
- A paired before/after experiment records 60 injections on one observed SPOC light curve and 60 on controlled white noise. All are synthetic validation fixtures.
- Blind BLS recovery was 60% overall (33.3% observed SPOC; 86.7% controlled). Mean blind depth retention was 83.7%; with known-ephemeris transit masking, mean retention was 100%.
- Recovery requires period and observed transit-window agreement, at least two observed events, SNR >= 5, and no matching peak in the uninjected control. This stricter benchmark supersedes the older 92.28% result, whose period-only rule could count the pre-existing transit.

### C. Frozen Multi-modal Fusion Model Test Set Evaluation (263 Events, 258 Host Stars)
- **Partitions:** 100% Group-Disjoint by Host Star (`TIC ID`); zero leakage from train, validation, or calibration.
- **ROC-AUC:** **0.7768** [host bootstrap 95% CI: 0.7162 – 0.8314]
- **PR-AUC:** **0.8251** [host bootstrap 95% CI: 0.7604 – 0.8777]
- **Calibrated Brier Score:** **0.1903** [host bootstrap 95% CI: 0.1722 – 0.2108]
- **Expected Calibration Error (ECE):** **0.0510** point estimate [host bootstrap 95% CI: 0.0522 – 0.1213; finite-sample bias visible]
- **At Review Operating Point $\tau = 0.5$:** Precision **70.74%** [host bootstrap 95% CI: 64.00% – 77.32%], Recall **86.93%** [95% CI: 81.63% – 92.11%], F1 **78.01%** [95% CI: 73.04% – 82.82%].

---

## 3. Completed Priority Work

1. **Local Checkout Reconciliation:** Local working tree synchronized with upstream `origin/main` commit `d22a1b2`. Uncommitted report documents preserved.
2. **GitHub Actions & Test Fix:** Restored `.github/workflows/python-app.yml` and resolved SSL checkpoint auto-resolution for fusion model loading. The previous run had 77 passing tests; a current rerun is pending.
3. **Upload Workflow Validation:** Validated with multiple real SPOC and QLP FITS files across sectors 8, 23, 39, and 52. Confirmed flux scale agnosticism and error handling.
4. **Transit Injection-and-Recovery Benchmark:** Paired 120-run benchmark is recorded in the local ignored artifact `artifacts/reports/injection_recovery_paired_v2.json`; rerun with `scripts/evaluate_injection_recovery.py`.
5. **Frozen Model Evaluation with Confidence Intervals:** Computed bootstrap 95% CIs, operational decision threshold sweeps, and subgroup performance. Documented in `artifacts/reports/frozen_model_test_evaluation.md`.
6. **ExoMiner Comparison Distinction:** Updated UI and reporting logic to explicitly distinguish catalog reference matching (`CATALOG`) from live container execution (`CONTAINER_PROCESS`).
7. **Documentation Updates:** `README.md`, `docs/validation_results.md`, `docs/implementation_status.md`, and `docs/model_card.md` synchronized with code and measured evidence.

---

## 4. Known Boundaries & Limitations

- **Selected-Cohort Calibration Scope:** The calibrated planet-like score is calibrated strictly on the selected NASA TOI follow-up sample. It is **not** an unconditional probability of planet occurrence across unvetted field stars.
- **Independent Cohort Blocker:** An independent, blinded ground-truth exoplanet cohort outside the TOI follow-up program is currently unavailable in the offline environment. In adherence to scientific anti-hallucination standards, no synthetic cohorts were fabricated.
- **Docker Container Resource Requirements:** Official NASA ExoMiner Docker container requires significant host RAM ($\ge 16$ GB) and cannot run if Docker is stopped. When container execution is unavailable, ASTROVET falls back cleanly to the published SPOC catalog reference.
- **Human Review Safeguard:** ASTROVET is a candidate-prioritization aid for human review. High scores are **not** planet confirmations, and human vetting remains mandatory.

## Dashboard smoke check

Start the dashboard and upload a known-good light curve. Check that the candidate identifier, folded transit, and diagnostic report are available. Run the CLI on the same input and record any differences in diagnostics or model configuration.

## Comparing dashboard and CLI results

Use the same input file, checkpoint, and candidate metadata for both runs. Compare numerical diagnostics field by field and record any difference with its units and tolerance. Check the evidence report before treating differences in labels or rounding as model changes.
