# ASTROVET Project Context Dossier

**Prepared:** 2026-12-11  
**Repository:** `ASTROVET` (`pyproject.toml` version `0.1.0`)  
**Project Status:** Completed (as confirmed by the project owner); this dossier records verified code, configuration, saved artifacts, and observed validation evidence in the workspace as source material for a 130+ page academic project report.

> [!IMPORTANT]
> **Scientific Scope Statement:** ASTROVET is an exoplanet candidate-vetting, prioritization, and human-review support system for NASA TESS light-curve data. It does **not** confirm exoplanets. A high score is not planet confirmation, and a low score is not proof of absence (`src/astrovet/explain/report.py:5-7`; `src/astrovet/ui/static/index.html:694-695`).

---

## Table of Contents

- [A. Project Identity and Objectives](#a-project-identity-and-objectives)
- [B. Repository Map](#b-repository-map)
- [C. Data Inventory and Provenance](#c-data-inventory-and-provenance)
- [D. Implemented End-to-End Workflow](#d-implemented-end-to-end-workflow)
- [E. Model and Training Details](#e-model-and-training-details)
- [F. Evaluation and Research Figures](#f-evaluation-and-research-figures)
- [G. Software and Deployment](#g-software-and-deployment)
- [H. User Interface and User-Facing Outputs](#h-user-interface-and-user-facing-outputs)
- [I. Verification and Reproducibility Evidence](#i-verification-and-reproducibility-evidence)
- [J. Security, Ethics, and Scientific Limitations](#j-security-ethics-and-scientific-limitations)
- [K. Completion Status](#k-completion-status)
- [L. Academic Report Preparation Plan (130+ Pages)](#l-academic-report-preparation-plan-130-pages)
- [Details Not Verified](#details-not-verified)
- [Project Completion Summary](#project-completion-summary)

---

## A. Project Identity and Objectives

### A.1 Title, Problem Statement, and Objectives
- **Project Title:** *ASTROVET — Hybrid Physics-Informed, Self-Supervised, and Explainable TESS Exoplanet-Candidate Triage* (`docs/ASTROVET_project_progress_report.md:4`; `src/astrovet/ui/static/index.html:6`).
- **Problem Statement:** Space-based transit surveys such as NASA TESS produce large volumes of stellar light curves containing genuine planetary transit candidates alongside astrophysical false positives (e.g., eclipsing binaries) and instrumental false alarms/systematics. Automated vetting requires transparent data-quality auditing, domain-grounded transit diagnostics, label-efficient light-curve representation learning, leakage-safe host-disjoint evaluation, and human-interpretable outputs rather than opaque uncalibrated scores (`docs/ASTROVET_project_progress_report.md:10-25`; `docs/VIVA_TECHNICAL_DEEP_DIVE.md:11-25`).
- **Intended Users:** Exoplanet researchers, students, and human candidate vetters (`docs/VIVA_TECHNICAL_DEEP_DIVE.md:23`; `src/astrovet/ui/static/index.html:796-811`).
- **Intended Outputs:**
  - Candidate triage classifications (`PLANET_LIKE`, `FALSE_POSITIVE_LIKE`, `AMBIGUOUS`, `REVIEW_REQUIRED`) with raw ranking scores, cohort-calibrated scores (when a fitted calibrator is active), and uncertainty estimates (`src/astrovet/schemas/prediction.py:13-22, 81-120`).
  - Human-readable Markdown vetting reports (`*_report.md`), 6-panel or 4-panel diagnostic plots (`*_diagnostics.png`), 2-panel light-curve explainer plots (`*_lightcurve.png`), and TESS target pixel cutouts (`*_pixel_view.png`) (`src/astrovet/explain/report.py:542-596`; `src/astrovet/ui/server.py:535-544`).
  - Interactive browser review workflow at `http://127.0.0.1:8080/` (`src/astrovet/ui/server.py:571-591`).

### A.2 What ASTROVET Does and Does Not Do
| What ASTROVET Does (Verified) | What ASTROVET Does Not Do (Verified) |
|---|---|
| Ingests and audits real TESS SPOC (`PDCSAP_FLUX`, 120s) and QLP (`KSPSAP_FLUX`, 10m/30m) FITS light curves (`src/astrovet/lightcurves/reader.py:92-162`; `validator.py:104-213`). | Does **not** confirm exoplanets (`src/astrovet/explain/report.py:5-7`). |
| Runs BLS and TLS periodicity searches and recovers missing ephemerides (`src/astrovet/views/periodogram.py:220-562`). | Does **not** perform formal Markov-chain physical parameter inversion (`src/astrovet/physics/transit_model.py:39, 178`). |
| Computes 11 physics-informed screening diagnostics and 16-D self-supervised embeddings (`src/astrovet/physics/diagnostics.py:25-137`; `ssl/neural_encoder.py:35-63`). | Does **not** emit population-wide planet occurrence probabilities (`docs/implementation_status.md:57`). |
| Produces late-fusion triage scores, Platt-calibrated TOI-cohort scores, logit-contribution explanations, and optional Groq narrative summaries (`src/astrovet/models/fusion.py:187-335`; `explain/groq_explainer.py:12-107`). | Does **not** silently fall back to synthetic data or fabricate `0.50` baseline scores when data or baselines are missing (`src/astrovet/explain/report.py:300-310`; `baseline/adapter.py:164-176`). |

### A.3 Relationship to NASA ExoMiner / ExoMiner++
- **Reused / Pinned External Reference:** Official NASA ExoMiner++ release `v1.0.0` (commit `d877a23`), model `ExoMiner++ (TESS 2-min S1-S67)` (`src/astrovet/baseline/adapter.py:27-29`), and official container image `ghcr.io/nasa/exominer@sha256:1b7ffac9db8afe1787ec9a0464ed8cc16ab91b7a280e6e824c27e3a121b0c6e9` (`src/astrovet/baseline/container.py:29`).
- **Comparison Integration (`src/astrovet/baseline/adapter.py`, `container.py`):** ASTROVET queries ExoMiner++ SPOC S1–S67 catalog predictions (`CATALOG` mode) or optionally invokes the official container (`CONTAINER_PROCESS` mode) for side-by-side comparison.
- **Independently Implemented in ASTROVET:** All light-curve ingestion, quality filtering, segmented Savitzky-Golay detrending, BLS/TLS periodogram cross-checking, approximate limb-darkened transit fitting, odd-even/secondary/consistency diagnostics, `SelfSupervisedTransitEncoder`, `AstrovetFusionModel` (27-feature physics + SSL classifier in `fusion_classifier.joblib`), Platt calibration, diagnostic plotting, Markdown reporting, and the web dashboard are independently implemented in `src/astrovet/` (`docs/ASTROVET_project_progress_report.md:35, 37`; `docs/VIVA_TECHNICAL_DEEP_DIVE.md:19`).
- **Important Inference Independence Note:** When training the production research fusion head (`scripts/train_ssl_physics_fusion.py:76, 116`), `baseline_*` features were explicitly omitted so ASTROVET's pattern score remains independent of ExoMiner catalog lookup.

---

## B. Repository Map

### B.1 Top-Level Structure
| Path | Classification | Purpose |
|---|---|---|
| `pyproject.toml`, `README.md`, `.gitignore` | Configuration / Docs | Package metadata (`astrovet 0.1.0`), dependencies, usage guide. |
| `.github/workflows/python-app.yml` | CI/CD | GitHub Actions workflow (Python 3.11, `flake8`, `pytest`). |
| `configs/` | Configuration | YAML configs across `baseline/`, `data/`, `evaluation/`, `model/`, `preprocess/`, `ssl/`. |
| `src/astrovet/` | Source Code | Core Python package (13 submodules). |
| `scripts/` | Scripts | Data prep, training, evaluation, parity validation, figure generation, and dashboard launchers (`.ps1`). |
| `tests/` | Test Suite | 14 `unittest`/`pytest` modules (`81` collected tests). |
| `docs/` | Documentation | Model card, validation results, implementation status, label policy, data dictionary, viva/progress reports. |
| `data/` | Local Data / Cache | Ignored/local catalogs, fixtures, MAST downloads, checkpoints, pixel cutouts, uploads, container runs. |
| `artifacts/` | Generated Artifacts | Trained `.joblib`/`.npz` models, manifests, per-candidate reports/plots, evaluation JSONs, research figures. |

### B.2 Source Submodules (`src/astrovet/`) and Entry Points
| Module / Entry Point | Purpose | Reference |
|---|---|---|
| `astrovet` CLI (`src/astrovet/cli.py`) | Click CLI (`doctor`, `data`, `baseline`, `explain`, `periodogram`, `ssl`, `model`, `train`, `ui`). | `pyproject.toml:40`; `src/astrovet/cli.py:56-851` |
| Web UI & API (`src/astrovet/ui/server.py`) | `ThreadingHTTPServer` serving `index.html`, `/api/vet`, `/api/upload_and_vet`, `/api/upload`, `/artifacts/reports/`. | `src/astrovet/ui/server.py:74-591` |
| Dashboard Launchers (`scripts/*.ps1`) | Sets `ASTROVET_SSL_CHECKPOINT`, `ASTROVET_FUSION_MODEL`, `PYTHONPATH` and launches `astrovet.cli ui`. | `scripts/start_dashboard_with_trained_model.ps1:1-20` |
| `ingest/mast.py` | MAST query, SPOC 120s FITS validation, synthetic-fixture guard, lightkurve download. | `src/astrovet/ingest/mast.py:22-429` |
| `lightcurves/{reader,quality,normalization,validator}.py` | SPOC/QLP FITS reading, bitmask filtering, segmented detrending, upload byte/FITS audit. | `src/astrovet/lightcurves/` |
| `views/{folding,periodogram}.py` | Phase folding (`200`-bin zoom, `500`-bin orbit, odd/even, stamps) and BLS/TLS search. | `src/astrovet/views/` |
| `physics/{diagnostics,transit_model,odd_even,secondary,consistency}.py` | Approximate limb-darkened fit, Welch/pooled odd-even test, secondary eclipse, cross-event scatter. | `src/astrovet/physics/` |
| `ssl/{neural_encoder,encoder,augmentations}.py` | `SelfSupervisedTransitEncoder` (`200->64->16->64->200` MLP), PCA prototype encoder, augmentations. | `src/astrovet/ssl/` |
| `baseline/{adapter,container}.py` | ExoMiner++ catalog lookup and Docker/Podman container runner. | `src/astrovet/baseline/` |
| `models/{fusion,calibration,train}.py` | `AstrovetFusionModel`, `PlattCalibrator`, legacy tabular TCE training pipeline. | `src/astrovet/models/` |
| `explain/{report,plots,pixel_preview,reasons,groq_explainer}.py` | Markdown report, 6-panel/2-panel PNG plots, TESSCut pixel preview, 13 reason codes, optional Groq summary. | `src/astrovet/explain/` |
| `schemas/{candidate,baseline,prediction}.py` | Pydantic v2 data contracts (`CandidateRecord`, `BaselinePrediction`, `AstrovetPrediction`, `PhysicsDiagnostics`). | `src/astrovet/schemas/` |
| `ids.py`, `core/`, `catalogs/`, `evaluation/` | Canonical ID parsing (`TIC-planet-sector`), shared utilities, catalog auditing, evaluation helpers. | `src/astrovet/` |

### B.3 YAML Configuration Files (`configs/`)
- `configs/baseline/exominerpp.yaml`
- `configs/data/tess_spoc_2min.yaml`
- `configs/evaluation/grouped_temporal.yaml`
- `configs/model/fusion.yaml`
- `configs/preprocess/default.yaml`
- `configs/ssl/masked_views.yaml`

---

## C. Data Inventory and Provenance

### C.1 Workspace Data (`data/`) vs. External Data (`ASTROVET_data`)
| Location | Contents & Measured Sizes | Purpose & Provenance |
|---|---|---|
| `data/catalogs/exominer_s1s67_catalog.csv` | `8,484,508` bytes | Official NASA ExoMiner++ SPOC S1–S67 reference predictions for catalog lookup (`src/astrovet/baseline/adapter.py:32-40`). |
| `data/catalogs/tess_toi_catalog.csv` | `602,127` bytes | Local NASA TESS TOI catalog table. |
| `data/raw/mast/` | `tess_s0023_390651552_spoc_lc.fits` (`1,958,400` bytes) | Real observed SPOC 120s FITS light curve used in tests and parity checks (`tests/test_ui.py:76, 211`). |
| `data/fixtures/` | 3 FITS files (`4,239,360` bytes total) | `tess_s0023_390651552_spoc_lc.fits` (`1,224,000` B), `tess_s0023_999999999_spoc_lc.fits` (`1,224,000` B), `tess_154741689_s52.fits` (`1,791,360` B). |
| `data/checkpoints/` | 3 `.npz` files (`653,228` bytes total) | Local smoke/verification SSL checkpoints (`ssl_dir_checkpoint.npz`, `ssl_real_fits_checkpoint.npz`, `ssl_real_mast_smoke_verification.npz`). |
| `data/pixel_cutouts/` | 12 files (`47,249,636` bytes total) | 8 cached TESSCut FITS cutouts + 4 `.zip` files (`89` B each). |
| `data/uploads/` | 89 files (`136,253,472` bytes total) | User/test uploaded FITS files stored with SHA-256 prefix (`src/astrovet/lightcurves/validator.py:78-101`). |
| `data/container_runs/` | 254 files (`19,088,017` bytes total) | Local ExoMiner container run outputs/logs. |
| External `<sibling-dir>/ASTROVET_data/` | Referenced in scripts/docs (outside repo) | Stores `tces_with_labels_v3.csv`, `LC_train_hosts/` (11,511 unlabeled QLP FITS), `planet_fusion_features.npz`, `astrovet_ssl_physics_fusion_splits.json`, and alternate checkpoints (`docs/model_card.md:15, 72, 85`; `scripts/start_dashboard_with_trained_model.ps1:5-7`). |

### C.2 FITS Light-Curve Files vs. CSV Catalog / Label Files
- **FITS Light-Curve Files (`.fits`, `.fits.gz`):** Binary FITS tables containing per-cadence time (`TIME`, BJD - `BJDREFI` BTJD), flux (`PDCSAP_FLUX` for SPOC 120s; `KSPSAP_FLUX` for QLP 10m/30m), flux uncertainty (`PDCSAP_FLUX_ERR` / `SAP_FLUX_ERR`), and quality bitmasks (`QUALITY`) (`src/astrovet/lightcurves/reader.py:43-217`).
- **CSV Catalog / Label Files:** Tabular candidate/TCE metadata (`ticid`, `sectors`, `tce_period`, `tce_time0bt`, `tce_duration`, `tce_depth`, `disposition` / `label`, or ExoMiner++ `TCE ID`, `score`, `score_pc`, `score_afp`, `score_ntp`) (`scripts/train_ssl_physics_fusion.py:59-73`; `src/astrovet/baseline/adapter.py:130-162`).

### C.3 Datasets, Label Schemes, Exclusions, and Class Balance
1. **Astronet-Triage-v2 TCE Dataset (`tces_with_labels_v3.csv`):**
   - **Raw vs. Filtered:** `24,926` raw rows -> `19,157` valid candidates across `19,145` unique TIC hosts; `5,769` rows with `S`, `N`, or `NaN` dispositions excluded (`artifacts/reports/tces_v3_audit.json`; `docs/model_card.md:15-24`).
   - **Label Scheme:** `E` (eclipsing/periodic transit-like signal, `2,613`) vs. `B`/`J` (contact binary / junk, `16,544`) — **not** confirmed planets vs. false positives (`docs/model_card.md:65`; `docs/validation_results.md:102`).
   - **Host-Disjoint Splits (`artifacts/manifests/dataset_host_split_manifest.json`):** `train` `11,489` (`11,487` hosts), `validation` `2,874` (`2,871` hosts), `calibration` `1,916` (`1,914` hosts), `test` `2,878` (`2,873` hosts; `390` pos / `2,488` neg, `13.55%` prevalence).
2. **Selected NASA TOI Follow-Up Cohort (`planet_fusion_features.npz`):**
   - **Label Policy (`docs/label_policy.md:20-26`):** `CONFIRMED_PLANET` (`CP`, `KP`, `CONFIRMED`, `KNOWN_PLANET` -> `y=1`) vs. `FALSE_POSITIVE` / `FALSE_ALARM` (`FP`, `AFP`, `EB`, `FA`, `NTP`, `NOISE`, `SYSTEMATIC` -> `y=0`). `PC`/`APC`/`UNSET` are excluded from hard-label supervised training (`scripts/train_ssl_physics_fusion.py:116`).
   - **Cohort Size:** `1,771` events produced features in the v1 run (train `1,061` events / `1,033` hosts; validation `270` events / `260` hosts; calibration `177` events; test `263` events / `258` hosts with `153` CP/KP [`58.17%`] and `110` FP/FA) (`artifacts/reports/frozen_model_host_bootstrap_v3.json`; `scripts/plot_training_data_learning_curve.py:69-73`).
   - **Selection Bias:** Represents targets selected for TOI follow-up matched to MAST TCE light curves, not an unbiased field-star sample (`docs/implementation_status.md:57`).

---

## D. Implemented End-to-End Workflow

Every stage below is verified as implemented in `src/astrovet/explain/report.py:203-596` (`vet_and_generate_report`) and `src/astrovet/ui/server.py`:

| Stage | Implemented Behavior & Key Defaults | Supporting Files & Lines |
|---|---|---|
| **1. Input & Upload Validation** | Browser `POST /api/upload_and_vet` enforces `50 MB` limit, `.fits`/`.fits.gz` extension, magic bytes (`SIMPLE` / `0x1F 0x8B`), `>= 50` usable cadences, SHA-256 storage in `data/uploads/`. `GET /api/vet` restricts local paths and optionally queries MAST. Synthetic fixtures require explicit opt-in. | `src/astrovet/ui/server.py:120-390`; `lightcurves/validator.py:29-213`; `ingest/mast.py:80-100` |
| **2. FITS Reading** | Reads first binary table; auto-detects `TESS_SPOC` (`PDCSAP_FLUX`) vs. `TESS_QLP` (`KSPSAP_FLUX`); falls back to MAD-based flux error floored at `1e-6`; computes empirical cadence and `BJD - BJDREFI (BTJD)` time. | `src/astrovet/lightcurves/reader.py:43-217` |
| **3. Quality Filtering** | Filters non-finite `time`/`flux`, `flux <= 0`, and `SPOC` quality bitmask `DEFAULT_SPOC_QUALITY_BITMASK = 6575` (`1\|2\|4\|8\|16\|32\|128\|256\|2048\|4096`). | `src/astrovet/lightcurves/quality.py:16-84` |
| **4. Segmentation & Detrending** | Sorts by time, splits segments at gaps `> 0.5` days, masks `±0.75 * duration` around known transits, scales each segment by out-of-transit median, and divides by a quadratic Savitzky-Golay trend (`window <= 501` cadences, `polyorder=2`, `window >= 15`). | `src/astrovet/lightcurves/normalization.py:39-145` |
| **5. BLS / TLS Periodicity Search** | Runs `BoxLeastSquares` (`2000`-point grid, `min_period=0.5` d, `max_period=min(30, max(1, t_span/2))`, durations `[0.5..8.0]` h) and `transitleastsquares` (`oversampling_factor=2`). Checks agreement within `1.5%` or `0.5x/2x/1/3x/3x` harmonics. Recovers missing ephemeris (TLS preferred, BLS fallback). | `src/astrovet/views/periodogram.py:70-562`; `explain/report.py:340-386` |
| **6. Phase Folding & Multi-View Extraction** | Folds around `epoch_btjd` in `[-0.5, 0.5]`; extracts `primary_zoom` (`200` bins over `±2.5 * dur_phase`), `full_orbit` (`500` bins), `odd_zoom` (`200` bins), `even_zoom` (`200` bins), and per-transit `stamps` (`>= 5` points within `±1.5 * dur`). | `src/astrovet/views/folding.py:39-201` |
| **7. Physics-Informed Diagnostics** | Fits quadratic limb-darkened trapezoidal transit (`curve_fit`, `maxfev=2000`), runs Welch/pooled odd-even test (`3 sigma` / `p <= 0.01`), searches secondary eclipse at phase `0.5` (`SNR >= 3.0`, `ratio >= 0.08`, `depth > 80` ppm), checks cross-event scatter (`< 60%` depth, `< 45` min timing), and verifies plausibility bounds. | `src/astrovet/physics/{diagnostics,transit_model,odd_even,secondary,consistency}.py` |
| **8. Self-Supervised Representation** | Loads `ssl_encoder_trainhosts_v1.npz` (auto-resolved, rejecting `SYNTHETIC_DEMO` or unfitted weights), verifies SHA-256 compatibility with fusion model, encodes `primary_zoom.flux` into a 16-D L2-normalized vector. | `src/astrovet/ssl/neural_encoder.py:29-349`; `explain/report.py:465-502` |
| **9. Baseline Comparison** | Queries `exominer_s1s67_catalog.csv` (`CATALOG` mode) or runs pinned Docker/Podman container (`CONTAINER_PROCESS` mode, `180s` timeout). Missing targets return `None` (`NOT_FOUND`). | `src/astrovet/baseline/{adapter,container}.py` |
| **10. Fusion, Calibration & Explainability** | `AstrovetFusionModel` scales features, computes logistic probability, applies `PlattCalibrator`, computes uncertainty & `ood_flag`, assigns `TriageState`, extracts top 8 additive logit contributions (`explanation`), and maps 13 `reason_codes`. | `src/astrovet/models/{fusion,calibration}.py`; `explain/reasons.py` |
| **11. Outputs, Plots & Optional Groq** | Generates 6-panel `*_diagnostics.png`, 2-panel `*_lightcurve.png`, `*_report.md`, optional TESSCut `*_pixel_view.png`, and optional post-hoc Groq `openai/gpt-oss-20b` narrative summary (never altering scores). | `src/astrovet/explain/{plots,report,pixel_preview,groq_explainer}.py`; `ui/server.py:456-552` |

---

## E. Model and Training Details

### E.1 Self-Supervised Transit Encoder (`SelfSupervisedTransitEncoder`)
- **Architecture (`src/astrovet/ssl/neural_encoder.py:35-83, 127-132`):** NumPy MLP autoencoder: Encoder `200 -> 64 -> 16` (`LeakyReLU(0.1)` + L2 normalization); Decoder `16 -> 64 -> 200` (`LeakyReLU(0.1)`). He normal initialization (`seed=42`).
- **Input Cleaning (`L85-114`):** Linear interpolation over non-finite bins, per-view median/MAD (`1.4826 * MAD`) standardization, clipped to `[-8.0, 8.0]`.
- **Objective & Augmentations (`L165-199`):**
  - View 1: `random_cadence_mask(0.15)` + `bounded_photometric_jitter(0.02)`.
  - View 2: `bounded_photometric_jitter(0.04)`.
  - Loss: `recon_loss` (MSE weighted `2.0x` on masked bins, `1.0x` on unmasked) `+ 0.5 * view_loss` (MSE between View 1 and View 2 embeddings).
- **Optimizer & Defaults (`L239-279`):** Hand-written NumPy Adam (`beta1=0.9, beta2=0.999, eps=1e-8`), gradient norm clipped at `5.0`, defaults `epochs=5`, `lr=0.005`, `batch_size=16`.
- **Checkpoints (`artifacts/models/ssl_encoder_trainhosts_v1.npz`, `379,126` B):** Stores weights `W1..W4`, `b1..b4`, dimensions, `is_fitted`, `data_source="REAL_TESS_FITS"`, and JSON provenance. Alternate QLP checkpoint (`ssl_encoder_all_qlp_trainhosts_20261030.npz`, `11,511` unlabeled QLP FITS) is referenced in `docs/model_card.md:81-94` and `scripts/start_dashboard_with_all_qlp_model.ps1:6`.

### E.2 Supervised Classifiers
| Model Artifact | Task & Label Scheme | Features & Architecture | Training / Split / Calibration |
|---|---|---|---|
| `artifacts/models/fusion_classifier.joblib` (`4,136` B; identical size to `astrovet_ssl_physics_fusion_research.joblib`) | Planet-like vs. FP/FA (`CP/KP=1`, `FP/FA=0`; `PC/APC/UNSET` excluded) on selected TOI cohort | **27 features**: 11 physics diagnostics + 16 SSL embeddings (`baseline_*` omitted). `StandardScaler` + `LogisticRegression(C=10.0, class_weight='balanced', max_iter=3000, random_state=42)` | Host-disjoint splits (`train` 1,061, `val` 270 used to select `C in [0.01,0.1,1.0,10.0]` by PR-AUC, `cal` 177 fitted with `PlattCalibrator`, `test` 263). (`scripts/train_ssl_physics_fusion.py:76-117`) |
| `artifacts/models/tce_e_vs_bj_classifier.joblib` (`3,440` B) | TCE signal geometry (`E=1` vs. `B/J=0`) on Astronet-Triage-v2 | Tabular TCE features. `LogisticRegression` (`C=10.0` selected on validation) | Host-disjoint splits (`train` 11,489, `val` 2,874, `cal` 1,916, `test` 2,878). Blocked from planet-vetting inference (`docs/model_card.md:65-66`). |

### E.3 Training Logs Availability
- **Epoch-by-epoch training logs:** **Not found** in `artifacts/` or `logs/` (`artifacts/reports/research_figures/training_data_learning_curve.json:27` explicitly records `"encoder_training_history": "not available"`).

---

## F. Evaluation and Research Figures

### F.1 Inventory of Evaluation Artifacts (`artifacts/reports/`)

1. **Frozen Multi-Modal Fusion Model (`frozen_model_host_bootstrap_v3.json`, created `2026-11-29T21:11:34Z`):**
   - **Dataset / Split:** Selected TOI cohort test split; `263` events from `258` host stars (`153` CP/KP, `110` FP/FA); `0` host overlap with train/val/cal; threshold `0.50` (not tuned on test); `1,000` host-cluster bootstrap resamples (`seed=42`).
   - **Metrics (Point Estimate [95% Host-Bootstrap CI]):**
     - ROC-AUC: `0.7768` `[0.7162, 0.8314]`
     - PR-AUC (Average Precision): `0.8251` `[0.7604, 0.8777]`
     - Accuracy (`>=0.50`): `0.7148` `[0.6591, 0.7701]`
     - Balanced Accuracy (`>=0.50`): `0.6846` `[0.6298, 0.7382]`
     - Precision (`>=0.50`): `0.7074` `[0.6400, 0.7732]`
     - Recall (`>=0.50`): `0.8693` `[0.8163, 0.9211]`
     - F1 (`>=0.50`): `0.7801` `[0.7304, 0.8282]`
     - Brier Score: `0.1903` `[0.1722, 0.2108]`
     - Expected Calibration Error (ECE): `0.0510` `[0.0522, 0.1213]` (bootstrap mean `0.0842`; finite-sample upward bootstrap bias)
     - Confusion Matrix (`[[TN, FP], [FN, TP]]`): `[[55, 55], [20, 133]]`.
   - **Caveat / Discrepancy Note:** Older `frozen_model_test_evaluation.json` reports `"test_hosts_count": 261` and slightly different CIs (e.g., ROC-AUC CI `[0.7210, 0.8288]`). `v3` (`scripts/evaluate_frozen_model.py`) is the authoritative host-cluster bootstrap evaluation (`docs/validation_results.md:8-15, 79-99`).

2. **Paired Transit Injection-and-Recovery Benchmark (`injection_recovery_paired_v2.json`, `2026-11-29T20:30:58Z`):**
   - **Design (`scripts/evaluate_injection_recovery.py:69-98`):** `120` synthetic validation-fixture trials (`60` on real SPOC `tess_s0023_390651552_spoc_lc.fits`, `60` on `300 ppm` Gaussian white noise with a `1.0`-day mid-sector gap), spanning periods `(1.5, 3.5, 7.0, 12.0)` d × durations `(1.0, 2.5, 4.0)` h × depths `(200, 500, 1000, 2500, 5000)` ppm.
   - **Results:** Overall blind BLS new-signal recovery `60.0%` (`33.3%` on observed SPOC; `86.7%` on controlled white noise); mean blind depth retention `83.73%`; transit-masked known-ephemeris mean retention `100.0%` (`0.99999`); `0` native-signal-confounded trials. Recovery by depth (200/500/1000/2500/5000 ppm): `16.7% / 50.0% / 50.0% / 83.3% / 100.0%`.
   - **Supersedes Older Benchmark:** Older `injection_recovery_evaluation.json` (`71.7%` detection, `92.28%` retention, `1.7353` retention at `200` ppm) lacked paired un-injected subtraction and strict phase-window matching (`docs/validation_results.md:13`).

3. **TCE Catalog Baseline Evaluation (`training_evaluation_report.json`):**
   - `tce_e_vs_bj_classifier.joblib` on Astronet-Triage-v2 test split (`2,878` TCEs, `2,873` hosts, `E` vs `B/J`): ROC-AUC `0.8901`, PR-AUC `0.5368`, Precision `0.6069`, Recall `0.4077`, F1 `0.4877`, Brier `0.0825`, ECE `0.0222`.

4. **Browser HTTP vs. CLI Parity (`parity_spoc_s23.json`, `parity_spoc_s52.json`, `parity_qlp_250858927.json`, `parity_qlp_280867169.json`, `browser_cli_parity_verification.json`):**
   - 4 real-file HTTP `POST /api/upload_and_vet` vs. CLI `vet_and_generate_report` runs (`scripts/validate_browser_cli_parity.py`) passed all 9 checks (`raw_score`, `calibrated_probability`, `triage`, `baseline_score`, `diagnostics`, `explanation`, `saved_report`, `plot_downloads`). (Groq and TESSCut pixel retrieval mocked/disabled for offline determinism.)

### F.2 Training-Data Learning Curve (`scripts/plot_training_data_learning_curve.py`, `training_data_learning_curve.{json,csv}`)
- **What Varies:** Labeled training fraction `[0.20, 0.40, 0.60, 0.80, 1.00]` of the `1,061` training events (`1,033` hosts) -> mean `211.4` to `1,061.0` events (`206` to `1,033` hosts).
- **What Stays Frozen:** SSL encoder (`ssl_encoder_trainhosts_v1.npz` embeddings), `C = 10.0`, `class_weight="balanced"`, and fixed development validation partition (`270` events, `260` hosts). Calibration and test sets are untouched (`L156`).
- **Grouping & Repeats:** `10` repeats per fraction (`seed=42`), class-stratified **at the TIC host level** without replacement.
- **Plotted Metrics:** Panel (a) In-sample train AP (`0.844 -> 0.774`) vs. fixed-val AP (`0.763 -> 0.813`); Panel (b) Train ROC-AUC (`0.815 -> 0.753`) vs. val ROC-AUC (`0.660 -> 0.709`); Panel (c) Val accuracy (`0.633 -> 0.637`) and balanced accuracy (`0.623 -> 0.640`) at `0.50`.
- **Scope:** Measures linear fusion-head sensitivity to labeled sample size on the validation split that selected `C`. Does **not** measure SSL pretraining dynamics, epoch convergence, or independent test performance (`L3-6, L164`).

### F.3 Research Figures (`artifacts/reports/research_figures/`) and Caption/Plot Flags
| Artifact Files | Flagged Visual / Interpretation Notes |
|---|---|
| `astrovet_model_performance.{png,pdf,json}` | Clear labels (`CP/KP` vs `FP/FA`), fixed `0.50` threshold, `263` events / `258` hosts, 95% host-bootstrap ROC band, Wilson 95% calibration bars. |
| `confusion_matrix_class_rates.{png,pdf}` | Clear class counts (`[[55, 55], [20, 133]]`) and rates at `0.50`. |
| `model_metric_confidence_intervals.{png,pdf}` | **Flag:** `ECE*` point estimate (`0.051`) falls outside/below its 95% bootstrap CI (`[0.052, 0.121]`) due to finite-sample upward bootstrap bias; report both together (`docs/validation_results.md:99`). |
| `threshold_tradeoff.{png,pdf}` | **Flag:** Legend overlaps the Recall curve and vertical `0.50` line; Precision drops abruptly to `0.0` at `0.94–0.95` via `zero_division=0` when zero positives are predicted. |
| `injection_recovery_by_depth.{png,pdf}` | **Flag:** Pools `observed_spoc` (`33.3%`) and `controlled_white_noise` (`86.7%`) into one curve, masking the noise-regime gap; dual y-axes use slightly mismatched upper limits (`1.05` vs `1.1`). |
| `injection_recovery_period_duration.{png,pdf}` | Pools both noise regimes (`n=10` per cell); disclosed in footer. |
| `training_data_learning_curve.{png,pdf,csv,json}` | **Flag:** X-axis labels `(827 hosts)` and `(1033 hosts)` crowd; Panel (a) val AP exceeds train AP at `100%` due to prevalence differences; Panel (c) uses uncalibrated `class_weight="balanced"` probabilities rather than the Platt-calibrated production head. |

---

## G. Software and Deployment

- **Language & Core Dependencies (`pyproject.toml:13-37`):** Python `>=3.10` (tested on `3.11.9`). Key installed versions: `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `astropy 8.0.2`, `lightkurve 2.6.0`, `astroquery 0.4.11`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `matplotlib 3.11.2`, `pydantic 2.14.3`, `pyarrow 26.0.1`, `click 8.5.1`, `PyYAML 6.0.3`, `Jinja2 3.1.6`, `transitleastsquares 2.3.0`, `pytest 9.2.0`, `flake8 7.5.0`.
- **OS & Startup (`scripts/*.ps1`, `src/astrovet/ui/server.py`):**
  - Developed and run locally on Windows 11 with `py -3.11` and PowerShell launchers (`start_dashboard_with_trained_model.ps1` on port `8080`, `start_dashboard_with_all_qlp_model.ps1` on port `8082`); CI runs on `ubuntu-latest` (`.github/workflows/python-app.yml:9`).
  - Default bind address: `127.0.0.1:8080` (`src/astrovet/ui/server.py:571`).
- **CPU / GPU & Docker (`src/astrovet/baseline/container.py`):**
  - Core ASTROVET (NumPy SSL encoder, scikit-learn logistic fusion, BLS/TLS, SciPy fitting, Matplotlib) runs purely on CPU without GPU requirements.
  - Optional live NASA ExoMiner++ container (`ghcr.io/nasa/exominer@sha256:1b7ffac9...`) auto-detects `podman` or `docker`, bounds workers (`--num_processes=1 --num_jobs=1 --max_model_workers=1`), enforces `180s` timeout, requires SPOC `~120s` cadence, and notes `>= 16 GB` host RAM (`docs/implementation_status.md:59`).
- **Clean Install vs. External Dependencies:**
  - Works in clean install: CLI, unit/integration tests, FITS upload/audit, BLS/TLS, physics diagnostics, diagnostic plots, Markdown reports, local dashboard UI (heuristic fallback if trained `.joblib`/`.npz` are absent).
  - Depends on local/external resources: trained model artifacts (`fusion_classifier.joblib`, `ssl_encoder_trainhosts_v1.npz` or `ASTROVET_data`), `exominer_s1s67_catalog.csv`, internet access for MAST FITS/TESSCut retrieval, `GROQ_API_KEY` for optional AI summaries, and Docker/Podman for live ExoMiner inference.
- **Optional Groq Integration (`src/astrovet/explain/groq_explainer.py:12-107`):**
  - Calls `openai/gpt-oss-20b` (`temperature=0.1`, `GROQ_API_KEY`) *after* `vet_and_generate_report` completes, sending only coarse identifier-free summary flags. Wrapped in `try/except`; never alters scores, triage, or reports.

---

## H. User Interface and User-Facing Outputs

- **Typical User Workflow (`src/astrovet/ui/static/index.html`):**
  1. Open `http://127.0.0.1:8080/` (compact header: `AV | ASTROVET | TESS Candidate Review System`).
  2. Drag-and-drop or browse a `.fits`/`.fits.gz` file in `#dropZone` (up to `50 MB`), or leave blank and enter a Candidate ID (`#candidateIdInput`) / local path or MAST checkbox under collapsed **Advanced options** (`#fitsPathInput`, `#retrieveMastCheck`, `#dockerBaselineCheck`, `#period`, `#epoch`, `#duration`, `#depth`).
  3. Click **Analyze light curve** (`#vetBtn`).
  4. Review top-level status badge (`Not started` -> `Worth a closer look` / `Possible false alarm` / `Needs human review`), plain-language summary, and three compact score rows (`ExoMiner`, `Pattern score`, `Follow-up comparison`).
  5. Expand **"Explanation and next steps"** for score mode/uncertainty details, plain-language evidence bullets, 6 interpretation rules, and next steps, or **"Data quality, measurements and plots"** for upload audit (SHA-256, cadence retention, warnings), model feature clues, optional Groq summary, 2-panel light-curve chart, TESS pixel cutout, physics table, BLS/TLS search table, and 6-panel diagnostic plot.
- **Accessibility & Responsiveness:** Semantic HTML landmarks, `aria-live="polite"` regions on dynamic summaries/visuals, descriptive `alt` text on all plots, `@media (max-width: 900px)` single-column collapse, `@media (max-width: 600px)` mobile header/padding adjustments, and `.table-scroll` horizontal overflow containers (`src/astrovet/ui/static/index.html:508-601`).
- **Empty / N/A States:** Missing ExoMiner match renders `Not available` with explanation that missing is not a negative finding; unfitted model renders `Rule-based estimate` and `No comparison sample`; missing TESSCut/MAST network displays a non-blocking status message (`pixelImageMessage`).

---

## I. Verification and Reproducibility Evidence

### I.1 Automated Checks Observed During This Inspection (2026-12-11)
| Check | Command Executed | Observed Result |
|---|---|---|
| **Blocking Lint** | `py -3.11 -m flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics` | Exit `0`, `0` findings. |
| **Full Test Suite** | `py -3.11 -m pytest -q` | Exit `0`, **`81 passed, 1 warning, 4 subtests passed in 31.43s`** (warning: optional `oktopus` not installed for `lightkurve.prf`). |
| **CI Configuration** | `.github/workflows/python-app.yml` | Restored for `push`/`pull_request` on `main` (Python 3.11, `flake8`, `pytest`). Remote GitHub execution not directly observable in this local read-only inspection. |

### I.2 Reproduction Commands
```powershell
# 1. Start local dashboard with trained SSL + fusion models
powershell -ExecutionPolicy Bypass -File scripts/start_dashboard_with_trained_model.ps1 -Port 8080

# 2. Run test suite and blocking lint
py -3.11 -m pytest -q
py -3.11 -m flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

# 3. CLI vetting example (real local SPOC FITS)
py -3.11 -m astrovet.cli explain --candidate-id 390651552-1-S23 --fits-file data/raw/mast/tess_s0023_390651552_spoc_lc.fits --baseline-mode catalog

# 4. Browser HTTP vs. CLI parity check
py -3.11 scripts/validate_browser_cli_parity.py --fits data/raw/mast/tess_s0023_390651552_spoc_lc.fits --candidate-id 390651552-1-S23 --output artifacts/reports/parity_spoc_s23.json

# 5. Re-run frozen model evaluation & injection-recovery benchmark
py -3.11 scripts/evaluate_frozen_model.py --model artifacts/models/fusion_classifier.joblib --features "<ASTROVET_data>/artifacts/models/planet_disposition_prototype/ssl_physics_fusion/planet_fusion_features.npz" --splits "<ASTROVET_data>/artifacts/models/planet_disposition_prototype/ssl_physics_fusion/astrovet_ssl_physics_fusion_splits.json" --feature-audit "<ASTROVET_data>/artifacts/models/planet_disposition_prototype/ssl_physics_fusion/planet_fusion_feature_audit.json" --output artifacts/reports/frozen_model_host_bootstrap_v3.json
py -3.11 scripts/evaluate_injection_recovery.py --fits data/raw/mast/tess_s0023_390651552_spoc_lc.fits --output artifacts/reports/injection_recovery_paired_v2.json
```

---

## J. Security, Ethics, and Scientific Limitations

- **Security & Secret Handling:** No `.env` files or hardcoded credentials exist in the repo. `GROQ_API_KEY` is read solely from environment variables (`src/astrovet/explain/groq_explainer.py:33`), and only coarse identifier-free summary flags are sent externally. Upload filenames are sanitized (`validator.py:33-44`), paths on `/artifacts/reports/` and `/api/vet` are boundary-checked (`server.py:105-108, 137-151`), uploads are capped at `50 MB`, and synthetic fixtures are blocked in web vetting (`allow_synthetic=False`).
- **Scientific & Statistical Limitations:**
  - **Selected-Cohort Calibration Scope:** The TOI fusion head (`1,771` events) is calibrated on follow-up-selected TOIs (`58.17%` positive prevalence in test) and does not represent field-star planet occurrence rates.
  - **Independent Non-TOI Cohort Availability:** No independent, blinded ground-truth planet catalog outside the TOI follow-up program is present locally; Astronet-Triage-v2 (`E` vs `B/J`) measures periodic eclipsing geometry rather than confirmed planets (`docs/validation_results.md:101-102`).
  - **Approximate Physics & Astrometric Blends:** `fit_transit_model` is an approximate screening template (`is_validated_physical_inversion=False`), and pixel cutouts are visual aids rather than full PSF centroid/crowding inversions.
  - **Triage Scores Are Not Confirmation:** Human review and independent follow-up observations remain mandatory.

---

## K. Completion Status

As confirmed by the project owner, **ASTROVET is complete**. All planned architectural components are implemented and supported by local artifacts and passing automated tests:

| Objective | Completed Implementation & Supporting Evidence |
|---|---|
| **Multi-pipeline FITS ingestion & quality audit** | `reader.py`, `quality.py`, `validator.py`, `mast.py`; tested in `test_lightcurves.py`, `test_validator.py`; verified on real SPOC & QLP FITS (`parity_*.json`). |
| **Signal preservation & periodicity verification** | `normalization.py` (gap segmentation + transit-masked Savitzky-Golay), `views/periodogram.py` (BLS + TLS cross-check); tested in `test_periodogram.py`, `test_validation_safeguards.py`; benchmarked in `injection_recovery_paired_v2.json`. |
| **Physics-informed diagnostics & SSL fusion** | `physics/*.py` (11 features), `ssl/neural_encoder.py` (`ssl_encoder_trainhosts_v1.npz`), `models/fusion.py` (`fusion_classifier.joblib`), `models/calibration.py`; evaluated in `frozen_model_host_bootstrap_v3.json`. |
| **NASA ExoMiner++ baseline integration** | `baseline/adapter.py` (`CATALOG` on `exominer_s1s67_catalog.csv`) + `baseline/container.py` (`CONTAINER_PROCESS` pinned to `v1.0.0`); tested in `test_container.py`. |
| **Explainability, plots, reports & web dashboard** | `explain/{report,plots,pixel_preview,reasons,groq_explainer}.py`, `ui/{server.py,static/index.html}`; `15` UI tests (`test_ui.py`) and 4 real-file HTTP/CLI parity runs (`parity_*.json`). |
| **CI/CD & Documentation** | `.github/workflows/python-app.yml`, `README.md`, `docs/{model_card,validation_results,implementation_status,label_policy,data_dictionary}.md`. |

---

## L. Academic Report Preparation Plan (130+ Pages)

| Ch. | Title & Target Pages | ASTROVET Evidence & Artifacts | Suggested Visuals / Appendices | General Background (Needs Literature Citations) |
|---|---|---|---|---|
| **1** | **Introduction & Problem Formulation** (10–12 pp.) | `README.md`, `docs/decisions/001_initial_scope.md`, `docs/ASTROVET_project_progress_report.md` | System scope table, high-level context diagram | Exoplanet transit method, TESS mission overview, false-positive taxonomy |
| **2** | **Literature Review & Baseline Context** (16–20 pp.) | `src/astrovet/baseline/{adapter,container}.py`, `docs/label_policy.md` | Comparison table: ExoMiner++ vs. Astronet vs. ASTROVET | Space photometry vetting history (Kepler Robovetter, Astronet, ExoMiner/ExoMiner++, BLS/TLS theory) |
| **3** | **System Architecture & Software Engineering** (14–16 pp.) | `src/astrovet/`, `pyproject.toml`, `configs/`, `schemas/`, `.github/workflows/python-app.yml` | Module dependency diagram, Pydantic schema tables, API endpoint table | Software design patterns, reproducible ML pipelines |
| **4** | **Data Inventory, Curation & Label Policy** (14–16 pp.) | `docs/label_policy.md`, `docs/data_dictionary.md`, `tces_v3_audit.json`, `dataset_host_split_manifest.json` | Host-disjoint split diagram, class balance & exclusion tables | TESS SPOC vs. QLP pipelines, BTJD time standard, ExoFOP dispositions |
| **5** | **Light-Curve Preprocessing & Periodicity Search** (16–18 pp.) | `lightcurves/{reader,quality,normalization,validator}.py`, `views/{folding,periodogram}.py` | Bitmask table, gap-segmentation & Savitzky-Golay flowchart, `injection_recovery_paired_v2.json` | Savitzky-Golay filtering, Box Least Squares, Transit Least Squares |
| **6** | **Physics-Informed Diagnostics & Explainability** (14–16 pp.) | `physics/*.py`, `explain/{report,plots,pixel_preview,reasons,groq_explainer}.py` | 6-panel diagnostic plot, 2-panel lightcurve plot, pixel cutout, 13 reason-code table | Limb darkening, odd-even depth test, secondary eclipses, additive logit explanations |
| **7** | **Self-Supervised Learning & Late-Fusion Modeling** (16–18 pp.) | `ssl/neural_encoder.py`, `models/{fusion,calibration}.py`, `scripts/train_ssl_physics_fusion.py` | `200->64->16->64->200` architecture diagram, 27-feature inventory, Platt calibration equations | Self-supervised masked autoencoding, Platt scaling, class-weighted logistic regression |
| **8** | **Experimental Evaluation & Statistical Analysis** (18–22 pp.) | `frozen_model_host_bootstrap_v3.json`, `injection_recovery_paired_v2.json`, `training_evaluation_report.json`, `research_figures/*` | All 7 research figures (with flagged interpretation notes), threshold sweep & confusion matrix tables | Host-cluster bootstrapping, ROC/PR-AUC under class imbalance, Brier score & ECE bias |
| **9** | **Web Dashboard, Deployment & Verification** (10–12 pp.) | `ui/{server.py,static/index.html}`, `scripts/*.ps1`, `tests/*`, `parity_*.json` | UI screenshots, HTTP/CLI parity table, security/upload-guard checklist, `pytest`/`flake8` logs | Web security hygiene (path traversal, input validation), accessibility |
| **10** | **Limitations, Ethics & Conclusion** (8–10 pp.) | `docs/model_card.md`, `docs/validation_results.md`, `docs/implementation_status.md` | Scope-boundary summary table | Selection bias in astronomical follow-up, human-in-the-loop scientific decision support |
| **App.** | **Appendices A–G** (15–20 pp.) | `docs/data_dictionary.md`, `docs/model_card.md`, `configs/*`, `artifacts/reports/*_report.md` | App. A: Repo Map; B: Data Dictionary; C: Configs; D: Model Card; E: Repro Commands; F: Figure Catalogue; G: Sample Candidate Reports | — |

---

## Details Not Verified

1. **Epoch-by-Epoch Training History:** No per-epoch loss/validation curves exist in `artifacts/` or `logs/` for either `SelfSupervisedTransitEncoder` or `AstrovetFusionModel` (`training_data_learning_curve.json:27`).
2. **Remote GitHub Actions Run Status:** `.github/workflows/python-app.yml` is present locally as an untracked file; because nothing was pushed in this read-only inspection, remote GitHub Actions execution could not be verified.
3. **Live ExoMiner Docker Container Execution:** Container command construction and fallback logic are verified in `src/astrovet/baseline/container.py` and `tests/test_container.py`, but live `ghcr.io/nasa/exominer` container inference was not executed during this inspection.
4. **Live Groq API Call:** `src/astrovet/explain/groq_explainer.py` was inspected in code, but live external Groq API inference was not executed (no `GROQ_API_KEY` tested).
5. **Independent Non-TOI Ground-Truth Cohort:** No blinded ground-truth exoplanet cohort outside the selected NASA TOI follow-up sample exists in the workspace (`docs/validation_results.md:101-102`).
6. **External `ASTROVET_data` Directory Internals:** Referenced by scripts and JSON provenance (`planet_fusion_features.npz`, `LC_train_hosts/`, `tces_with_labels_v3.csv`), but located outside the repository root and not directly audited file-by-file.
7. **Docx/PDF Binary Contents:** `docs/ASTROVET_project_progress_report.docx` and `docs/VIVA_TECHNICAL_DEEP_DIVE.pdf` were not binary-parsed; their Markdown counterparts (`docs/ASTROVET_project_progress_report.md` and `docs/VIVA_TECHNICAL_DEEP_DIVE.md`) were inspected.

---

## Project Completion Summary

ASTROVET is a complete, end-to-end, locally verified TESS exoplanet candidate-vetting and human-review support system. It integrates real SPOC/QLP FITS ingestion and cadence auditing, gap-aware segmented normalization, dual BLS/TLS periodicity search, 11 approximate physics-informed transit diagnostics, a 16-dimensional self-supervised transit encoder, a 27-feature host-disjoint Platt-calibrated fusion classifier, optional NASA ExoMiner++ catalog/container comparison, multi-panel diagnostic plotting, Markdown reporting, and an accessible web dashboard. All `81` repository tests (`4` subtests) and blocking `flake8` checks pass on Python `3.11.9`, and reproducible JSON/figure artifacts document both model performance on the selected TOI cohort and paired transit injection-recovery behavior.

