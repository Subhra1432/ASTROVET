# ASTROVET

**A review tool for possible planets in TESS light curves**

ASTROVET studies how a star's brightness changes over time. It looks for repeating dips, checks common false alarms, and brings the evidence together in a dashboard and illustrated report. The result helps a person decide what to inspect next. It does not confirm a planet.

**Current dashboard on `main`** — V5 makes the primary decision for matched two-minute TESS SPOC events. V7 Feedback checks the light curve separately and flags disagreements for human review. These models require [local model files and event data](#enable-v5-and-v7-feedback). The [Windows v1.1.0 release](https://github.com/Subhra1432/ASTROVET/releases/tag/v1.1.0) includes the trained models and event index.

[Windows download](#windows-desktop-app) · [Run from source](#get-started) · [Dashboard guide](#use-the-dashboard) · [Model tests](#model-test-demo) · [Read a result](#understand-the-result) · [Research results](#research-evaluation)

## Get started

You need Python 3.10 or newer and a TESS SPOC or QLP light-curve file in `.fits` or `.fits.gz` format.

```bash
git clone https://github.com/Subhra1432/ASTROVET.git
cd ASTROVET
python -m pip install -e .
python -m astrovet.cli doctor
python -m astrovet.cli ui --port 8080
```

On Windows, `py -3.11` can replace `python`. Open [http://127.0.0.1:8080](http://127.0.0.1:8080) after the server starts.

## Enable V5 and V7 Feedback

A fresh clone includes the scoring code. Trained weights, observational data and the event index are local research artifacts excluded from Git. For a prepared installation, install CatBoost in the same Python environment as ASTROVET.

```bash
python -m pip install -e ".[catboost]"
```

The dashboard reads these paths relative to `artifacts/reports/`.

| Path | Required contents |
| --- | --- |
| `archive_screen_v5/` | V5 `policy.json`, the three CatBoost files named in it and `events.sqlite` |
| `raw_feedback_v7/round_2/` | V7 `policy.json`, its CatBoost files and the trained `encoder.npz` |
| `raw_feedback_v7/paths.json` | Optional mapping from candidate IDs to existing local FITS files for ID-only lookup |

To rebuild a missing index, run `python scripts/build_dashboard_index.py` from the repository root. This requires trusted local outputs from the archive preparation workflow, including `archive_screen_v4/training.pkl`, `centroid_comparison/nasa_labeled.csv` and the multi-sector SPOC tables in `unseen_multisector/dv/`. The builder excludes training labels and ExoMiner++ predictions from the index. Only load pickle files you trust.

Restart the server with `python -m astrovet.cli ui --port 8080`. On the original Windows research workstation, [the PowerShell launcher](scripts/start_dashboard_with_trained_model.ps1) also configures the fallback encoder and fusion model. Check its local data path before using it elsewhere.

## Windows desktop app

[Download ASTROVET v1.1.0 for Windows x64](https://github.com/Subhra1432/ASTROVET/releases/download/v1.1.0/ASTROVET-v1.1.0-Windows.zip). Extract the entire ZIP, open the ASTROVET folder and launch **ASTROVET.exe**. Keep the adjacent `_internal` folder in place. Python is not required for this packaged version.

The desktop app includes the V5 event index, V7 Feedback encoder and classifiers, and fallback model. Bring your own TESS light curve. The ZIP excludes local FITS observations, saved analyses and private settings. For verification, supply the exact event ID and the earliest contributing sector. Events outside the bundled index may require additional local SPOC tables or use the fallback model.

To build from source on a prepared Windows workstation, use Python 3.11 and the local artifacts above, plus the evaluation and model files listed in [the build script](scripts/build_windows_app.ps1). Run from the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows_app.ps1
```

Open `dist/ASTROVET/ASTROVET.exe` after a local build. Keep the whole `dist/ASTROVET` folder together when copying the app to another Windows computer. The desktop window runs the same dashboard on a loopback address and chooses a free port, so the normal localhost server on port 8080 can run at the same time. The desktop app requires Microsoft Edge WebView2 Runtime. It stores saved runs and uploads in `%LOCALAPPDATA%\ASTROVET`; closing the window stops its private server. The regular `python -m astrovet.cli ui --port 8080` workflow remains available and keeps using the project folder for data.

## Use the dashboard

The dashboard on `main` adds per-event V5 explanations, a downloadable V7 profile and a matched model comparison. [Run from source](#get-started) to use these features. The published v1.1.0 Windows download predates this dashboard update.

1. **Choose a candidate.** Upload a FITS light curve and enter its exact SPOC event ID, or enter the ID alone if the observation is cached locally. Without an ID, an upload tries event 1 for its sector.
2. **Overview:** Read the candidate's period, dip depth, duration, scores, and warnings.
3. **Explore the graphs:** Inspect the light curve, transit fit, period searches, odd/even comparison, secondary-eclipse check, and camera cutout. For a verified event, select **V7 Feedback** to see the 200-bin light curve after reprocessing. Zero marks the expected centre of the dip. Empty bins indicate missing measurements. **Download profile CSV** exports time in transit durations and normalized brightness.
4. **Understand the score.** Compare the V5 decision, the advisory V7 check and the independent ExoMiner++ score. Each white marker shows the relevant model cutoff. The eight largest V5 TreeSHAP contributions show which inputs moved the average raw model output up or down. Their values are on the model scale, not percentage points.
5. **How data is studied:** Follow the processing stages and data-quality checks.
6. **Reports:** Select a saved run, compare model scores, inspect the evidence and download the illustrated PDF or data.
7. **AI Chat:** Optionally ask Groq about a graph, table, or candidate result.
8. **How it works:** Read the methods, units, and limits behind the checks.
9. **Model test demo.** Compare classifiers on the same events, explore thresholds and inspect the sources of false alarms.

Completed runs are stored locally under `artifacts/reports/`. Reopen them from **Saved Runs** without processing the file again. Starting a new analysis clears the active dashboard view; earlier runs stay saved.

Use **Open latest** in the graph or score view to inspect the most recent saved run. Older runs retain their original outputs. Rerun the original FITS file to generate missing feature contributions or a V7 profile. If verification is unavailable, check the event ID, first contributing sector and quality warnings.

### Model test demo

Open **9. Model test demo** without uploading a file. The default comparison uses saved event scores. Changing the cutoff only changes the displayed counts.

| View | What to look for |
| --- | --- |
| Overview | Compare V5 and ExoMiner++ on 10,067 matched events. Expand the ranking metrics for ROC-AUC, average precision and Brier score. |
| Cutoff explorer | Choose a model and sample. Move the slider to see how precision, recall and the number of missed positives change. Restore the exact model cutoff with one click. A dash means precision is undefined because there were no alerts. |
| How it learns | Follow the grouped training split, masked encoder and feedback pass. |
| V7 verification | Compare all three scores on the 885 events with usable profiles. This subset contains 709 positive labels, so its precision cannot be directly compared with the full sample. |
| False alarms | See which reference labels account for the 36 V5 false alarms across 13 stars. |

The source dashboard needs `raw_feedback_v7/comparison.csv`, `raw_feedback_v7/blend.csv` and both model policies under `artifacts/reports/` for the matched study. The [evaluation loader](src/astrovet/ui/archive_metrics.py) checks event identities, labels, scores and saved decisions before displaying aggregates. When these results are unavailable, the dashboard identifies the earlier studies separately. The Windows build can package the verified summary without bundling the event-level CSV files.

Use the model selector for the earlier fusion and Astronet experiments. **Verify earlier fusion test** checks the original fusion benchmark only. The optional dataset upload accepts labelled scores for a separate evaluation.

### Try two real observations

These examples require the matching observations and model files. Leave the advanced transit measurements blank. For a multi-sector event, upload the first contributing sector to enable V7.

| Candidate ID | V5 primary score | V7 Feedback score | Expected result with the evaluated checkpoints |
| --- | ---: | ---: | --- |
| `38846515-1-S1-2` | 95.26 | 89.00 | Both models flag a planet-like signal. |
| `261136679-1-S1-6` | 39.74 | 87.77 | V5 rates the signal false-positive-like. V7 disagrees, prompting review. |

## Understand the result

**V5 controls the decision.** It combines archived transit measurements, centroid offsets, stellar information and repeat-observation checks. V7 Feedback reprocesses the earliest contributing light curve with stricter quality filtering, then combines the self-supervised encoder output with the event diagnostics. Each model uses its own cutoff. The dashboard keeps their scores separate.

- A disagreement prompts inspection of the folded transit and diagnostic warnings. V7 never overrides V5.
- V7 can be skipped when the V5 score is below its screening gate, the first sector is missing, or there are too few usable samples. An unavailable check gives no evidence for or against a planet.
- QLP files, custom transit measurements and events without a usable V5 match use the light-curve fallback. The dashboard explains why. A matching local SPOC validation table can supply a new event outside the index.
- Feedback training happens offline. Uploading a file does not retrain the model.

### Measurements and scores

| Item | Meaning |
| --- | --- |
| Orbit period | Time between predicted dips, in days. BLS and TLS search for repeating patterns independently. |
| Transit depth | Amount of light lost during the dip. `ppm` means parts per million. |
| Transit duration | Length of the fitted dip, in hours. |
| Odd/even and secondary checks | Clues that a signal might come from an eclipsing star rather than a planet. |
| ASTROVET pattern score | A 0–100 follow-up ranking, **not** the chance that a planet exists. |
| Selected-TOI follow-up score | A calibrated score for a selected follow-up group, when available. It does not apply to every star. |
| NASA ExoMiner++ score | An independent reference when a catalog or container result is available. |

No single score, graph, or camera cutout confirms a planet. Review measurements, warnings, the input file's origin, and independent evidence together.

## Reports and files

Choose a saved run in **Reports** by candidate, date and run ID. Two analyses of the same candidate keep separate previews and downloads under `artifacts/reports/`. Selecting a report leaves the active analysis unchanged.

- **Decision and verification.** V5 supplies the primary decision. V7 Feedback provides a second opinion based on reprocessed light curves. A disagreement calls for review and leaves the V5 decision intact. ExoMiner++ is a separate comparison.
- **Evidence.** Inspect the V5 TreeSHAP contributions and V7 reprocessed light curve when available. Download the figures as PNGs and the underlying values as CSVs.
- **Downloads.** Preview the illustrated PDF or save the model scores as CSV and the review summary as JSON. The summary stores scores on a 0–1 scale. The original diagnostics and report files remain available with the run.

Older records show only the evidence saved at analysis time. Opening a report never reruns a model or fills missing scores with zeros.

The `data/` directory holds local inputs, uploads, fixtures, and caches. Generated reports, uploads, and caches are excluded from Git. When sharing a result, keep the original FITS file and record its TIC ID, sector, and source product so someone else can repeat the review.

## Optional Groq explanations

Groq can provide longer explanations of graphs and tables. The dashboard works without it. Enter a Groq API key in **AI Chat**; the key stays in the local server's memory for that session. Or set it before starting the server:

```powershell
$env:GROQ_API_KEY = "your-key"
```

On Linux or macOS, use `export GROQ_API_KEY="your-key"`. Groq requests send the question and selected candidate identifiers and measurement summaries. They do **not** upload the raw FITS file. AI explanations may be wrong and do not change ASTROVET's scores or review status.

## Command-line examples

```bash
# Search for a repeating period.
python -m astrovet.cli periodogram search --fits-file path/to/lightcurve.fits

# Create a candidate evidence report.
python -m astrovet.cli explain --candidate-id 390651552-1-S23 --fits-file path/to/lightcurve.fits --output-dir artifacts/reports

# Fetch an observed TESS light curve from MAST.
python -m astrovet.cli data fetch --tic 390651552 --sector 23 --output-dir data/raw/mast
```

Run `python -m astrovet.cli --help` for all commands. To run tests, install development dependencies with `python -m pip install -e ".[dev]"`, then run `python -m pytest -q`.

## Documentation

- [Upload workflow](docs/upload_workflow.md)
- [Data dictionary](docs/data_dictionary.md)
- [Model card](docs/model_card.md)
- [Validation results](docs/validation_results.md)
- [Implementation status](docs/implementation_status.md)
- [Label policy](docs/label_policy.md)

## Research evaluation

**V5 makes the decision. V7 Feedback provides a second opinion.** V5 averages three CatBoost classifiers using 96 measurements, including transit shape, centroid shifts, Gaia astrometry and consistency across observations. V7 reprocesses the first contributing sector of the light curve and combines 16 features learned by a self-supervised encoder with physical measurements. The feedback step uses errors from held-out training folds during offline retraining. Uploading a file does not change model weights.

### Matched comparison with ExoMiner++

We compared 10,067 events from 3,139 stars, including 718 events labelled as confirmed or known planets. Precision measures how many selections matched a positive label. Recall measures how many of the 718 positives were selected. Counts are events, so one star can contribute several errors.

| Policy | Precision | Recall | F1 | True positives | False alarms | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **V5 primary** | **94.93%** | **93.87%** | **94.40%** | **674** | **36** | **44** |
| V7 replacement with V5 fallback (experimental) | 95.67% | 92.34% | 93.98% | 663 | 30 | 55 |
| Published ExoMiner++ scores at 0.50 | 94.26% | 93.73% | 93.99% | 673 | 41 | 45 |

Only 885 events had usable V7 profiles. Replacing V5 decisions on those events removed seven false alarms and introduced one. It recovered 11 positives but lost 22 others. The net cost of six fewer false alarms was **11 additional misses**, which is why the dashboard flags disagreements for review.

**How strong is the comparison?** V5 recovered one more positive and produced five fewer false alarms than ExoMiner++. We resampled whole stars 5,000 times, keeping each star's events together for both models. The paired 95% intervals for V5 minus ExoMiner++ were −2.00 to +3.72 percentage points for precision and −4.17 to +4.18 for recall. Both include zero. We reviewed errors from this cohort during development, so the results do not establish superiority on unseen stars. The target of over 99% precision at 93.87% recall remains unmet.

### What influenced V5 scores?

We replayed all 10,067 saved scores and checked that each classifier's baseline plus its TreeSHAP contributions reproduced its raw score. The strongest features by mean absolute contribution were the fraction of the dip spent entering transit (0.815), the reduced chi-square of the transit fit (0.506) and the estimated radius across aligned events (0.505). These values describe influence on raw model scores across the sample. They are neither probabilities nor evidence that a particular candidate is a planet.

### Which features helped in the earlier study?

This separate experiment ranked 263 TESS Objects of Interest from 258 stars, including 153 positive events. Each logistic classifier used the same host partitions. Average precision (AP) summarises the whole ranking. The last column counts positives among the first 25 recommendations.

| Inputs | Features | AP | ROC area | Positives in top 25 |
| --- | ---: | ---: | ---: | ---: |
| Catalogue measurements | 14 | 0.8754 | 0.8646 | 23 |
| Physical diagnostics | 11 | 0.7696 | 0.6943 | 22 |
| Self-supervised encoder | 16 | 0.8028 | 0.7655 | 23 |
| Physical diagnostics and encoder | 27 | 0.8251 | 0.7768 | 24 |

The combined model improved AP over physical diagnostics alone by 0.0555 (paired 95% interval 0.0077 to 0.1051). Its differences from the encoder alone and the catalogue model both had intervals spanning zero. These results describe the earlier logistic classifiers and cannot isolate the contribution of V7 to V5.

The [original three-way comparison](docs/SSL_ABLATION_RESULTS.md) and [saved results](docs/ssl_ablation_comparison.json) cover the physical, encoder and combined models. The catalogue row comes from a separate exploratory rerun. All 1,771 retained row indices matched the recorded host IDs and labels, but the current catalogue file's checksum differed from the archived one. Exact historical feature values remain unverified.

### Reproduction and next validation

- [V5 benchmark](scripts/benchmark_archive_v5.py) and [V5 feature definitions](src/astrovet/models/archive_v5.py)
- [Raw FITS feedback training](scripts/train_raw_feedback.py) and [dashboard scoring logic](src/astrovet/models/dashboard_pair.py)
- [Three-way feature comparison](scripts/compare_ssl_ablation.py) and [catalogue feature definitions](scripts/train_planet_disposition_prototype.py)

The research scripts require local data and model artifacts beyond a fresh clone. The next independent test should freeze both models and cutoffs, exclude every development star, and report how many later-sector events qualify for each model alongside the matched scores.

## Previous Windows release v1.0.1

Version 1.0.1 includes the following fixes and improvements.

- Windows TLS support now includes the required runtime data, so TLS phase-folded graphs and combined diagnostic sheets load correctly.
- Older saved runs can be retried from their original FITS file when TLS was unavailable.
- The Model test demo now shows held-out metrics, confidence intervals, confusion matrices, threshold checks, learning curves, SSL comparisons, and injection-recovery tests.
- Windows and localhost use the same verified evaluation data and support offline model verification.
- CSV and NPZ evaluation validates labels, scores, thresholds, feature order, and missing values.
- Graph explanations and error messages are written for easier reading.

The v1.0.0 release is retained as the original version. The [v1.0.1 build](https://github.com/Subhra1432/ASTROVET/releases/tag/v1.0.1) remains available for comparison.

ASTROVET is a research triage aid. Independent follow-up and expert assessment are needed before any planet confirmation.
