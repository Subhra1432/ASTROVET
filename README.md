# ASTROVET

**A review tool for possible planets in TESS light curves**

ASTROVET studies how a star's brightness changes over time. It looks for repeating dips, checks common false alarms, and brings the evidence together in a dashboard and illustrated report. The result helps a person decide what to inspect next. It does not confirm a planet.

**Current dashboard on `main`** — V5 makes the primary decision for matched two-minute TESS SPOC events. V7 Feedback checks the light curve separately and flags disagreements for human review. These models require [local model files and event data](#enable-v5-and-v7-feedback). The [Windows v1.1.0 release](https://github.com/Subhra1432/ASTROVET/releases/tag/v1.1.0) includes the trained models and event index.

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

1. **Choose a candidate.** Upload a FITS light curve and enter its exact SPOC event ID, or enter the ID alone if the observation is cached locally. Without an ID, an upload tries event 1 for its sector.
2. **Overview:** Read the candidate's period, dip depth, duration, scores, and warnings.
3. **Explore the graphs:** Inspect the light curve, transit fit, period searches, odd/even comparison, secondary-eclipse check, and camera cutout. Each graph explains its axes and symbols.
4. **Check the decision.** Read the primary model name, score and cutoff. Check whether V7 agrees, disagrees or was unavailable.
5. **How data is studied:** Follow the processing stages and data-quality checks.
6. **Reports:** Preview and download the illustrated PDF, graphs, and data.
7. **AI Chat:** Optionally ask Groq about a graph, table, or candidate result.
8. **How it works:** Read the methods, units, and limits behind the checks.

Completed runs are stored locally under `artifacts/reports/`. Reopen them from **Saved Runs** without processing the file again. Starting a new analysis clears the active dashboard view; earlier runs stay saved.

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

Each completed run has its own directory under `artifacts/reports/`. The dashboard creates an illustrated PDF after a run and offers PNG graphs, a Markdown report, a processing report, and data exports. Older saved reports have PDF downloads too; those PDFs can include only diagrams retained with the report.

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

The following results use the same 10,067 development events from 3,139 stars. Repeated events can belong to one star. The cohort informed model development, so these figures do not establish performance on unseen stars.

| Scoring policy | Precision | Recall | False positives | Missed planets |
| --- | ---: | ---: | ---: | ---: |
| V5 primary | 94.93% | 93.87% | 36 | 44 |
| Experimental V7 replacement with V5 fallback | 95.67% | 92.34% | 30 | 55 |
| Published ExoMiner++ reference | 94.26% | 93.73% | 41 | 45 |

The experimental replacement applied V7 to 885 eligible events and retained V5 elsewhere. It reduced false alarms but missed 11 additional planets. The dashboard therefore uses V7 for verification only. The target of over 99% precision at 93.87% recall remains unmet.

See the [V5 benchmark](scripts/benchmark_archive_v5.py), [raw FITS feedback workflow](scripts/run_raw_feedback.py) and [dashboard scoring logic](src/astrovet/models/dashboard_pair.py).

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
