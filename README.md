# ASTROVET

**A review tool for possible planets in TESS light curves**

ASTROVET studies how a star's brightness changes over time. It looks for repeating dips, checks common false alarms, and brings the evidence together in a dashboard and illustrated report. The result helps a person decide what to inspect next. It does not confirm a planet.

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

## Windows desktop app

On Windows, build the desktop app from the project folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows_app.ps1
```

Open `dist/ASTROVET/ASTROVET.exe`. Keep the whole `dist/ASTROVET` folder together when copying the app to another Windows computer. The desktop window runs the same dashboard on a loopback address and chooses a free port, so the normal localhost server on port 8080 can run at the same time. The desktop app requires Microsoft Edge WebView2 Runtime. It stores saved runs and uploads in `%LOCALAPPDATA%\ASTROVET`; closing the window stops its private server. The regular `python -m astrovet.cli ui --port 8080` workflow remains available and keeps using the project folder for data.

## Use the dashboard

1. **Upload:** Choose a light-curve file. The page shows its name before you start.
2. **Overview:** Read the candidate's period, dip depth, duration, scores, and warnings.
3. **Explore the graphs:** Inspect the light curve, transit fit, period searches, odd/even comparison, secondary-eclipse check, and camera cutout. Each graph explains its axes and symbols.
4. **Understand the score:** See which features raised or lowered ASTROVET's model score.
5. **How data is studied:** Follow the processing stages and data-quality checks.
6. **Reports:** Preview and download the illustrated PDF, graphs, and data.
7. **AI Chat:** Optionally ask Groq about a graph, table, or candidate result.
8. **How it works:** Read the methods, units, and limits behind the checks.

Completed runs are stored locally under `artifacts/reports/`. Reopen them from **Saved Runs** without processing the file again. Starting a new analysis clears the active dashboard view; earlier runs stay saved.

## Understand the result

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

## Latest release

Version 1.0.1 includes the following fixes and improvements.

- Windows TLS support now includes the required runtime data, so TLS phase-folded graphs and combined diagnostic sheets load correctly.
- Older saved runs can be retried from their original FITS file when TLS was unavailable.
- The Model test demo now shows held-out metrics, confidence intervals, confusion matrices, threshold checks, learning curves, SSL comparisons, and injection-recovery tests.
- Windows and localhost use the same verified evaluation data and support offline model verification.
- CSV and NPZ evaluation validates labels, scores, thresholds, feature order, and missing values.
- Graph explanations and error messages are written for easier reading.

The v1.0.0 release is retained as the original version. Use [v1.0.1](https://github.com/Subhra1432/ASTROVET/releases/tag/v1.0.1) for the current Windows build.

ASTROVET is a research triage aid. Independent follow-up and expert assessment are needed before any planet confirmation.
