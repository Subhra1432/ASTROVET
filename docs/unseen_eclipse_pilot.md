# New-host pilot evaluation

Both ASTROVET screens and ExoMiner++ recovered all three published reference planets and rejected all 24 reference negatives. The result is a tie. The requested recall floor was met in this small sample.

| Workflow | True positives | False positives | True negatives | False negatives | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TESS-only, both saved settings | 3 | 0 | 24 | 0 | 100% | 100% |
| Gaia-assisted, both saved settings | 3 | 0 | 24 | 0 | 100% | 100% |
| ExoMiner++ at 0.50 | 3 | 0 | 24 | 0 | 100% | 100% |

## Sampling and verification

The local TOI dataset contained no verified classifications on stars outside the original split manifest. This pilot therefore used published CP/KP and negative classifications from the downloaded ExoMiner++ labeled catalog. It did not perform new astronomical confirmation.

Every host from the original training, validation, calibration and test manifest was excluded, along with stars identified in saved report filenames and dashboard summaries. All 1,040 stars recorded as inputs to the SSL encoder were covered by the exclusions.

The sample selected one event per star by a stable SHA-256 ordering independent of model score. It included all available unused planet hosts and up to 30 negatives. The frozen selection contained 36 stars, including six planets. Nine events, including three planets, failed event and timing matching against the cached raw SPOC statistics. They were excluded before inference. The final 27 stars comprised three CP/KP planets, 11 EB events and 13 NTP events.

All 27 had real SPOC light curves, measured target pixels and unambiguous Gaia matches. Gaia velocity measurements could still be incomplete, in which case unsupported warnings were omitted. No event failed inference.

The event-check CatBoost, SSL encoder, screen source code and both saved policies remained unchanged throughout evaluation. No fitting or cutoff tuning was performed. The cutoffs were 0.485478 and 0.417573 for TESS only, and 0.431184 and 0.371391 for the Gaia-assisted screen.

## Planet results

| Candidate | ExoMiner++ score | TESS-only score | Gaia-assisted score |
| --- | ---: | ---: | ---: |
| 154716798-1-S53 | 0.507332 | 0.958601 | 0.958601 |
| 173103335-1-S45 | 0.915781 | 0.999276 | 0.999276 |
| 119584412-1-S22 | 0.821119 | 0.985713 | 0.985713 |

Higher numeric scores did not yield better classification performance here.

## Interpretation

Three planets provide very weak statistical support. The exact two-sided 95% confidence interval for recall is approximately 29.2% to 100%. This sample cannot establish population recall of at least 91.97% or general superiority over ExoMiner++. The advantage on the repeatedly inspected 230-event benchmark did not produce a measurable advantage in this pilot.

This selected sample has a different class distribution from the earlier benchmark. Labels and ExoMiner++ scores came from the same published release. Its upstream training history was not independently audited. Some secondary-eclipse diagnostics produced empty phase-window warnings, handled as missing measurements.

## Reproduction

Run `py -3.11 scripts/evaluate_unseen_eclipses.py` from the ASTROVET root.

Artifacts are in `artifacts/reports/unseen_eclipse_pilot`. They include the frozen checksums and excluded hosts in freeze.json, the candidate selection and verification flags in selection.csv, per-event predictions, aggregate metrics, Gaia matches and pixel evidence. The execution log is `artifacts/reports/unseen_eclipse_pilot_run.log`.
