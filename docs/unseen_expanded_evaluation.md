# Expanded evaluation on previously unused stars

This run evaluated 178 stars, with 78 confirmed planets and 100 reference negatives. Both ASTROVET screens used saved models and cutoffs with no fitting or tuning on this set.

| Workflow | Cutoff | Planets retrieved | False positives | Recall | Precision | Beats NASA precision and meets recall floor |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| TESS default | 0.485478 | 68 | 15 | 87.18% | 81.93% | No |
| TESS recall buffer | 0.417573 | 72 | 19 | 92.31% | 79.12% | No |
| Gaia default | 0.431184 | 72 | 11 | 92.31% | 86.75% | No |
| Gaia recall buffer | 0.371391 | 74 | 13 | 94.87% | 85.06% | No |
| ExoMiner++ | 0.500000 | 70 | 0 | 89.74% | 100.00% | No |

The target is observed recall of at least 126/137 (91.9708%) and strictly higher precision than ExoMiner++ at 0.50. The verification file includes exact two-sided 95% recall intervals. General superiority cannot be inferred from one selected sample.

## Data and independence

Fresh NASA Exoplanet Archive pscomppars and TOI tables supplied confirmed-planet labels and reference ephemerides. Matches required the same star, orbital period within 0.5% and epoch modulo period within the greater of 0.08 day or reference transit duration. The compound TESS event ID and ephemeris also had to match the published ExoMiner++ score and original SPOC statistics. Conflicting positive and negative reference labels were excluded.

The eligible pool contained 78 unused confirmed planet hosts. All 78 and 100 negative hosts were selected and frozen before inference. One event per star was chosen with a stable hash ordering independent of scores. Of the 78 planet labels, 74 matched pscomppars and four additional CP dispositions matched TOI. Negatives included 42 published eclipsing binaries, 57 non-transit phenomena and one updated TOI false positive. This chosen class balance differs from the earlier benchmark and affects precision.

Exclusions cover every original training, validation, calibration and test host, saved dashboard/report stars, and every star selected in the preceding pilot. All SSL encoder input stars were covered by the original manifest. The selected list contains 178 stars. Download or inference failures are recorded in metrics.json and are not replaced based on scores. Every successfully scored event remains in the common comparison.

ExoMiner++ scores come from its published catalog. This run does not reproduce NASA inference or independently audit its upstream training history. Updated confirmed-planet labels can postdate the score release.

## Artifacts

The artifacts/reports/unseen_expanded folder contains predictions.csv, selection.csv, eligible.csv, freeze.json, metrics.json, gaia.csv and verification.json. The frozen inputs and source checksums are independently checked after scoring. score_checkpoint.json retains eclipse features and individual pixel JSON files retain spatial evidence. Missing Gaia velocity measurements receive no velocity penalty.

Reproduce from the project root by running scripts/evaluate_expanded_unseen.py and then scripts/summarize_expanded_unseen.py with Python 3.11. The evaluator refuses changes to frozen selections, policies or source files.
