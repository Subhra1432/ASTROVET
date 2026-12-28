# SPOC centroid features in ASTROVET CatBoost

ASTROVET now has an opt-in, 35-feature CatBoost model. It adds two SPOC difference-image offsets to the 27 existing physics and self-supervised light-curve features. One offset is measured relative to the out-of-transit image centroid and the other relative to the target's catalog position. For each, the model receives the offset, its uncertainty, the offset divided by uncertainty, and a flag indicating whether the measurement is usable. A negative offset, nonpositive uncertainty, or missing measurement leaves the numerical features missing. A measured zero with a valid uncertainty is allowed. A significant offset can indicate that the light dip originated from a nearby source. [MAST SPOC DV statistics](https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html)

## Benchmark

The experiment reused ASTROVET's existing host-disjoint train, validation, calibration and test partitions. It used the prior CatBoost settings, validation early stopping and the separate calibration partition. ExoMiner++ scores, catalog labels, and source identifiers are excluded from model inputs. ASTROVET thresholds were set on validation to target the recall achieved by ExoMiner++ at 0.50.

Of 263 ASTROVET test events, 230 across 226 hosts matched the official NASA release on TIC, TCE number, sector run, period (within 0.5%) and folded transit epoch (within 0.08 day). One exact-key match failed the timing check. The remaining 32 test events had no NASA key match. The shared sample contained 137 confirmed or known planet events and 93 false positives or alarms according to the ASTROVET TOI labels. Among the 230, 159 have a fold and label in NASA's cross-validation catalog and 71 are scored in its unlabeled catalog. This is a retrospective comparison using published NASA scores and a previously used ASTROVET holdout. [NASA release and catalogs](https://zenodo.org/records/15466293) · [ExoMiner++ paper](https://doi.org/10.3847/1538-3881/ae03a4)

| Model | Precision at 91.97% recall | False alarms at 91.97% recall | Average precision |
| --- | ---: | ---: | ---: |
| Existing CatBoost | 74.56% | 43 | 82.77% |
| CatBoost with centroids | 80.77% | 30 | 89.73% |
| ExoMiner++ | 94.74% | 7 | 97.75% |

All models recovered 126 of 137 positives in this descriptive, test-set threshold sweep. At the threshold set before scoring the test set, centroid CatBoost reached 91.24% recall and 80.65% precision, recovering one fewer positive than ExoMiner++ at 0.50. The centroid variant improved ASTROVET's precision at equal recall. ExoMiner++ led the comparison.

The current cohort CSV has a different SHA-256 from the one saved in the historical feature audit. The experiment checked every cached row's TIC and binary label against the current cohort and corroborated all 1,771 TCE identities and ephemerides with the original SPOC DV files before reading centroid values. The exact historical cohort bytes remain unverified. Results are scoped to the matched two-minute SPOC sample.

## Reproduce

Download the two complete labeled and unlabeled CSVs from the [NASA release archive](https://zenodo.org/records/15466293). The commands below use the local names 'nasa_labeled.csv' and 'nasa_unlabeled.csv'. The output includes the saved model, per-candidate predictions with the NASA timing checks, a metrics JSON, and a 300 DPI precision–recall plot.

    $data = 'D:/Final Year Project/ASTROVET_data'
    $features = "$data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    $out = 'artifacts/reports/centroid_comparison'
    py -3.11 scripts/compare_centroid_catboost.py --model artifacts/reports/catboost_comparison/fusion_catboost.joblib --features "$features/planet_fusion_features.npz" --feature-audit "$features/planet_fusion_feature_audit.json" --splits "$features/astrovet_ssl_physics_fusion_splits.json" --host-manifest "$data/labels/planet_cohort/planet_ssl_host_split_manifest.json" --ssl-checkpoint artifacts/models/ssl_encoder_trainhosts_v1.npz --cohort "$data/labels/planet_cohort/planet_disposition_cohort.csv" --dv-dir "$data/raw/mast_tce_single_sector" --nasa-labeled "$out/nasa_labeled.csv" --nasa-unlabeled "$out/nasa_unlabeled.csv" --output-dir $out

To score one candidate, pass the opt-in model to 'astrovet explain' with the matching two-minute SPOC light-curve FITS, the trained SSL checkpoint and the original TCE statistics CSV via '--spoc-dv-table'. The CSV supplies the ephemeris. The dashboard still uses the configured FITS-only model.
