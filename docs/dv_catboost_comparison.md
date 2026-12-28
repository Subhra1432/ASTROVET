# ASTROVET expanded SPOC vetting benchmark

This experiment adds three groups of SPOC diagnostics to centroid CatBoost. It checks whether the model can reduce false alarms while recovering at least 126 of the 137 planet events on the previous 230-candidate benchmark.

- **Eclipse checks.** Odd-versus-even transit depths, possible secondary dips, brightening signals, and eclipse statistics help identify signals that could come from eclipsing stars.
- **Transit shape and physical plausibility.** Ingress fraction, fraction of orbit spent in transit, fitted radius and depth, impact parameter, and stellar properties characterize the observed signal.
- **Signal reliability.** Detection strength across transits, fit quality, and the difference between the core and halo aperture statistics help flag unstable or contaminated signals.

Inputs come from the original SPOC Data Validation tables. Sector, TIC and candidate number identify the event. They are excluded from model inputs along with TOI dispositions and NASA scores. Missing or invalid numerical measurements are represented as missing values. Signed statistics retain their sign. [MAST Data Validation tables](https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html) · [TESS data products documentation](https://ntrs.nasa.gov/citations/20205008729)

The feature groups and CatBoost settings were selected on the host-disjoint validation partition. The selection criterion was the sum of false alarms at three validation recall targets, with average precision as a tie-breaker. The score calibrator used the separate calibration partition. The decision threshold was set to achieve at least 95% recall on matched validation events. Matching is checked against the previous benchmark's candidate IDs, labels and NASA scores. This is a retrospective benchmark on a previously used test sample. [ExoMiner++ release](https://zenodo.org/records/15466293)

## Results on the same 230 candidates

Validation selected all three groups, adding 38 diagnostics for 73 total features. The expanded model's threshold of 0.36553 was fixed before test evaluation.

| Model at its fixed threshold | Precision | Recall | Planet events recovered | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Centroid CatBoost | 80.65% | 91.24% | 125 | 30 |
| Expanded DV CatBoost | 90.97% | 95.62% | 131 | 13 |
| Published ExoMiner++ scores at 0.50 | 94.74% | 91.97% | 126 | 7 |

With a descriptive test-set sweep at exactly 126 of 137 planet events (91.97% recall), the centroid model produced 30 false alarms and 80.77% precision. The expanded model produced 10 false alarms and 92.65% precision. ExoMiner++ had 7 false alarms and 94.74% precision. Test average precision rose from 89.73% to 96.47% for ASTROVET, compared with 97.75% for ExoMiner++. The expanded model met the recall requirement at its validation-set threshold. ExoMiner++ still led on precision and false alarms.

The historical cohort checksum remains different. All cached host and label rows and the original disk DV event ephemerides were rechecked. The same 230 test IDs, host IDs, labels, and NASA scores were confirmed against the prior prediction export.

## Reproduce

From the ASTROVET project directory, run the following with the [centroid benchmark](centroid_catboost_comparison.md) artifacts already available.

    $data = 'D:/Final Year Project/ASTROVET_data'
    $features = "$data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    py -3.11 scripts/compare_dv_catboost.py --features "$features/planet_fusion_features.npz" --feature-audit "$features/planet_fusion_feature_audit.json" --splits "$features/astrovet_ssl_physics_fusion_splits.json" --host-manifest "$data/labels/planet_cohort/planet_ssl_host_split_manifest.json" --ssl-checkpoint artifacts/models/ssl_encoder_trainhosts_v1.npz --cohort "$data/labels/planet_cohort/planet_disposition_cohort.csv" --dv-dir "$data/raw/mast_tce_single_sector" --reference-dir artifacts/reports/centroid_comparison --output-dir artifacts/reports/dv_vetting_comparison

The output includes the fitted artifact, metrics, per-candidate predictions and a precision–recall chart. To vet a new event using the expanded model, give the 'astrovet explain' command the matching two-minute SPOC FITS, the trained SSL checkpoint, the new model artifact, and the original SPOC statistics CSV via '--spoc-dv-table'.
