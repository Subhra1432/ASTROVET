# Transit consistency and geometry follow-up

The previous ASTROVET CatBoost run had ten false positives at 126 of 137 recovered planet events (91.97% recall). Eight of those ten were labeled FP and two were labeled FA in the reference TOI cohort. ExoMiner++ also scored five of the ten above 0.50. The ten labels identify benchmark errors. They do not by themselves establish whether the exact cause was a nearby eclipsing binary, a star on the target position, or a measurement artifact. [ExoMiner++ reference release](https://zenodo.org/records/15466293)

Two examples show why both diagnostics are useful. TIC 117689799 had nine consistently dimming events, but the SPOC estimate attributes only about 35% of the aperture flux to the target. TIC 93125144 had two adequately sampled primary windows and dimmed in only one. Its half-phase depth was much stronger than its median primary-window depth. These measurements justify additional scrutiny of both events.

This follow-up tested two sets of additional measurements.

- **Transit geometry and fit checks.** These include a grazing-transit margin, a comparison between observed depth and fitted radius ratio, a circular-orbit density check, relative depth and size errors, transit-shape fit agreement, secondary depth, and a comparison with the SPOC bootstrap detection threshold. The density estimate assumes a circular orbit and serves as a model input. Blending and eccentricity can also affect its value. [Transit light-curve geometry](https://arxiv.org/abs/astro-ph/0206228)
- **Individual transit checks.** ASTROVET remeasured each adequately sampled dip against its local baseline, estimated the variation in depth between events, checked for a half-period secondary dip, compared odd and even events, and compared depths in SAP and PDCSAP. The model can also use the FITS aperture crowding and flux fractions and TESS-band magnitude. These are screening diagnostics. A half-period check identifies possible eclipses near phase 0.5. [NASA TESS data products](https://heasarc.gsfc.nasa.gov/docs/tess/data_products.html)

The model fit used the existing train hosts and chose the feature group and settings from validation hosts. The threshold was chosen on those validation hosts to target 95% recall. Platt calibration used a separate partition. The reported test set was checked against the prior 230 candidates and their planet labels and published NASA scores. The historical cohort file still has a different checksum. Cached row labels and ephemerides were verified with the current cohort and source files as in the previous experiment. This is a retrospective comparison on a previously inspected benchmark.

## Benchmark results

Validation selected the 11 individual-transit and FITS-aperture features. The geometry group was evaluated alongside them. The selected model has 84 features.

| Model | Precision at 91.97% recall | False alarms at 91.97% recall | Average precision |
| --- | ---: | ---: | ---: |
| Previous ASTROVET expanded DV | 92.65% | 10 | 96.47% |
| Follow-up ASTROVET CatBoost | 92.65% | 10 | 97.11% |
| ExoMiner++ | 94.74% | 7 | 97.75% |

The descriptive equal-recall sweep recovered 126 of 137 planet events for each model. It cleared two of the old false alarms (TIC 93125144 and TIC 172464366) and introduced two (TIC 38603673 and TIC 432008938). At six or fewer false alarms, the follow-up model recovered at most 117 of 137 planet events (85.40% recall) on this sample.

At the validation-selected threshold of 0.38900, the follow-up recovered 131 of 137 planet events (95.62% recall) and produced 14 false alarms. The prior validation-selected threshold had the same recall and 13 false alarms. The follow-up did not meet the combined target. It remains an opt-in model. The test suite passed 107 tests and the real FITS CLI check reproduced the saved test score at report precision.

## Reproduce

Run from the ASTROVET project directory with the centroid and expanded DV benchmark artifacts available.

    $data = 'D:/Final Year Project/ASTROVET_data'
    $features = "$data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    py -3.11 scripts/compare_event_vetting.py --features "$features/planet_fusion_features.npz" --feature-audit "$features/planet_fusion_feature_audit.json" --splits "$features/astrovet_ssl_physics_fusion_splits.json" --host-manifest "$data/labels/planet_cohort/planet_ssl_host_split_manifest.json" --ssl-checkpoint artifacts/models/ssl_encoder_trainhosts_v1.npz --cohort "$data/labels/planet_cohort/planet_disposition_cohort.csv" --dv-dir "$data/raw/mast_tce_single_sector" --fits-dir "$data/raw/planet_disposition_lc_batch" --reference-dir artifacts/reports/centroid_comparison --expanded-dir artifacts/reports/dv_vetting_comparison --output-dir artifacts/reports/event_vetting_comparison

The output directory contains the trained model, scores for each candidate, benchmark metrics, the precision–recall chart, and an audit CSV with the old and new false alerts. The new model can be selected with 'astrovet explain' using the saved model artifact, the SSL checkpoint, the SPOC FITS file, and its Data Validation table.
