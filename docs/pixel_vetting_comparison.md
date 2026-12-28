# ASTROVET target-pixel vetting

The pixel stage uses calibrated SPOC two-minute target pixel sequences from the public MAST archive. For each event it subtracts the mean in-transit image from the two nearby out-of-transit images. The stage stacks up to eight adequately sampled events and estimates where the dip originates. The target location comes from the FITS world coordinates. The diagnostic measures the offset, compares a point-source fit at the target with the best fit in the stamp, and checks whether other usable events favor the same displaced position. The fit uses an approximate point-source template. Its significance statistic is a screening measure. [NASA TESS Target Pixel File tutorial](https://heasarc.gsfc.nasa.gov/docs/tess/Target-Pixel-File-Tutorial.html)

The collector reads the relevant byte ranges from the archive's original FITS files. It checks the target and sector headers and matches exact cadence numbers and near-identical times to the corresponding light curve. The pixel stage leaves the base score as supplied if a target pixel check is unavailable. The benchmark selects a small score adjustment and threshold on the 217 matched validation candidates. It reuses the existing 230 test IDs and their reference labels. These are retrospective results on a previously inspected benchmark. [ExoMiner++ reference release](https://zenodo.org/records/15466293)

## Audit of the prior ten false alarms

Offsets are in detector pixels. An apparent offset can be uncertain at weak signal strength. A consistent on-target dip still allows an on-target eclipsing system or blending within a pixel.

| Candidate | Earlier status | Pixel offset | Difference image |
| --- | --- | ---: | --- |
| 16187321-1-S55 | Persistent | 0.00 | Favors target location |
| 43064903-1-S15 | Persistent | 0.00 | Favors target location |
| 52548453-1-S33 | Persistent | 0.23 | Peak close to target |
| 99330090-1-S48 | Persistent | 0.00 | Favors target location |
| 117689799-1-S54 | Persistent | 0.19 | Peak close to target despite aperture crowding |
| 198616607-1-S52 | Persistent | 0.00 | Favors target location |
| 271581073-1-S27 | Persistent | 0.00 | Favors target location |
| 412259468-1-S34 | Persistent | 2.04 | Strong, repeated displaced peak |
| 38603673-1-S7 | New in the previous run | 0.65 | Weak difference signal |
| 432008938-1-S8 | New in the previous run | 1.18 | Strong, repeated displaced peak |

## Benchmark results

Pixel measurements were available for all 217 validation candidates and all 230 test candidates. The validation-selected rule lowered the score when it found a sufficiently strong and repeatable displacement of at least 0.65 pixel. The score is an adjusted ranking score.

| Model | False alarms at 91.97% recall | Precision at 91.97% recall |
| --- | ---: | ---: |
| Previous ASTROVET event-check CatBoost | 10 | 92.65% |
| ASTROVET with target-pixel vetting | 8 | 94.03% |
| ExoMiner++ | 7 | 94.74% |

The equal-recall sweep recovered 126 of 137 planet events. It removed false alarms 412259468-1-S34 and 432008938-1-S8 and introduced zero new false alarms. At the threshold set on validation alone, pixel vetting recovered 128 of 137 planet events (93.43% recall) and produced 11 false alarms. The best descriptive recall with at most six false alarms was 117 of 137 (85.40%). The pixel stage therefore improved the equal-recall comparison and fell short of the combined target.

A full, locally downloaded TPF for 432008938-1-S8 reproduced all spatial diagnostics from its sparse archive retrieval. The benchmark is a reuse of previously inspected candidates.

## Reproduce

Run the collector and comparator from the project directory with the earlier centroid and event-vetting artifacts and downloaded two-minute light curves available.

    $data = 'D:/Final Year Project/ASTROVET_data'
    $f = "$data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    $out = 'artifacts/reports/pixel_vetting'
    py -3.11 scripts/collect_pixel_vetting.py --features "$f/planet_fusion_features.npz" --splits "$f/astrovet_ssl_physics_fusion_splits.json" --cohort "$data/labels/planet_cohort/planet_disposition_cohort.csv" --reference artifacts/reports/centroid_comparison --fits-dir "$data/raw/planet_disposition_lc_batch" --audit artifacts/reports/event_vetting_comparison/false_alarm_audit.csv --output "$out/measurements"
    py -3.11 scripts/compare_pixel_vetting.py --features "$f/planet_fusion_features.npz" --splits "$f/astrovet_ssl_physics_fusion_splits.json" --cohort "$data/labels/planet_cohort/planet_disposition_cohort.csv" --reference artifacts/reports/centroid_comparison --dv-dir "$data/raw/mast_tce_single_sector" --fits-dir "$data/raw/planet_disposition_lc_batch" --ssl-checkpoint artifacts/models/ssl_encoder_trainhosts_v1.npz --event-reference artifacts/reports/event_vetting_comparison --measurements "$out/measurements" --output-dir $out

For individual vetting, use 'astrovet pixel-vet' with the candidate ID, matching SPOC target pixel FITS and DV statistics table, the saved event-check CatBoost score, and 'pixel_policy.json'. The command writes the pixel evidence and adjusted score.
