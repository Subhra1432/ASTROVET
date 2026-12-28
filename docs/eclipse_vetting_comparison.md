# Screening for eclipsing stars in ASTROVET

## Findings on the same 230 candidates

The TESS eclipse checks removed two of the eight earlier false alarms at the previous comparison cutoff of 0.5161084242 (rounded). They preserved all 126 previously retrieved planet events. Adding optional Gaia radial velocities produced five false alarms at the same overall recall, with three different planet events recovered. The TESS-only result is preferable when retaining every planet previously recovered is the priority.

The comparison contains 137 CP/KP and 93 FP/FA events on 226 hosts. Below, “false alarm” counts every FP or FA classified as a planet. It is separate from the specific catalog code FA. A result of 126/137 is 91.9708% recall.

| Method at matched test recall | Planets retrieved | False alarms | Precision |
| --- | ---: | ---: | ---: |
| Prior event-check CatBoost with pixels | 126 | 8 | 94.03% |
| Published ExoMiner++ scores | 126 | 7 | 94.74% |
| ASTROVET with TESS eclipse checks | 126 | 6 | 95.45% |
| ASTROVET with TESS eclipse checks and Gaia | 126 | 5 | 96.18% |

### Cutoff selection and limitations

The table above describes a sweep of the previously examined test set. The next table uses cutoffs computed on 217 other verified validation candidates. The first experiment applied the minimum recall target directly. After seeing the results, I also checked the 94% validation target from the earlier pixel experiment. That additional setting gives some margin for changes in recall, although it cannot guarantee a minimum on a new sample. The 94% Gaia setting recovered 126 planets with five false alarms, identical event by event to the matched-recall sweep.

| Method | Validation recall target | Cutoff | Test planets retrieved | Test recall | Test false alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel baseline | 91.97% | 0.485478 | 127 | 92.70% | 9 |
| TESS eclipse checks | 91.97% | 0.485478 | 127 | 92.70% | 7 |
| TESS and Gaia | 91.97% | 0.431184 | 125 | 91.24% | 4 |
| Prior pixel baseline | 94% | 0.417573 | 128 | 93.43% | 11 |
| TESS eclipse checks | 94% | 0.417573 | 128 | 93.43% | 8 |
| TESS and Gaia | 94% | 0.371391 | 126 | 91.97% | 5 |
| ExoMiner++ | Published score comparison | 0.500000 | 126 | 91.97% | 7 |

The eight errors informed feature design. This is a retrospective evaluation and offers no independent evidence of general superiority. Gaia supplies extra measurements unavailable to a TESS-only comparison. Among 230 test events, 214 had an unambiguous Gaia match and 153 had all four velocity measurements. Among 217 validation events, those counts were 203 and 153. Independent verification requires freezing the chosen workflow before evaluating a new host-disjoint set.

The 1,771 feature records matched their stored host IDs and binary labels. The current full cohort CSV differs in checksum from the archived feature audit. The source of the file-level change is unresolved. Original SPOC event keys, periods and epochs were checked against the raw DV tables. The 230 test keys, hosts, labels and prior pixel, CatBoost and NASA scores matched earlier predictions. All 230 Gaia-assisted decisions with the 94% validation target were also reproduced through the single-event command.

A separate 104-input CatBoost fit used the same training settings, 1,061 training events, 270 validation events for early stopping and 177 calibration events. It took 122 of 137 planets at six false alarms with a validation-derived cutoff. At matched recall it had seven false alarms. The existing CatBoost was therefore retained for the follow-up checks.

## Review of the previous eight

These outcomes compare the earlier pixel result with the Gaia-assisted setting that retrieved 126 planet events. A velocity range refers to Gaia's robust radial velocity amplitude in km/s.

| TESS event | Evidence | Outcome |
| --- | --- | --- |
| 16187321-1-S55 | Velocity range 35.41 over 25 measurements | Removed |
| 38603673-1-S7 | Twice-per-orbit variation of 872 ppm and velocity range 103.14. Weak pixel signal limits localization. | Removed by both screens |
| 43064903-1-S15 | FA label, low transit signal-to-noise of 8.95 and incomplete velocity evidence | Remains |
| 52548453-1-S33 | Velocity range 3.87 and no strong eclipse pattern | Remains |
| 99330090-1-S48 | Velocity range 28.02 over 30 measurements | Removed |
| 117689799-1-S54 | Velocity range 46.26 over 26 measurements. Aperture crowding complicates localization. | Removed |
| 198616607-1-S52 | Low signal-to-noise of 10.26, incomplete velocity evidence and inconsistent depths | Remains |
| 271581073-1-S27 | Odd/even statistic 9.55 and a 15.7% depth difference. NASA lists a nearby eclipsing binary. | Removed in TESS-only matched comparison, retained at lower Gaia cutoff |

The Gaia setting added 9804616-1-S4 as a false positive because its unchanged score of 0.4617 exceeded the new cutoff. Compared with the earlier matched-recall planet set, velocity warnings lowered 138168780-1-S19, 236387002-1-S24 and 281196902-1-S59 below the cutoff. The lower cutoff recovered 186812530-1-S7, 359271092-1-S9 and 405717754-1-S40.

## What changed

The new `eclipse-vet` step follows the existing event-check CatBoost and pixel-localization score. It checks whether the signal resembles a stellar eclipse even when the difference image peaks near the target. TESS pixels can contain more than one star. Neither a pixel position nor a warning proves which object produced the signal.

The photometric screen uses only good-quality two-minute SPOC observations from the reference sector. It measures 20 features. Events retain their original cycle numbers across gaps. A median on either side establishes the local brightness for measuring each primary dip. The code fits orbital harmonics outside the main and half-phase eclipse windows and searches for repeatable secondary dips at other phases, including eccentric orbits.

| Warning | Evidence required | Planet odds divided by |
| --- | --- | ---: |
| Alternating depths | SPOC odd/even depth statistic ≥9, local contrast ≥2 and median depth difference ≥10% | 2 |
| Tidal modulation | Twice-per-orbit amplitude ≥150 ppm and ≥10% of the dip, with coherence and phase repeatability both ≥0.8 | 10 |
| Repeated secondary | Local contrast ≥6, repeats in ≥66% of usable cycles, at least 10% of primary depth and stronger than brightenings by a factor ≥1.2 | 10 |
| Variable radial velocity | Optional Gaia DR3 match, ≥10 observations, goodness of fit >4, constancy p-value ≤0.01 and robust velocity range ≥10 km/s | 30 |

These are screening rules. Only the strongest discount applies. The resulting number ranks events for follow-up. It is not a calibrated probability. A second companion can affect the velocities even when the transit comes from a planet. The reference labels distinguish confirmed or known planets from false positives and false alarms. They cannot measure sensitivity to confirmed on-target binaries separately.

The optional velocity check queries [Gaia DR3 via VizieR](https://cdsarc.cds.unistra.fr/viz-bin/cat/I/355) using the public TESS coordinates. Within a 5 arcsecond query cone, it requires a unique match within 1.5 arcseconds using Gaia positions propagated to J2000. Missing, ambiguous and incomplete matches get no velocity penalty. No star was removed for missing velocities. The comparator uses the published [ExoMiner++ reference catalog](https://zenodo.org/records/15466293) only for event matching and evaluation.

## Reproduce

From the ASTROVET root with the previous event-check model, pixel measurements, SSL checkpoint, and sibling ASTROVET_data folder available, run

```powershell
py -3.11 scripts/collect_eclipse_features.py
py -3.11 scripts/collect_eclipse_gaia.py
py -3.11 scripts/compare_eclipse_vetting.py --with-gaia
py -3.11 scripts/train_eclipse_catboost.py
```

The second command retrieves the public measurements for the 447 validation and test candidates. Skip it and omit `--with-gaia` for a TESS-only analysis. The last command is a separate comparison of a directly retrained CatBoost model. It does not replace the event-check model. Outputs are in `artifacts/reports/eclipse_vetting`.

Use `py -3.11 -m astrovet.cli eclipse-vet --help` for one candidate. Supply the matching single-sector SPOC light curve, DV statistics, pixel score from the existing event-check model, and `eclipse_policy.json`. Use `--recall-buffer` for the 94% validation target or omit it for the original minimum target. For optional velocities, either pass the matched `gaia_dr3.csv` with `--gaia-table` or use `--query-gaia` to look up a new target. The latter sends the FITS target coordinates to VizieR. The dashboard default is unchanged.
