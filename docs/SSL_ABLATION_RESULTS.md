# SSL feature comparison

The comparison uses the existing host-disjoint, selected TOI cohort. It measures how well three logistic regression models rank **known candidate events** using saved features. It does not test blind transit discovery, the full upload workflow, or a new external sample.

Each model uses the same training, validation, and test hosts. Its regularization value is selected on validation average precision. The test set has 263 events from 258 stars; 153 events have the positive CP/KP label (58.2%). No test labels are used to fit or select a model. The comparison uses raw ranking scores, without a probability calibrator or decision threshold.

| Features | Validation average precision | Test average precision | Test ROC AUC |
| --- | ---: | ---: | ---: |
| Physics only (11) | 0.7926 | 0.7696 | 0.6943 |
| SSL only (16) | 0.7995 | 0.8028 | 0.7655 |
| Physics and SSL (27) | 0.8135 | 0.8251 | 0.7768 |

With 1,000 paired host-bootstrap resamples, the combined model's test average precision exceeds physics-only by **0.0555** (95% interval **0.0077 to 0.1051**). Its advantage over SSL-only is **0.0223** (95% interval **-0.0165 to 0.0624**). These intervals describe sampling uncertainty within this selected cohort; they do not establish performance on other TESS populations.

Reproduce with `python scripts/compare_ssl_ablation.py --features FEATURES.npz --splits SPLITS.json --audit FEATURE_AUDIT.json --output ablation.json`. The three inputs are created by `scripts/train_ssl_physics_fusion.py`. The local run used feature, split, and audit SHA-256 hashes recorded in `artifacts/reports/ssl_ablation_comparison.json` (a local, ignored artifact).
