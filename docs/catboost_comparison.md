# CatBoost comparison on the original ASTROVET test split

The saved logistic head and the CatBoost challenger used the same frozen encoder and 27 features. The experiment checked all host partitions against the encoder's recorded pretraining inputs. The paired test contained 263 selected TESS Objects of Interest from 258 host stars, with 153 known or confirmed planet events and 110 false-positive or false-alarm events. This historical test split is useful for a paired comparison. A fresh external cohort is needed to verify generalization.

| Metric | Logistic at 0.50 | CatBoost at 0.4891 |
|---|---:|---:|
| Average precision | 0.8251 | 0.8208 |
| ROC-AUC | 0.7768 | 0.8052 |
| Precision | 0.7074 | 0.7514 |
| Recall | 0.8693 | 0.8889 |
| F1 | 0.7801 | 0.8144 |
| Brier score | 0.1903 | 0.1726 |
| False positives | 55 | 45 |
| False negatives | 20 | 17 |

The CatBoost threshold was selected on validation data to reach the baseline's validation recall. On the test split at the same numeric threshold of 0.50, CatBoost had 135 true positives and 43 false positives. The descriptive point at the baseline's test recall had 133 true positives and 42 false positives. This descriptive threshold was calculated after evaluation for interpretation of the curve.

The paired host-bootstrap 95% interval for the CatBoost minus logistic average precision difference was [-0.0504, 0.0464]. The real QLP upload and direct pipeline agreed on raw and calibrated scores, triage, and the CatBoost explanation. See the parity artifact for the full check.

## IEEE results paragraph

On 263 selected TOI candidate events from 258 held-out hosts, the CatBoost and logistic heads were evaluated using identical frozen SSL embeddings and physics features. Average precision was 0.8208 for CatBoost and 0.8251 for logistic regression, with a paired host-bootstrap 95% interval of [-0.0504, 0.0464] for the difference. At their prespecified operating points, the models recovered 136 and 133 positive events and flagged 45 and 55 negative events, respectively. These estimates apply to the selected TOI cohort.

## Reproduce locally

Run from the ASTROVET repository in PowerShell.

```powershell
py -3.11 -m pip install -e '.[catboost]'
$data = 'D:/Final Year Project/ASTROVET_data'
$features = "$data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
py -3.11 scripts/compare_catboost.py `
  --model artifacts/models/fusion_classifier.joblib `
  --features "$features/planet_fusion_features.npz" `
  --feature-audit "$features/planet_fusion_feature_audit.json" `
  --splits "$features/astrovet_ssl_physics_fusion_splits.json" `
  --host-manifest "$data/labels/planet_cohort/planet_ssl_host_split_manifest.json" `
  --ssl-checkpoint artifacts/models/ssl_encoder_trainhosts_v1.npz `
  --output-dir artifacts/reports/catboost_comparison
```

To select the experimental artifact for dashboard inference, run:

```powershell
./scripts/start_dashboard_with_trained_model.ps1 -Port 8082 -ModelArtifact artifacts/reports/catboost_comparison/fusion_catboost.joblib
```

The experiment thresholds apply to the binary comparison. The dashboard's existing review rules also use diagnostic flags and uncertainty. The dashboard uses CatBoost's Tree SHAP contributions on the raw classifier margin for explanations. The results directory contains `metrics.json`, `predictions.csv`, `precision_recall.png`, and the fitted artifact.
