"""Separate ablation. Refit the original CatBoost with the 20 new TESS measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

from astrovet.models.calibration import PlattCalibrator
from astrovet.models.fusion import AstrovetFusionModel
from astrovet.models.pixel_vetting import pixel_adjusted_score
from collect_eclipse_features import load_data
from compare_catboost import partition_masks, summarize, threshold_for_recall
from compare_centroid_catboost import score
from compare_eclipse_vetting import FLOOR, load_benchmark, report_row
from compare_pixel_vetting import load_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../ASTROVET_data"))
    parser.add_argument("--reports", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/ssl_encoder_trainhosts_v1.npz"))
    args = parser.parse_args()
    reports = args.reports
    out = reports / "eclipse_vetting"
    x, y, train, val, test, _, prior, _, pixel_policy = load_benchmark(
        args.data_root, reports, out, args.checkpoint)
    baseline = AstrovetFusionModel.load(reports / "event_vetting_comparison/fusion_catboost_event_vetting.joblib")
    data, _, events, directory = load_data(args.data_root)
    host_path = args.data_root / "labels/planet_cohort/planet_ssl_host_split_manifest.json"
    masks = partition_masks(data, json.loads((directory/"astrovet_ssl_physics_fusion_splits.json").read_text()),
                            json.loads(host_path.read_text())["metadata"]["host_ids_by_split"])
    calibration = masks["calibration"]
    # Inputs are quantitative SPOC measurements only. Never append identifiers or labels.
    measurements = x.filter(regex=r"^(dv_|check_|eb_)")
    names = [*data["feature_names"], *measurements.columns]
    if names[:-20] != baseline.feature_names or not all(n.startswith("eb_") for n in names[-20:]):
        raise ValueError("Unexpected eclipse feature schema")
    matrix = np.column_stack((data["X"], measurements)).astype(np.float32)
    classifier = CatBoostClassifier(**baseline.classifier.get_params())
    classifier.fit(Pool(matrix[train], y[train], feature_names=names),
                   eval_set=Pool(matrix[masks["validation"]], y[masks["validation"]], feature_names=names),
                   use_best_model=True, early_stopping_rounds=40)
    model = AstrovetFusionModel(random_state=42)
    model.is_fitted = True
    model.classifier = classifier
    model.feature_names = names
    model.calibrator = PlattCalibrator().fit(classifier.predict_proba(matrix[calibration])[:, 1], y[calibration])
    model.calibrator.provenance = "Separate host-disjoint TOI calibration partition."
    raw_val = score(model, matrix[val])
    model.provenance = {
        **baseline.provenance, "feature_names": names, "extra_vetting_checks": ["events", "eclipses"],
        "validation_pr_auc": float(average_precision_score(y[val], raw_val)),
        "evaluation_threshold": threshold_for_recall(y[val], raw_val, FLOOR),
        "model_selection": "Fixed event-check CatBoost settings with 20 extra eclipse measurements.",
    }
    saved = AstrovetFusionModel.load(model.save(out / "fusion_catboost_eclipses.joblib"))
    paired = val | test
    evidence = load_evidence(reports / "pixel_vetting/measurements", events[paired])
    raw = score(saved, matrix[paired])
    np.testing.assert_allclose(raw, score(model, matrix[paired]), atol=1e-12, rtol=0)
    adjusted = np.full(len(x), np.nan)
    adjusted[paired] = [pixel_adjusted_score(s, e, pixel_policy) for s, e in zip(raw, evidence)]
    threshold = threshold_for_recall(y[val], adjusted[val], FLOOR)
    stats = report_row(y[test], adjusted[test], threshold)
    stats["validation"] = summarize(y[val], adjusted[val], threshold)
    stats["trees"] = int(classifier.tree_count_)
    stats["features"] = len(names)
    stats["training_count"] = int(train.sum())
    stats["calibration_count"] = int(calibration.sum())
    (out / "refit_metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    prior[["host", "label"]].assign(refit_score=score(saved, matrix[test]), refit_pixel_score=adjusted[test],
                                     refit_alert=adjusted[test] >= threshold).to_csv(out / "refit_predictions.csv")
    pd.Series(classifier.get_feature_importance(), index=names, name="importance").sort_values(
        ascending=False).to_csv(out / "refit_importance.csv", index_label="feature")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
