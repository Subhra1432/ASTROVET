"""Evaluate ASTROVET CatBoost with event-matched SPOC DV centroid offsets."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from compare_catboost import (
    PARTITIONS, fingerprint, partition_masks, plt, precision_recall_curve,
    summarize, threshold_for_recall, verify_ssl_host_partition,
)
from astrovet.models.calibration import PlattCalibrator
from astrovet.models.centroid import CENTROID_COLUMNS, CENTROID_FEATURE_NAMES, centroid_features, dv_candidate_id
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder


KEY = ["ticid", "tce_plnt_num", "sectors"]
TIMING = ["tce_period", "tce_time0bt"]
CENTROIDS = [field for column in CENTROID_COLUMNS for field in (column, f"{column}_err")]


def verify_dv_rows(cohort, directory, diagnostic_columns=CENTROIDS):
    """Find the same TCE, timing and sector in the original two-minute SPOC DV statistics."""
    diagnostic_columns = list(diagnostic_columns)
    verified = pd.DataFrame(np.nan, index=cohort.index, columns=diagnostic_columns)
    for filename, rows in cohort.groupby("_source_file"):
        if not re.fullmatch(r"tess\d+-s\d+-s\d+_dvr-tcestats\.csv", filename):
            raise ValueError(f"Unexpected SPOC DV filename: {filename}")
        columns = list(dict.fromkeys(KEY + TIMING + diagnostic_columns))
        stats = pd.read_csv(directory / filename, usecols=columns, comment="#")
        matches = (rows[KEY + TIMING].reset_index(names="bundle_index")
                   .merge(stats, on=KEY, suffixes=("_cohort", ""), validate="many_to_one")
                   .set_index("bundle_index"))
        if len(matches) != len(rows):
            raise ValueError(f"Missing exact DV event keys in {filename}")
        for field in TIMING:
            np.testing.assert_allclose(matches[field], matches[f"{field}_cohort"], rtol=0, atol=1e-8)
        verified.loc[matches.index, diagnostic_columns] = matches[diagnostic_columns]
    return verified


def verify_nasa_scores(cohort, keys, labeled_path, unlabeled_path):
    fields = ["uid", "target_id", "tce_plnt_num", "score", "tce_period", "tce_time0bk"]
    labeled = pd.read_csv(labeled_path, usecols=fields + ["fold", "label"])
    unlabeled_map = dict(zip((
        "TCE ID", "TIC ID", "Planet Number", "ExoMiner Score",
        "Orbital Period [day]", "Transit Epoch [BTJD]",
    ), fields))
    unlabeled = pd.read_csv(unlabeled_path, usecols=list(unlabeled_map)).rename(columns=unlabeled_map)
    catalog = (pd.concat([labeled, unlabeled], ignore_index=True)
               .set_index("uid", verify_integrity=True).reindex(keys).reset_index(drop=True))
    matched = catalog.score.notna()
    if not catalog.loc[matched, "score"].between(0, 1).all():
        raise ValueError("NASA scores must be in [0, 1]")
    np.testing.assert_array_equal(catalog.loc[matched, "target_id"], cohort.loc[matched, "ticid"])
    np.testing.assert_array_equal(catalog.loc[matched, "tce_plnt_num"], cohort.loc[matched, "tce_plnt_num"])
    period = cohort.tce_period
    period_error = (catalog.tce_period / period - 1).abs()
    epoch_error = ((catalog.tce_time0bk - cohort.tce_time0bt + period / 2) % period - period / 2).abs()
    verified = matched & (period_error <= 0.005) & (epoch_error <= 0.08)
    catalog["relative_period_error"] = period_error
    catalog["epoch_error_days"] = epoch_error
    return catalog, verified.to_numpy()


def score(model, features):
    return model.calibrator.calibrate_batch(model.classifier.predict_proba(features)[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "features", "feature-audit", "splits", "host-manifest",
                 "ssl-checkpoint", "cohort", "dv-dir", "nasa-labeled", "nasa-unlabeled", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline = AstrovetFusionModel.load(args.model)
    validate_ssl_checkpoint_compatibility(baseline, "ssl", args.ssl_checkpoint)
    audit = json.loads(args.feature_audit.read_text(encoding="utf-8"))
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    hosts = json.loads(args.host_manifest.read_text(encoding="utf-8"))["metadata"]["host_ids_by_split"]
    verify_ssl_host_partition(SelfSupervisedTransitEncoder.load_checkpoint(args.ssl_checkpoint),
                              args.host_manifest, hosts)
    for field in ("cohort_sha256", "ssl_checkpoint_sha256"):
        if not audit.get(field) or audit[field] != baseline.provenance.get(field):
            raise ValueError(f"Feature audit disagrees with the baseline on {field}")

    with np.load(args.features, allow_pickle=False) as archive:
        data = {field: archive[field] for field in ("X", "y", "hosts", "row_ids", "feature_names")}
    labels, original = data["y"], data["X"]
    names = data["feature_names"].tolist()
    if names != baseline.feature_names or len(names) != 27 or any(n.startswith("baseline_") for n in names):
        raise ValueError("Expected the independent 27-feature CatBoost baseline")
    masks = partition_masks(data, splits, hosts)
    train, validation, calibration, test = (masks[name] for name in PARTITIONS)

    cohort = pd.read_csv(args.cohort, low_memory=False).iloc[data["row_ids"]].reset_index(drop=True)
    np.testing.assert_array_equal(cohort.ticid, data["hosts"])
    np.testing.assert_array_equal(cohort.target, labels)
    np.testing.assert_array_equal(cohort.disposition.map({"CP": 1, "KP": 1, "FP": 0, "FA": 0}), labels)
    dv = verify_dv_rows(cohort, args.dv_dir)
    centroid = np.stack([centroid_features(row) for row in dv.to_dict("records")])
    expanded = np.column_stack((original, centroid))
    names += list(CENTROID_FEATURE_NAMES)

    keys = [dv_candidate_id(row.ticid, row.tce_plnt_num, row.sectors) for row in cohort.itertuples()]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate candidate keys in the feature cohort")
    catalog, matched = verify_nasa_scores(cohort, keys, args.nasa_labeled, args.nasa_unlabeled)
    nasa = catalog.score.to_numpy()

    val_match, test_match = validation & matched, test & matched
    # Fit only on the historical training partition, using the previous head's settings
    # to isolate the effect of adding centroids.
    settings = baseline.classifier.get_params()
    classifier = CatBoostClassifier(**settings)
    classifier.fit(Pool(expanded[train], labels[train], feature_names=names),
                   eval_set=Pool(expanded[validation], labels[validation], feature_names=names),
                   use_best_model=True, early_stopping_rounds=40)
    model = AstrovetFusionModel(random_state=42)
    model.classifier = classifier
    model.feature_names = names
    model.calibrator = PlattCalibrator().fit(
        classifier.predict_proba(expanded[calibration])[:, 1], labels[calibration])
    model.calibrator.provenance = "Separate host-disjoint TOI calibration partition."
    model.is_fitted = True

    nasa_validation = summarize(labels[val_match], nasa[val_match], 0.5)
    target = nasa_validation["recall"]
    base_threshold = threshold_for_recall(labels[val_match], score(baseline, original[val_match]), target)
    dv_threshold = threshold_for_recall(labels[val_match], score(model, expanded[val_match]), target)
    model.provenance = {
        **baseline.provenance, "feature_names": names, "requires_spoc_dv_centroids": True,
        "evaluation_threshold": dv_threshold,
        "validation_pr_auc": summarize(
            labels[validation], score(model, expanded[validation]), dv_threshold
        )["average_precision"],
        "model_selection": "Prior CatBoost hyperparameters; host-disjoint validation early stopping",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = AstrovetFusionModel.load(model.save(args.output_dir / "fusion_catboost_centroid.joblib"))

    y = labels[test_match]
    models = {
        "ExoMiner++": (nasa[test_match], 0.5),
        "CatBoost": (score(baseline, original[test_match]), base_threshold),
        "CatBoost + centroids": (score(saved, expanded[test_match]), dv_threshold),
    }
    np.testing.assert_allclose(models["CatBoost + centroids"][0], score(model, expanded[test_match]), atol=1e-12)
    shap_sample = Pool(expanded[test_match][:12], feature_names=names)
    shap = saved.classifier.get_feature_importance(shap_sample, type="ShapValues", thread_count=1)
    np.testing.assert_allclose(shap.sum(axis=1), saved.classifier.predict(
        shap_sample, prediction_type="RawFormulaVal"), atol=1e-8)
    locked = {name: summarize(y, scores, cutoff) for name, (scores, cutoff) in models.items()}
    recall_targets = {"nasa_at_0.5": locked["ExoMiner++"]["recall"], "historical_0.87": 0.87}
    descriptive = {
        label: {name: summarize(y, scores, threshold_for_recall(y, scores, recall))
                for name, (scores, _) in models.items()}
        for label, recall in recall_targets.items()
    }
    output = {
        "cohort_hash_matches_historical_audit": fingerprint(args.cohort)["sha256"] == audit["cohort_sha256"],
        "raw_dv_key_and_ephemeris_verified_events": len(cohort),
        "inputs": {key: fingerprint(getattr(args, key)) for key in (
            "model", "features", "feature_audit", "splits", "host_manifest",
            "ssl_checkpoint", "cohort", "nasa_labeled", "nasa_unlabeled")},
        "counts": {name: {
            "events": int(mask.sum()), "nasa_matches": int((mask & matched).sum()),
            "nasa_key_matches_rejected_by_timing": int((mask & np.isfinite(nasa) & ~matched).sum()),
            "nasa_labeled_matches": int((mask & matched & catalog.fold.notna().to_numpy()).sum()),
            "with_centroid": int((mask & ((centroid[:, 3] == 1) | (centroid[:, 7] == 1))).sum()),
        } for name, mask in masks.items()},
        "matched_test_hosts": int(np.unique(data["hosts"][test_match]).size),
        "validation_recall_target": target, "locked_thresholds_test": locked,
        "test_recall_matched_sweeps_descriptive": descriptive,
        "winner_at_locked_threshold": (
            locked["CatBoost + centroids"]["recall"] >= locked["ExoMiner++"]["recall"]
            and locked["CatBoost + centroids"]["precision"] > locked["ExoMiner++"]["precision"]),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    predictions = pd.DataFrame({
        "event": np.asarray(keys)[test_match], "host": data["hosts"][test_match], "label": y,
        "nasa_fold": catalog.fold.to_numpy()[test_match],
        "nasa_label": catalog.label.to_numpy()[test_match],
        "nasa_period_fraction_error": catalog.relative_period_error.to_numpy()[test_match],
        "nasa_epoch_error_days": catalog.epoch_error_days.to_numpy()[test_match],
        **{name: scores for name, (scores, _) in models.items()},
    })
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)

    figure, axes = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for name, (scores, _) in models.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        line, = axes.step(recall, precision, where="pre",
                          label=f"{name} (AP {locked[name]['average_precision']:.3f})")
        axes.scatter(locked[name]["recall"], locked[name]["precision"], color=line.get_color(), zorder=3)
    axes.axhline(y.mean(), linestyle=":", color=".45", label="Positive fraction")
    axes.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03),
             title=f"Precision–recall on {len(y)} shared SPOC candidates")
    axes.legend(loc="lower left", frameon=False)
    axes.grid(alpha=.2)
    figure.savefig(args.output_dir / "precision_recall.png", dpi=300)
    plt.close(figure)
    print(json.dumps({k: v for k, v in output.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
