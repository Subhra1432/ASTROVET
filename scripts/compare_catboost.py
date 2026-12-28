"""Train a CatBoost head and compare it with the saved logistic fusion head."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from catboost import CatBoostClassifier, Pool, __version__ as catboost_version
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, roc_auc_score,
)

from evaluate_frozen_model import fingerprint
from train_ssl_physics_fusion import verify_ssl_host_partition
from astrovet.models.calibration import PlattCalibrator
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder


PARTITIONS = ("train", "validation", "calibration", "test")


def partition_masks(data, splits, source_hosts):
    if set(splits) != set(PARTITIONS):
        raise ValueError("Expected train, validation, calibration and test partitions")
    ids = data["row_ids"]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate event row IDs in feature bundle")
    masks = {}
    for name in PARTITIONS:
        split = splits[name]
        masks[name] = mask = np.isin(ids, split["row_ids"])
        actual_hosts = set(data["hosts"][mask].tolist())
        if (
            int(mask.sum()) != split["events"]
            or not np.array_equal(mask, np.isin(data["hosts"], split["hosts"]))
            or actual_hosts != set(split["hosts"])
            or not actual_hosts <= set(source_hosts[name])
            or set(data["y"][mask]) != {0, 1}
        ):
            raise ValueError(f"Invalid row, host or label membership in {name}")
    if np.any(sum(masks.values()) != 1):
        raise ValueError("Every feature row must belong to exactly one split")
    return masks


def summarize(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier": float(brier_score_loss(labels, scores)),
        "threshold": float(threshold),
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / (tp + fn)),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_for_recall(labels, scores, target):
    _, recall, thresholds = precision_recall_curve(labels, scores)
    return float(thresholds[recall[:-1] >= target][-1])


def paired_intervals(labels, hosts, baseline, challenger, threshold, seed):
    groups = [np.flatnonzero(hosts == host) for host in np.unique(hosts)]
    rng = np.random.default_rng(seed)
    keys = ("average_precision", "precision", "recall", "fp", "brier")
    deltas = {key: [] for key in keys}
    for _ in range(1000):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(labels[indices])) != 2:
            continue
        left = summarize(labels[indices], baseline[indices], 0.5)
        right = summarize(labels[indices], challenger[indices], threshold)
        for key in keys:
            deltas[key].append(right[key] - left[key])
    return {key: np.quantile(values, [.025, .975]).tolist() for key, values in deltas.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "features", "feature-audit", "splits", "host-manifest", "ssl-checkpoint", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline = AstrovetFusionModel.load(args.model)
    if not baseline.is_fitted or baseline.calibrator is None or not baseline.calibrator.is_fitted:
        raise ValueError("Expected the fitted, calibrated logistic baseline")
    if baseline.provenance.get("model_type") != "ssl_physics_late_fusion_logistic":
        raise ValueError("The baseline must be ASTROVET's existing logistic fusion model")

    audit = json.loads(args.feature_audit.read_text(encoding="utf-8"))
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    source_hosts = json.loads(args.host_manifest.read_text(encoding="utf-8"))["metadata"]["host_ids_by_split"]
    validate_ssl_checkpoint_compatibility(baseline, "ssl", args.ssl_checkpoint)
    verify_ssl_host_partition(SelfSupervisedTransitEncoder.load_checkpoint(args.ssl_checkpoint),
                              args.host_manifest, source_hosts)
    for key in ("ssl_checkpoint_sha256", "cohort_sha256"):
        if not audit.get(key) or audit[key] != baseline.provenance.get(key):
            raise ValueError(f"Model and feature audit disagree on {key}")

    with np.load(args.features, allow_pickle=False) as archive:
        data = {name: archive[name] for name in ("X", "y", "hosts", "row_ids", "feature_names")}
    names = data["feature_names"].tolist()
    features, labels = data["X"], data["y"]
    if (names != baseline.feature_names or len(names) != 27 or len(set(names)) != 27
            or any(name.startswith("baseline_") for name in names)
            or features.shape != (len(labels), len(names))):
        raise ValueError("Expected identical independent 27-feature schema")
    masks = partition_masks(data, splits, source_hosts)
    train, validation, calibration, test = (masks[name] for name in PARTITIONS)
    seed = 42
    trials = []
    best = None
    for depth, learning_rate, l2 in itertools.product((3, 5), (0.03, 0.07), (3, 10)):
        settings = dict(depth=depth, learning_rate=learning_rate, l2_leaf_reg=l2)
        model = CatBoostClassifier(
            **settings, iterations=600, loss_function="Logloss", eval_metric="Logloss",
            auto_class_weights="Balanced", random_seed=seed, thread_count=4,
            allow_writing_files=False, verbose=False,
        )
        model.fit(features[train], labels[train],
                  eval_set=(features[validation], labels[validation]),
                  use_best_model=True, early_stopping_rounds=40)
        ap = float(average_precision_score(labels[validation], model.predict_proba(features[validation])[:, 1]))
        trials.append({**settings, "validation_average_precision": ap, "trees": model.tree_count_})
        if best is None or ap > best[0]:
            best = ap, model
    classifier = best[1]
    classifier.set_feature_names(names)

    def baseline_scores(matrix):
        raw = baseline.classifier.predict_proba(baseline.feature_scaler.transform(matrix))[:, 1]
        return baseline.calibrator.calibrate_batch(raw)

    calibrator = PlattCalibrator().fit(classifier.predict_proba(features[calibration])[:, 1], labels[calibration])
    calibrator.provenance = "Host-disjoint calibration on the selected TOI cohort."

    def catboost_scores(matrix):
        return calibrator.calibrate_batch(classifier.predict_proba(matrix)[:, 1])

    baseline_validation = summarize(labels[validation], baseline_scores(features[validation]), 0.5)
    threshold = threshold_for_recall(labels[validation], catboost_scores(features[validation]),
                                     baseline_validation["recall"])

    # No configuration changes after accessing the original test predictions.
    test_labels, test_hosts = labels[test], data["hosts"][test]
    old_scores, new_scores = baseline_scores(features[test]), catboost_scores(features[test])
    old = summarize(test_labels, old_scores, 0.5)
    new = summarize(test_labels, new_scores, threshold)
    descriptive_threshold = threshold_for_recall(test_labels, new_scores, old["recall"])
    intervals = paired_intervals(test_labels, test_hosts, old_scores, new_scores, threshold, seed)

    model = AstrovetFusionModel(random_state=seed)
    model.classifier = classifier
    model.feature_names = names
    model.calibrator = calibrator
    model.is_fitted = True
    model.provenance = {**baseline.provenance, "model_type": "ssl_physics_late_fusion_catboost",
                        "evaluation_threshold": threshold, "catboost_version": catboost_version,
                        "training_events": int(train.sum()), "model_selection": "validation average precision"}
    model.provenance.pop("selected_C", None)
    model.provenance["validation_pr_auc"] = best[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = model.save(args.output_dir / "fusion_catboost.joblib")
    saved = AstrovetFusionModel.load(artifact)
    np.testing.assert_allclose(saved.calibrator.calibrate_batch(saved.classifier.predict_proba(features[test])[:, 1]),
                               new_scores, rtol=0, atol=1e-12)
    sample = features[test][:10]
    shap = saved.classifier.get_feature_importance(Pool(sample, feature_names=names), type="ShapValues", thread_count=1)
    margin = saved.classifier.predict(sample, prediction_type="RawFormulaVal")
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=1e-8, rtol=0)
    result = {
        "scope": "Historical selected TOI test split reused for a paired comparison. External validation remains separate.",
        "fingerprints": {key: fingerprint(getattr(args, key)) for key in
                         ("model", "features", "feature_audit", "splits", "host_manifest", "ssl_checkpoint")},
        "seed": seed, "catboost_version": catboost_version, "trials": trials,
        "split_counts": {name: {"events": int(mask.sum()), "hosts": int(len(np.unique(data["hosts"][mask]))),
                                "positives": int(labels[mask].sum())} for name, mask in masks.items()},
        "validation_recall_target": baseline_validation["recall"],
        "catboost_validation": summarize(labels[validation], catboost_scores(features[validation]), threshold),
        "logistic_test": old, "catboost_test": new,
        "catboost_test_at_0_50": summarize(test_labels, new_scores, 0.5),
        "catboost_test_descriptive_at_baseline_recall": summarize(test_labels, new_scores, descriptive_threshold),
        "catboost_minus_logistic_paired_host_bootstrap_95": intervals,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row_id", "tic_host", "label", "logistic_score", "catboost_score"))
        writer.writerows(zip(data["row_ids"][test], test_hosts, test_labels, old_scores, new_scores))

    figure, axes = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for label, probabilities, summary in [("Logistic", old_scores, old), ("CatBoost", new_scores, new)]:
        precision, recall, _ = precision_recall_curve(test_labels, probabilities)
        line, = axes.step(recall, precision, where="post", label=f"{label} (AP {summary['average_precision']:.3f})")
        axes.scatter(summary["recall"], summary["precision"], color=line.get_color(), zorder=3)
    axes.axhline(test_labels.mean(), color=".45", linestyle=":", label="Positive fraction")
    axes.set(xlim=(0, 1.01), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
             title=f"ASTROVET on the same {len(test_labels)} held-out TOI events")
    axes.legend(loc="lower left", frameon=False)
    axes.grid(alpha=.2)
    figure.savefig(args.output_dir / "precision_recall.png", dpi=300)
    plt.close(figure)
    print(json.dumps({"logistic": old, "catboost": new, "paired_intervals": intervals}, indent=2))


if __name__ == "__main__":
    main()
