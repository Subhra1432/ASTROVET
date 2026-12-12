"""Evaluate an existing fusion head without fitting or selecting a threshold.

Host-cluster bootstrap preserves events belonging to the same star. This checks
the existing selected-cohort holdout; it does not create independent labels.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix, accuracy_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astrovet.models.fusion import AstrovetFusionModel  # noqa: E402
from astrovet.models.calibration import compute_calibration_metrics  # noqa: E402


def fingerprint(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def metrics(y, probability):
    prediction = probability >= .5
    scores = {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
    }
    scores.update(compute_calibration_metrics(y, probability))
    return {k: float(v) for k, v in scores.items() if np.isscalar(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "features", "splits", "feature-audit", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.resamples < 100:
        ap.error("Use at least 100 host resamples.")
    model = AstrovetFusionModel.load(args.model)
    audit = json.loads(args.feature_audit.read_text(encoding="utf-8"))
    for key in ("ssl_checkpoint_sha256", "cohort_sha256"):
        if not audit.get(key) or audit[key] != model.provenance.get(key):
            raise ValueError(f"Feature/model provenance mismatch: {key}")
    data = np.load(args.features, allow_pickle=False)
    if data["feature_names"].tolist() != model.feature_names:
        raise ValueError("Feature order does not match frozen model")
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    host_sets = {k: set(v["hosts"]) for k, v in splits.items()}
    for left, right in itertools.combinations(host_sets, 2):
        if host_sets[left] & host_sets[right]:
            raise ValueError(f"Host leakage between {left} and {right}")
    for name, split in splits.items():
        by_host = np.isin(data["hosts"], split["hosts"])
        by_row = np.isin(data["row_ids"], split["row_ids"])
        if not np.array_equal(by_host, by_row) or int(by_row.sum()) != split["events"]:
            raise ValueError(f"Feature row/host membership differs from {name} split")
    ix = np.isin(data["hosts"], splits["test"]["hosts"])
    y, hosts = data["y"][ix], data["hosts"][ix]
    if len(np.unique(y)) != 2 or not model.is_fitted or model.calibrator is None:
        raise ValueError("Requires a fitted calibrated model and a two-class test set")
    probability = model.calibrator.calibrate_batch(model.classifier.predict_proba(model.feature_scaler.transform(data["X"][ix]))[:, 1])
    point = metrics(y, probability)
    rng = np.random.default_rng(args.seed)
    groups = [np.flatnonzero(hosts == h) for h in np.unique(hosts)]
    bootstrap = []
    for _ in range(args.resamples):
        selected = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[selected])) == 2:
            bootstrap.append(metrics(y[selected], probability[selected]))
    intervals = {k: {"point_estimate": point[k], "bootstrap_mean": float(np.mean([b[k] for b in bootstrap])),
        "lower_95": float(np.quantile([b[k] for b in bootstrap], .025)), "upper_95": float(np.quantile([b[k] for b in bootstrap], .975))} for k in point}
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "scope": "Existing selected TOI cohort test split; not independent external validation. No fitting or threshold optimization performed.",
        "provenance": {k: fingerprint(getattr(args, k)) for k in ("model", "features", "splits", "feature_audit")},
        "test_events": len(y), "test_hosts": len(groups), "positives": int(y.sum()), "negatives": int(len(y)-y.sum()),
        "host_partition_overlap": 0, "threshold": .5,
        "bootstrap_unit": "TIC host, all its events sampled together", "valid_resamples": len(bootstrap),
        "metrics": intervals, "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y, probability >= .5).tolist(),
        "limitations": ["Historical training provenance is checked, but this run cannot prove that test labels were never previously inspected.", "Confidence intervals describe this selected cohort; they do not correct selection bias or distribution shift."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"test_events": len(y), "test_hosts": len(groups), "point_estimates": point}, indent=2))


if __name__ == "__main__":
    main()
