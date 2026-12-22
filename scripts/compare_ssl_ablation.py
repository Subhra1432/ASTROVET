"""Compare physics and SSL feature groups on one frozen host-disjoint cohort.

This is an exploratory comparison of already extracted candidate features, not
an independent external validation or an end-to-end detection benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(features: Path, splits: Path, audit: Path, output: Path, resamples: int = 1000, seed: int = 42) -> dict:
    data = np.load(features, allow_pickle=False)
    names = data["feature_names"].tolist()
    X, y, hosts, row_ids = (data[key] for key in ("X", "y", "hosts", "row_ids"))
    split_doc = json.loads(splits.read_text(encoding="utf-8"))
    audit_doc = json.loads(audit.read_text(encoding="utf-8"))
    if names != audit_doc.get("feature_names"):
        raise ValueError("Feature names differ from extraction audit")
    if set(split_doc) != {"train", "validation", "calibration", "test"}:
        raise ValueError("Four named host partitions are required")
    host_sets = {name: set(map(int, part["hosts"])) for name, part in split_doc.items()}
    for left, right in itertools.combinations(host_sets, 2):
        if host_sets[left] & host_sets[right]:
            raise ValueError(f"Host overlap between {left} and {right}")
    indices = {}
    for name, part in split_doc.items():
        by_host = np.isin(hosts, part["hosts"])
        by_row = np.isin(row_ids, part["row_ids"])
        if not np.array_equal(by_host, by_row) or int(by_row.sum()) != part["events"]:
            raise ValueError(f"Feature membership does not match {name} split")
        indices[name] = np.flatnonzero(by_row)
        if len(np.unique(y[indices[name]])) != 2:
            raise ValueError(f"Both labels are required in {name}")
    if sum(map(len, indices.values())) != len(y):
        raise ValueError("Some feature rows are outside the recorded partitions")

    groups = {
        "physics_only": [i for i, name in enumerate(names) if not name.startswith("ssl_emb_")],
        "ssl_only": [i for i, name in enumerate(names) if name.startswith("ssl_emb_")],
        "physics_plus_ssl": list(range(len(names))),
    }
    if any(not columns for columns in groups.values()):
        raise ValueError("Both physics and SSL features are required")
    if any(name.startswith("baseline_") for name in names):
        raise ValueError("This comparison excludes catalog baseline features")
    results, predictions = {}, {}
    train, val, test = (indices[key] for key in ("train", "validation", "test"))
    for group_name, columns in groups.items():
        scaler = StandardScaler().fit(X[np.ix_(train, columns)])
        train_x = scaler.transform(X[:, columns])
        selected = None
        for c in (0.01, 0.1, 1.0, 10.0):
            model = LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=seed)
            model.fit(train_x[train], y[train])
            validation_ap = float(average_precision_score(y[val], model.predict_proba(train_x[val])[:, 1]))
            if selected is None or validation_ap > selected[0]:
                selected = (validation_ap, c, model)
        validation_ap, c, model = selected
        probabilities = model.predict_proba(train_x[test])[:, 1]
        predictions[group_name] = probabilities
        results[group_name] = {
            "feature_count": len(columns), "selected_C": c, "validation_average_precision": validation_ap,
            "test_average_precision": float(average_precision_score(y[test], probabilities)),
            "test_roc_auc": float(roc_auc_score(y[test], probabilities)),
        }

    test_hosts = hosts[test]
    host_rows = [np.flatnonzero(test_hosts == host) for host in np.unique(test_hosts)]
    rng = np.random.default_rng(seed)
    differences = {name: [] for name in ("physics_plus_ssl_minus_physics_only", "physics_plus_ssl_minus_ssl_only")}
    for _ in range(resamples):
        sampled = np.concatenate([host_rows[i] for i in rng.integers(len(host_rows), size=len(host_rows))])
        if len(np.unique(y[test][sampled])) != 2:
            continue
        ap = {name: average_precision_score(y[test][sampled], prediction[sampled]) for name, prediction in predictions.items()}
        differences["physics_plus_ssl_minus_physics_only"].append(float(ap["physics_plus_ssl"] - ap["physics_only"]))
        differences["physics_plus_ssl_minus_ssl_only"].append(float(ap["physics_plus_ssl"] - ap["ssl_only"]))
    for name, samples in differences.items():
        if not samples:
            raise ValueError("No valid two-class bootstrap resamples")
        differences[name] = {
            "point_difference": results["physics_plus_ssl"]["test_average_precision"] - results[name.rsplit("_minus_", 1)[1]]["test_average_precision"],
            "host_bootstrap_95_interval": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
            "valid_resamples": len(samples),
        }
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Exploratory selected-TOI feature ablation on the existing host-disjoint test partition; no external validation.",
        "selection": "C selected by validation average precision independently for each feature group; test predictions not used for fitting or selection.",
        "calibration": "No calibration or decision threshold compared; ranking metrics use raw classifier scores.",
        "input_sha256": {"features": sha256(features), "splits": sha256(splits), "audit": sha256(audit)},
        "test_events": len(test), "test_hosts": len(host_rows), "test_positive_prevalence": float(y[test].mean()),
        "groups": results, "paired_differences": differences,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "splits", "audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resamples < 100:
        parser.error("Use at least 100 host bootstrap resamples")
    report = evaluate(args.features, args.splits, args.audit, args.output, args.resamples, args.seed)
    print(json.dumps({"groups": report["groups"], "paired_differences": report["paired_differences"]}, indent=2))


if __name__ == "__main__":
    main()
