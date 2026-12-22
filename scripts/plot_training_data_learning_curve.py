"""Plot how supervised fusion-head scores vary with labeled training-set size.

The SSL encoder stays frozen. Host-stratified subsets of the original training
partition are fitted and scored on the fixed development validation partition.
That validation partition previously selected C, so this is a development
diagnostic, not an independent final performance estimate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from astrovet.models.fusion import AstrovetFusionModel  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/models/fusion_classifier.joblib")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/reports/research_figures")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two random host-subset repeats.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.features, allow_pickle=False)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    model = AstrovetFusionModel.load(args.model)
    if data["feature_names"].tolist() != model.feature_names:
        raise ValueError("Feature columns/order do not match the saved model")

    # Validate every original partition, including calibration/test, then use
    # only the original train and development-validation rows below.
    split_names = list(splits)
    for i, name in enumerate(split_names):
        spec = splits[name]
        mask_host = np.isin(data["hosts"], spec["hosts"])
        mask_row = np.isin(data["row_ids"], spec["row_ids"])
        if not np.array_equal(mask_host, mask_row) or int(mask_row.sum()) != int(spec["events"]):
            raise ValueError(f"{name} split host/row mismatch")
        for other in split_names[i + 1:]:
            if set(spec["hosts"]) & set(splits[other]["hosts"]):
                raise ValueError(f"Host leakage between {name} and {other}")

    train_spec, valid_spec = splits["train"], splits["validation"]
    train_mask = np.isin(data["hosts"], train_spec["hosts"])
    valid_mask = np.isin(data["hosts"], valid_spec["hosts"])
    x_train, y_train, hosts_train = data["X"][train_mask], data["y"][train_mask], data["hosts"][train_mask]
    x_valid, y_valid, hosts_valid = data["X"][valid_mask], data["y"][valid_mask], data["hosts"][valid_mask]
    if not np.isfinite(x_train).all() or not np.isfinite(x_valid).all():
        raise ValueError("Processed feature matrix contains non-finite values")
    if len(np.unique(y_train)) != 2 or len(np.unique(y_valid)) != 2:
        raise ValueError("Both disposition classes are required in train and validation")

    c_value = float(model.provenance["selected_C"])
    train_hosts = np.unique(hosts_train)
    host_label = {}
    for host in train_hosts:
        labels = np.unique(y_train[hosts_train == host])
        if len(labels) != 1:
            raise ValueError(f"Host {host} has multiple labels; class-stratified host sampling is ambiguous")
        host_label[host] = int(labels[0])
    host_groups = {label: np.asarray([h for h in train_hosts if host_label[h] == label]) for label in (0, 1)}
    if min(map(len, host_groups.values())) < 2:
        raise ValueError("Too few hosts in one class to make data-size subsets")

    fractions = [0.20, 0.40, 0.60, 0.80, 1.00]
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, float | int]] = []
    for fraction in fractions:
        for repeat in range(1, args.repeats + 1):
            if fraction == 1.0:
                selected_hosts = train_hosts
            else:
                selected_hosts = np.concatenate([
                    rng.choice(group, max(1, int(round(fraction * len(group)))), replace=False)
                    for group in host_groups.values()
                ])
            train_rows = np.flatnonzero(np.isin(hosts_train, selected_hosts))
            estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c_value, class_weight="balanced", max_iter=3000, random_state=args.seed),
            )
            estimator.fit(x_train[train_rows], y_train[train_rows])
            p_train = estimator.predict_proba(x_train[train_rows])[:, 1]
            p_valid = estimator.predict_proba(x_valid)[:, 1]
            rows.append({
                "fraction_of_original_training_hosts": fraction,
                "repeat": repeat,
                "train_hosts": len(selected_hosts),
                "train_events": len(train_rows),
                "validation_hosts": len(np.unique(hosts_valid)),
                "validation_events": len(y_valid),
                "training_average_precision_in_sample": average_precision_score(y_train[train_rows], p_train),
                "validation_average_precision": average_precision_score(y_valid, p_valid),
                "training_roc_auc_in_sample": roc_auc_score(y_train[train_rows], p_train),
                "validation_roc_auc": roc_auc_score(y_valid, p_valid),
                "validation_accuracy_at_0_50": accuracy_score(y_valid, p_valid >= 0.5),
                "validation_balanced_accuracy_at_0_50": balanced_accuracy_score(y_valid, p_valid >= 0.5),
            })

    csv_path = args.output_dir / "training_data_learning_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    metric_keys = (
        "training_average_precision_in_sample", "validation_average_precision",
        "training_roc_auc_in_sample", "validation_roc_auc",
        "validation_accuracy_at_0_50", "validation_balanced_accuracy_at_0_50",
    )
    for fraction in fractions:
        group = [r for r in rows if r["fraction_of_original_training_hosts"] == fraction]
        summary.append({
            "fraction_of_original_training_hosts": fraction,
            "mean_training_hosts": float(np.mean([r["train_hosts"] for r in group])),
            "mean_training_events": float(np.mean([r["train_events"] for r in group])),
            "runs": len(group),
            **{key: {"mean": float(np.mean([r[key] for r in group])), "sd": float(np.std([r[key] for r in group], ddof=1))} for key in metric_keys},
        })

    report = {
        "experiment": "labeled-data-size sensitivity of frozen-SSL-feature supervised fusion head",
        "label_mapping": model.provenance.get("label_mapping"),
        "original_training_events": len(y_train),
        "original_training_hosts": len(train_hosts),
        "fixed_validation_events": len(y_valid),
        "fixed_validation_hosts": len(np.unique(hosts_valid)),
        "validation_was_previously_used_to_select_C": True,
        "calibration_and_test_partitions_used": False,
        "sampling": "stratified by label at host level; include all events for selected hosts",
        "fractions": fractions,
        "repeats_per_fraction": args.repeats,
        "seed": args.seed,
        "fixed_logistic_C": c_value,
        "uncertainty": "mean +/- one standard deviation across random host subsets; descriptive variability, not a confidence interval",
        "training_metrics": "in-sample and expected to be optimistic",
        "encoder_training_history": "not available; this figure varies labeled fusion-head training data while the SSL encoder remains frozen",
        "provenance_sha256": {"model": sha256(args.model), "features": sha256(args.features), "splits": sha256(args.splits)},
        "summary": summary,
    }
    (args.output_dir / "training_data_learning_curve.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "figure.dpi": 160, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.5))
    fig.subplots_adjust(left=.07, right=.98, bottom=.24, top=.75, wspace=.32)
    x_events = np.asarray([s["mean_training_events"] for s in summary])

    def paired_panel(ax, train_key, valid_key, title, ylabel):
        for key, label, color, style in ((train_key, "Training (in-sample)", "#ba5b24", "--"), (valid_key, "Fixed validation", "#245b8f", "-")):
            mean = np.asarray([s[key]["mean"] for s in summary])
            sd = np.asarray([s[key]["sd"] for s in summary])
            ax.plot(x_events, mean, marker="o", lw=1.8, ls=style, color=color, label=label)
            ax.fill_between(x_events, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=.14)
        ax.set(xlabel="Labeled training events", ylabel=ylabel, title=title, ylim=(.55, .90))
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=7)

    paired_panel(axes[0], "training_average_precision_in_sample", "validation_average_precision", "(a) Average precision", "Average precision")
    paired_panel(axes[1], "training_roc_auc_in_sample", "validation_roc_auc", "(b) ROC-AUC", "ROC-AUC")
    for key, label, color in (("validation_accuracy_at_0_50", "Accuracy", "#39805a"), ("validation_balanced_accuracy_at_0_50", "Balanced accuracy", "#7555a5")):
        mean = np.asarray([s[key]["mean"] for s in summary])
        sd = np.asarray([s[key]["sd"] for s in summary])
        axes[2].plot(x_events, mean, marker="o", lw=1.8, color=color, label=label)
        axes[2].fill_between(x_events, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=.14)
    axes[2].set(xlabel="Labeled training events", ylabel="Score at threshold 0.50", title="(c) Validation classification", ylim=(.55, .75))
    axes[2].grid(alpha=.2)
    axes[2].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.set_xticks(x_events, [str(int(round(s['mean_training_events']))) for s in summary])
        ax.tick_params(axis='x', labelsize=8)
    fig.suptitle(
        f"ASTROVET labeled-data learning curve | {len(y_train)} train events from {len(train_hosts)} hosts\n"
        f"CP/KP vs FP/FA; fixed logistic C={c_value:g}; frozen SSL encoder",
        fontsize=12,
    )
    fig.text(.5, .035, "X axis = mean labeled events in each training subset (about 206, 413, 620, 827, and 1,033 hosts).\nShading = ±1 SD across host subsamples, not a confidence interval. Vertical axes are zoomed and do not start at zero.\nValidation previously selected C; calibration and test partitions were not used.", ha="center", fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"training_data_learning_curve.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"figure": str((args.output_dir / "training_data_learning_curve.png").resolve()), "runs": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
