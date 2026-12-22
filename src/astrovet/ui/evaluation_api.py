"""Read-only aggregation of saved evaluation artifacts and reports for the dashboard."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _aggregate_injection_trials(trials: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in trials:
        val = t.get(key)
        if val is not None:
            buckets[str(val)].append(t)

    def _sort_key(item: tuple[str, List[Dict[str, Any]]]) -> float:
        try:
            return float(item[0])
        except ValueError:
            return 0.0

    out: Dict[str, Dict[str, Any]] = {}
    for k, items in sorted(buckets.items(), key=_sort_key):
        n = len(items)
        rec = sum(1 for x in items if x.get("blind_recovered"))
        blind_ret = [float(x["blind_depth_retention"]) for x in items if x.get("blind_depth_retention") is not None]
        prot_ret = [float(x["protected_depth_retention"]) for x in items if x.get("protected_depth_retention") is not None]
        out[k] = {
            "trials": n,
            "recovered": rec,
            "blind_bls_new_signal_recovery_fraction": rec / n if n else 0.0,
            "blind_mean_depth_retention": sum(blind_ret) / len(blind_ret) if blind_ret else None,
            "protected_mean_depth_retention": sum(prot_ret) / len(prot_ret) if prot_ret else None,
        }
    return out


def build_evaluation_payload(report_root: Path, project_root: Path) -> Dict[str, Any]:
    """Load saved evaluation JSONs and figure metadata without retraining or running inference."""
    canonical_reports = project_root / "artifacts" / "reports"
    base_dir = report_root if (report_root / "frozen_model_host_bootstrap_v3.json").is_file() else canonical_reports

    bootstrap_v3 = _read_json(base_dir / "frozen_model_host_bootstrap_v3.json")
    test_eval = _read_json(base_dir / "frozen_model_test_evaluation.json")
    legacy_eval = _read_json(base_dir / "training_evaluation_report.json")
    inj_rec = _read_json(base_dir / "injection_recovery_paired_v2.json")
    learning_curve = _read_json(base_dir / "research_figures" / "training_data_learning_curve.json")
    perf_summary = _read_json(base_dir / "research_figures" / "astrovet_model_performance.json")
    ssl_ablation = _read_json(project_root / "docs" / "ssl_ablation_comparison.json")

    # Build injection-recovery period & duration breakdowns from saved trials
    inj_payload: Optional[Dict[str, Any]] = None
    if inj_rec:
        trials = inj_rec.get("trials") or []
        inj_payload = {
            "available": True,
            "source_artifact": "artifacts/reports/injection_recovery_paired_v2.json",
            "created_utc": inj_rec.get("created_utc"),
            "seed": inj_rec.get("seed"),
            "scientific_status": inj_rec.get("scientific_status"),
            "method": inj_rec.get("method"),
            "recovery_rule": inj_rec.get("recovery_rule"),
            "limitations": inj_rec.get("limitations") or [],
            "overall": inj_rec.get("overall"),
            "by_regime": inj_rec.get("by_regime"),
            "by_depth": inj_rec.get("by_depth"),
            "by_period": _aggregate_injection_trials(trials, "period_days") if trials else {},
            "by_duration": _aggregate_injection_trials(trials, "duration_hours") if trials else {},
            "regenerate_command": "py -3.11 scripts/evaluate_injection_recovery.py",
        }

    # Research figures catalog
    fig_dir = base_dir / "research_figures"
    fig_descriptions = {
        "astrovet_model_performance.png": "Overview summary of frozen fusion model test performance (263 TOI events, 258 hosts).",
        "model_metric_confidence_intervals.png": "95% host-cluster bootstrap confidence intervals (1,000 resamples).",
        "threshold_tradeoff.png": "Precision, recall, and F1 across decision thresholds 0.20-0.80.",
        "confusion_matrix_class_rates.png": "Recorded versus predicted labels: candidate counts and within-row percentages at threshold 0.50 on the selected TOI test set.",
        "training_data_learning_curve.png": "Labeled fusion-head learning curve across 20%-100% of training hosts (10 repeats).",
        "injection_recovery_by_depth.png": "Paired injection-recovery blind BLS recovery and depth retention by depth.",
        "injection_recovery_period_duration.png": "Paired injection-recovery breakdown by injected period and duration.",
    }
    figures: List[Dict[str, Any]] = []
    if fig_dir.is_dir():
        for png in sorted(fig_dir.glob("*.png")):
            if png.name == "toi700d_reference_cutout.png":
                continue  # Diagnostic comparison asset, not a model-evaluation figure.
            pdf_sibling = png.with_suffix(".pdf")
            figures.append({
                "id": png.stem,
                "filename": png.name,
                "png_url": f"/artifacts/reports/research_figures/{png.name}",
                "pdf_url": f"/artifacts/reports/research_figures/{pdf_sibling.name}" if pdf_sibling.is_file() else None,
                "description": fig_descriptions.get(png.name, "Saved ASTROVET evaluation figure."),
            })

    fusion_runs: List[Dict[str, Any]] = []
    if bootstrap_v3 or test_eval:
        fusion_runs.append({
            "id": "frozen_host_bootstrap_v3",
            "label": "Frozen Fusion Test Split (Host-Bootstrap v3)",
            "split": "held_out_test",
            "split_label": "Held-out Test Split (host-disjoint, 0 overlap)",
            "threshold": (bootstrap_v3 or {}).get("threshold", 0.5),
            "sample_counts": {
                "events": (bootstrap_v3 or {}).get("test_events") or (test_eval or {}).get("metadata", {}).get("test_sample_size"),
                "hosts": (bootstrap_v3 or {}).get("test_hosts") or (test_eval or {}).get("metadata", {}).get("test_hosts_count"),
                "positives": (bootstrap_v3 or {}).get("positives") or (test_eval or {}).get("metadata", {}).get("positive_count"),
                "negatives": (bootstrap_v3 or {}).get("negatives") or (test_eval or {}).get("metadata", {}).get("negative_count"),
                "host_overlap": (bootstrap_v3 or {}).get("host_partition_overlap", 0),
            },
            "scope": (bootstrap_v3 or {}).get("scope"),
            "provenance": (bootstrap_v3 or {}).get("provenance"),
            "metrics": (bootstrap_v3 or {}).get("metrics"),
            "confusion_matrix": (bootstrap_v3 or {}).get("confusion_matrix_tn_fp_fn_tp")
            or (perf_summary or {}).get("confusion_matrix_true_rows_predicted_columns"),
            "threshold_sweep": (test_eval or {}).get("decision_threshold_sweep"),
            "subgroups": (test_eval or {}).get("subgroup_performance"),
            "limitations": (bootstrap_v3 or {}).get("limitations") or [],
            "external_data_blocker": (test_eval or {}).get("external_data_blocker_disclosure"),
            "source_artifacts": [
                "artifacts/reports/frozen_model_host_bootstrap_v3.json",
                "artifacts/reports/frozen_model_test_evaluation.json",
            ],
            "regenerate_command": "py -3.11 scripts/evaluate_frozen_model.py",
        })

    if learning_curve:
        fusion_runs.append({
            "id": "learning_curve_toi",
            "label": "Labeled-Data Learning Curve (Train vs Validation)",
            "split": "validation_and_training",
            "split_label": "Training (in-sample) & Fixed Validation Split (C=10.0 previously selected on validation)",
            "threshold": 0.5,
            "sample_counts": {
                "original_training_events": learning_curve.get("original_training_events"),
                "original_training_hosts": learning_curve.get("original_training_hosts"),
                "fixed_validation_events": learning_curve.get("fixed_validation_events"),
                "fixed_validation_hosts": learning_curve.get("fixed_validation_hosts"),
            },
            "learning_curve": learning_curve,
            "source_artifacts": ["artifacts/reports/research_figures/training_data_learning_curve.json"],
            "regenerate_command": "py -3.11 scripts/plot_training_data_learning_curve.py",
        })

    legacy_runs: List[Dict[str, Any]] = []
    if legacy_eval:
        legacy_runs.append({
            "id": "tce_split_eval",
            "label": "TCE Catalog Split Evaluation (E vs B/J)",
            "split": "held_out_test",
            "split_label": "Held-out Test Split (host-grouped Astronet-Triage-v2)",
            "threshold": 0.5,
            "dataset_audit": legacy_eval.get("dataset_audit"),
            "split_manifest": legacy_eval.get("split_manifest"),
            "hyperparameter_selection": legacy_eval.get("hyperparameter_selection"),
            "test_evaluation": legacy_eval.get("test_evaluation"),
            "feature_coefficients": legacy_eval.get("feature_coefficients"),
            "source_artifacts": ["artifacts/reports/training_evaluation_report.json"],
        })

    models = [
        {
            "id": "fusion_ssl_physics",
            "name": "ASTROVET SSL + Physics Fusion (Deployed)",
            "checkpoint": "artifacts/models/fusion_classifier.joblib",
            "is_deployed": True,
            "task_type": "Classification-only (27 features: 11 physics + 16 SSL embeddings)",
            "class_definitions": {
                "positive": "CP/KP (Confirmed or Known Planet disposition in TOI follow-up cohort)",
                "negative": "FP/FA (False Positive or False Alarm disposition in TOI follow-up cohort)",
                "excluded": "PC/APC/UNSET (Unresolved candidates excluded from training/test evaluation)",
            },
            "split_method": "Host-grouped split (0 TIC host overlap across train/val/cal/test)",
            "data_source": "Selected TESS TOI follow-up cohort (1,771 labeled events total)",
            "runs": fusion_runs,
        },
        {
            "id": "legacy_tce_e_vs_bj",
            "name": "Legacy Tabular TCE Baseline (Blocked from Planet Vetting)",
            "checkpoint": "artifacts/models/tce_e_vs_bj_classifier.joblib",
            "is_deployed": False,
            "task_type": "Classification-only (12 tabular catalog features)",
            "class_definitions": {
                "positive": "E (Periodic eclipsing signal — includes both planets and eclipsing binaries)",
                "negative": "B/J (Contact binary or junk/noise)",
                "excluded": "S/N/NaN (Single transit, inconclusive, or unlabeled)",
            },
            "split_method": "Host-grouped split (19,145 unique hosts, 0 overlap)",
            "data_source": "Astronet-Triage-v2 TCE CSV catalog (19,157 valid labeled candidates)",
            "runs": legacy_runs,
        },
    ]

    return {
        "models": models,
        "ssl_ablation": ssl_ablation,
        "robustness": {
            "injection_recovery": inj_payload,
            "exominer_comparison": {
                "catalog_coverage": "NASA ExoMiner++ catalog lookup covers TESS SPOC 2-min S1-S67 when matched.",
                "container_mode": "Live Docker container execution is optional and requires a local ExoMiner++ Docker image; never claimed when unavailable.",
                "like_for_like_note": "Catalog reference scores and container inference scores are tracked separately from ASTROVET's 27-feature fusion score.",
            },
        },
        "research_figures": figures,
        "figure_urls": {
            f["id"]: {"png": f["png_url"], "pdf": f["pdf_url"]}
            for f in figures
        },
        "availability_notes": {
            "epoch_logs": {
                "available": False,
                "reason": "No epoch-by-epoch training logs exist for the SSL encoder or logistic fusion head.",
                "alternative_shown": "Labeled-data learning curve across 20%-100% of training hosts (10 repeats) is shown.",
            },
            "per_sample_roc_pr_arrays": {
                "available": False,
                "reason": "Per-sample test probability vectors are not stored in artifacts/reports/.",
                "alternative_shown": "7-point decision threshold sweep (0.20-0.80), confusion matrix at 0.50, and 95% bootstrap CIs are shown interactively; static figures are available in Research Figures.",
                "regenerate_command": "py -3.11 scripts/plot_research_performance.py",
            },
            "regression": {
                "available": False,
                "reason": "Deployed ASTROVET models are classification-only (no continuous regression target). Transit curve fitting is shown separately under Transit Fit Diagnostics.",
            },
        },
    }


def build_reports_index(report_root: Path, project_root: Path) -> Dict[str, Any]:
    """List saved candidate reports, diagnostic plots, and research figures."""
    candidate_reports: List[Dict[str, Any]] = []
    if report_root.is_dir():
        for md in sorted(report_root.glob("*_report.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            cid = md.stem.replace("_report", "")
            diag_png = report_root / f"{cid}_diagnostics.png"
            lc_png = report_root / f"{cid}_lightcurve.png"
            candidate_reports.append({
                "candidate_id": cid,
                "report_filename": md.name,
                "report_url": f"/artifacts/reports/{md.name}",
                "pdf_url": f"/api/report_pdf?candidate_id={cid}",
                "diagnostics_url": f"/artifacts/reports/{diag_png.name}" if diag_png.is_file() else None,
                "lightcurve_url": f"/artifacts/reports/{lc_png.name}" if lc_png.is_file() else None,
                "size_bytes": md.stat().st_size,
                "modified_utc": int(md.stat().st_mtime),
            })

    eval_payload = build_evaluation_payload(report_root, project_root)
    return {
        "candidate_reports": candidate_reports[:50],
        "research_figures": eval_payload["research_figures"],
    }


def _parse_binary_label(val: Any) -> Optional[int]:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in {"1", "1.0", "CP", "KP", "TRUE", "PLANET", "CONFIRMED", "KNOWN"}:
        return 1
    if s in {"0", "0.0", "FP", "FA", "FALSE", "FALSE_POSITIVE", "FALSE_ALARM"}:
        return 0
    return None


def evaluate_uploaded_dataset(
    file_bytes: bytes,
    filename: str,
    report_root: Path,
    project_root: Path,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate a user-uploaded labeled CSV/NPZ dataset and render fresh 4-panel figures."""
    import io
    from uuid import uuid4
    import joblib
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )

    if not file_bytes:
        raise ValueError("Uploaded dataset file is empty.")

    lower_name = (filename or "").lower()
    y_true_list: List[int] = []
    y_score_arr: Optional[np.ndarray] = None
    source_mode = ""

    if lower_name.endswith(".npz"):
        npz = np.load(io.BytesIO(file_bytes), allow_pickle=True)
        y_key = next((k for k in ("y", "y_true", "labels") if k in npz.files), None)
        if y_key is None:
            raise ValueError("NPZ dataset must contain 'y', 'y_true', or 'labels'.")
        raw_y = npz[y_key]
        valid_idx = []
        for idx, v in enumerate(raw_y):
            lbl = _parse_binary_label(v)
            if lbl is not None:
                y_true_list.append(lbl)
                valid_idx.append(idx)
        if len(set(y_true_list)) < 2:
            raise ValueError("Dataset must contain both positive (1/CP/KP) and negative (0/FP/FA) labels.")
        if "y_score" in npz.files or "scores" in npz.files:
            sk = "y_score" if "y_score" in npz.files else "scores"
            y_score_arr = np.asarray(npz[sk], dtype=float)[valid_idx]
            source_mode = "Precomputed scores in NPZ"
        elif "X" in npz.files:
            bundle = joblib.load(project_root / "artifacts" / "models" / "fusion_classifier.joblib")
            clf = bundle["classifier"]
            scaler = bundle.get("feature_scaler")
            X = np.asarray(npz["X"], dtype=float)[valid_idx]
            if scaler is not None:
                X = scaler.transform(X)
            y_score_arr = clf.predict_proba(X)[:, 1]
            source_mode = "Scored live with fusion_classifier.joblib"
        else:
            raise ValueError("NPZ dataset must include 'X' feature matrix or 'y_score' vector.")
    else:
        df = pd.read_csv(io.BytesIO(file_bytes))
        if df.empty:
            raise ValueError("Uploaded CSV has no rows.")
        col_map = {c.lower().strip(): c for c in df.columns}
        label_col = next((col_map[k] for k in ("label", "y_true", "y", "disposition", "tfopwg_disp", "target") if k in col_map), None)
        if label_col is None:
            raise ValueError("CSV must contain a label column ('label', 'y_true', 'y', or 'disposition').")

        parsed_labels = [_parse_binary_label(v) for v in df[label_col].tolist()]
        keep_mask = [lbl is not None for lbl in parsed_labels]
        df = df.loc[keep_mask].reset_index(drop=True)
        y_true_list = [lbl for lbl in parsed_labels if lbl is not None]
        if len(y_true_list) < 4 or len(set(y_true_list)) < 2:
            raise ValueError("Filtered CSV must have at least 4 rows with both positive (1/CP/KP) and negative (0/FP/FA) labels.")

        score_col = next((col_map[k] for k in ("y_score", "score", "probability", "prob", "astrovet_raw_score") if k in col_map), None)
        if score_col is not None:
            y_score_arr = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isfinite(y_score_arr)):
                raise ValueError(f"Score column '{score_col}' contains non-numeric or missing values.")
            source_mode = f"Precomputed scores from column '{score_col}'"
        else:
            bundle = joblib.load(project_root / "artifacts" / "models" / "fusion_classifier.joblib")
            feat_names = bundle.get("feature_names") or []
            missing = [f for f in feat_names if f not in df.columns]
            if missing:
                raise ValueError(
                    "CSV needs either a score column ('y_score', 'score', 'probability') "
                    f"or the fusion model feature columns. Missing: {', '.join(missing[:6])}"
                )
            X = df[feat_names].to_numpy(dtype=float)
            scaler = bundle.get("feature_scaler")
            if scaler is not None:
                X = scaler.transform(X)
            y_score_arr = bundle["classifier"].predict_proba(X)[:, 1]
            source_mode = "Scored live with fusion_classifier.joblib"

    y_true = np.asarray(y_true_list, dtype=int)
    y_score = np.clip(np.asarray(y_score_arr, dtype=float), 0.0, 1.0)
    y_pred = (y_score >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(brier_score_loss(y_true, y_score))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    # Calibration ECE (8 bins)
    n_bins = 8
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_x, bin_y, bin_err = [], [], []
    for i in range(n_bins):
        m = (y_score >= edges[i]) & (y_score <= edges[i + 1] if i == n_bins - 1 else y_score < edges[i + 1])
        if np.any(m):
            p_mean = float(np.mean(y_score[m]))
            y_frac = float(np.mean(y_true[m]))
            cnt = int(np.sum(m))
            ece += (cnt / len(y_true)) * abs(y_frac - p_mean)
            se = float(np.sqrt(max(1e-9, y_frac * (1.0 - y_frac) / cnt)))
            bin_x.append(p_mean)
            bin_y.append(y_frac)
            bin_err.append(1.96 * se)

    # Render 4-panel figure
    report_root.mkdir(parents=True, exist_ok=True)
    run_tag = uuid4().hex[:10]
    fig_name = f"dynamic_eval_{run_tag}.png"
    fig_path = report_root / fig_name

    fpr, tpr, _ = roc_curve(y_true, y_score)
    pr_p, pr_r, _ = precision_recall_curve(y_true, y_score)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9.2), dpi=150)
    fig.suptitle(
        f"ASTROVET Dynamic Dataset Evaluation | n={len(y_true)} ({int(y_true.sum())} pos, {int((1 - y_true).sum())} neg) | threshold={threshold:.2f}",
        fontsize=12.5, fontweight="bold",
    )

    ax = axs[0, 0]
    ax.plot(fpr, tpr, color="#1d4ed8", linewidth=2, label=f"ROC-AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
    ax.set_title("(a) Receiver operating characteristic")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axs[0, 1]
    ax.plot(pr_r, pr_p, color="#b45309", linewidth=2, label=f"Average precision = {pr_auc:.3f}")
    ax.axhline(float(np.mean(y_true)), linestyle="--", color="#94a3b8", linewidth=1, label=f"Prevalence = {np.mean(y_true):.2f}")
    ax.set_title("(b) Precision-recall")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axs[1, 0]
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1, label="Ideal calibration")
    if bin_x:
        ax.errorbar(bin_x, bin_y, yerr=bin_err, fmt="o-", color="#15803d", capsize=3, label=f"Observed (ECE={ece:.3f})")
    ax.set_title("(c) Calibration")
    ax.set_xlabel("Mean predicted score")
    ax.set_ylabel("Observed positive fraction")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axs[1, 1]
    ax.imshow(cm, cmap="Blues")
    for r_i in range(2):
        for c_i in range(2):
            val = cm[r_i][c_i]
            ax.text(c_i, r_i, str(val), ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if val > np.max(cm) * 0.5 else "#0f172a")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(f"(d) Confusion matrix | Acc={acc:.3f}, BalAcc={bal_acc:.3f}")

    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # Threshold sweep
    sweep = {}
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        yp = (y_score >= th).astype(int)
        cmat = confusion_matrix(y_true, yp, labels=[0, 1])
        sweep[f"threshold_{th}"] = {
            "threshold": th,
            "precision": round(float(precision_score(y_true, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, yp, zero_division=0)), 4),
            "true_negatives": int(cmat[0, 0]),
            "false_positives": int(cmat[0, 1]),
            "false_negatives": int(cmat[1, 0]),
            "true_positives": int(cmat[1, 1]),
        }

    return {
        "id": f"dynamic_{run_tag}",
        "label": f"Uploaded Dataset: {filename}",
        "source_mode": source_mode,
        "threshold": threshold,
        "sample_counts": {
            "events": int(len(y_true)),
            "positives": int(y_true.sum()),
            "negatives": int((1 - y_true).sum()),
        },
        "metrics": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "brier_score": brier,
            "ece": float(ece),
        },
        "confusion_matrix": cm,
        "threshold_sweep": sweep,
        "figure_url": f"/artifacts/reports/{fig_name}",
    }


def render_live_eval_chart_png(
    chart_type: str,
    report_root: Path,
    project_root: Path,
    candidate_id: Optional[str] = None,
) -> bytes:
    """Dynamically render Model Evaluation matplotlib PNG bytes from live session + JSON data."""
    import io
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    canonical_reports = project_root / "artifacts" / "reports"
    base_dir = report_root if (report_root / "frozen_model_host_bootstrap_v3.json").is_file() else canonical_reports

    fig = None
    try:
        if chart_type == "session_overview":
            session_log = report_root / "_session_runs.json"
            runs = []
            if session_log.is_file():
                try:
                    runs = json.loads(session_log.read_text(encoding="utf-8"))
                except Exception:
                    runs = []
            valid = [r for r in (runs or []) if r.get("astrovet_raw_score") is not None]
            if not valid:
                fig, ax = plt.subplots(figsize=(9, 3.6), dpi=140)
                ax.text(0.5, 0.5, "No FITS candidates analyzed yet in this session.\nAnalyze a FITS file in Candidate Review to populate live session charts.",
                        ha="center", va="center", fontsize=11, color="#334155")
                ax.set_axis_off()
            else:
                recent = valid[-12:]
                labels = [str(r["candidate_id"])[:16] for r in recent]
                scores = [float(r["astrovet_raw_score"]) * 100.0 for r in recent]
                snrs = [float(r.get("transit_snr") or 0.0) for r in recent]
                hl = candidate_id or recent[-1]["candidate_id"]
                colors = ["#2563eb" if r["candidate_id"] == hl else "#94a3b8" for r in recent]
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
                fig.suptitle(f"Live Session Evaluation ({len(recent)} FITS runs | Active: {hl})", fontsize=12, fontweight="bold")
                x = np.arange(len(recent))
                ax1.bar(x, scores, color=colors)
                ax1.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1, label="Threshold 50%")
                ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
                ax1.set_ylim(0, 105); ax1.set_ylabel("ASTROVET Score (/ 100)")
                ax1.set_title("ASTROVET Score by Analyzed Input"); ax1.legend(fontsize=8); ax1.grid(True, axis="y", alpha=0.25)
                ax2.bar(x, snrs, color=colors)
                ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
                ax2.set_ylabel("Transit Fit SNR"); ax2.set_title("Transit Fit SNR by Analyzed Input")
                ax2.grid(True, axis="y", alpha=0.25)

        elif chart_type == "frozen_metrics_ci":
            boot = _read_json(base_dir / "frozen_model_host_bootstrap_v3.json") or {}
            metrics = boot.get("metrics") or {}
            keys = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]
            names = ["ROC-AUC", "PR-AUC", "Accuracy", "Bal Acc", "Precision", "Recall", "F1"]
            vals = [float(metrics[k]["point_estimate"]) for k in keys if k in metrics]
            lows = [float(metrics[k]["point_estimate"]) - float(metrics[k]["lower_95"]) for k in keys if k in metrics]
            highs = [float(metrics[k]["upper_95"]) - float(metrics[k]["point_estimate"]) for k in keys if k in metrics]
            lbls = [n for k, n in zip(keys, names) if k in metrics]
            fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
            y = np.arange(len(lbls))
            ax.errorbar(vals, y, xerr=[lows, highs], fmt="o", color="#2563eb", ecolor="#60a5fa", capsize=4, markersize=6)
            ax.set_yticks(y); ax.set_yticklabels(lbls)
            ax.set_xlim(0.45, 1.0)
            ax.set_xlabel("Score (with 95% Host-Cluster Bootstrap CI)")
            ax.set_title(f"Held-Out TOI Test Metrics (n={boot.get('test_events', '?')} events, {boot.get('test_hosts', '?')} hosts)")
            ax.grid(True, axis="x", alpha=0.25)

        elif chart_type == "threshold_tradeoff":
            te = _read_json(base_dir / "frozen_model_test_evaluation.json") or {}
            sweep = sorted((te.get("decision_threshold_sweep") or {}).values(), key=lambda x: x["threshold"])
            th = [p["threshold"] for p in sweep]
            fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
            ax.plot(th, [p["precision"] for p in sweep], "o-", color="#2563eb", label="Precision")
            ax.plot(th, [p["recall"] for p in sweep], "s-", color="#059669", label="Recall")
            ax.plot(th, [p["f1"] for p in sweep], "^-", color="#d97706", label="F1 Score")
            ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Metric Value")
            ax.set_title("Decision Threshold vs Precision, Recall & F1 (Held-Out Test)")
            ax.legend(); ax.grid(True, alpha=0.25)

        elif chart_type == "learning_curve":
            lc = _read_json(base_dir / "research_figures" / "training_data_learning_curve.json") or {}
            rows = lc.get("summary") or []
            fr = [r["fraction_of_original_training_hosts"] * 100 for r in rows]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
            fig.suptitle("Labeled-Data Learning Curve (Frozen SSL Encoder, 10 Repeats)", fontsize=12, fontweight="bold")
            ax1.errorbar(fr, [r["validation_average_precision"]["mean"] for r in rows],
                         yerr=[r["validation_average_precision"]["sd"] for r in rows], fmt="o-", color="#2563eb", capsize=3, label="Val AP")
            ax1.errorbar(fr, [r["training_average_precision_in_sample"]["mean"] for r in rows],
                         yerr=[r["training_average_precision_in_sample"]["sd"] for r in rows], fmt="s--", color="#64748b", capsize=3, label="Train AP (in-sample)")
            ax1.set_xlabel("Training Hosts (%)"); ax1.set_ylabel("Average Precision"); ax1.legend(); ax1.grid(True, alpha=0.25)
            ax2.errorbar(fr, [r["validation_roc_auc"]["mean"] for r in rows],
                         yerr=[r["validation_roc_auc"]["sd"] for r in rows], fmt="o-", color="#059669", capsize=3, label="Val ROC-AUC")
            ax2.errorbar(fr, [r["validation_accuracy_at_0_50"]["mean"] for r in rows],
                         yerr=[r["validation_accuracy_at_0_50"]["sd"] for r in rows], fmt="^-", color="#d97706", capsize=3, label="Val Acc @0.50")
            ax2.set_xlabel("Training Hosts (%)"); ax2.set_ylabel("Score"); ax2.legend(); ax2.grid(True, alpha=0.25)

        elif chart_type == "injection_depth":
            inj = _read_json(base_dir / "injection_recovery_paired_v2.json") or {}
            by_d = sorted((inj.get("by_depth") or {}).items(), key=lambda kv: float(kv[0]))
            depths = [float(k) for k, _ in by_d]
            fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
            ax.plot(depths, [v["blind_bls_new_signal_recovery_fraction"] for _, v in by_d], "o-", color="#2563eb", label="Blind BLS Recovery")
            ax.plot(depths, [v["blind_mean_depth_retention"] for _, v in by_d], "s-", color="#d97706", label="Blind Depth Retention")
            ax.plot(depths, [v["protected_mean_depth_retention"] for _, v in by_d], "^-", color="#059669", label="Protected Depth Retention")
            ax.set_xscale("log"); ax.set_xlabel("Injected Depth (ppm)"); ax.set_ylabel("Fraction [0-1]")
            ax.set_title("Paired Injection-Recovery by Depth (120 Synthetic Trials)")
            ax.legend(); ax.grid(True, alpha=0.25)

        elif chart_type == "injection_period_duration":
            inj = _read_json(base_dir / "injection_recovery_paired_v2.json") or {}
            trials = inj.get("trials") or []
            by_p = _aggregate_injection_trials(trials, "period_days")
            by_dur = _aggregate_injection_trials(trials, "duration_hours")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
            fig.suptitle("Blind BLS Injection-Recovery by Period & Duration", fontsize=12, fontweight="bold")
            pk = list(by_p.keys()); dk = list(by_dur.keys())
            ax1.bar(pk, [by_p[k]["blind_bls_new_signal_recovery_fraction"] for k in pk], color="#2563eb")
            ax1.set_xlabel("Injected Period (days)"); ax1.set_ylabel("Recovery Fraction"); ax1.set_ylim(0, 1.05); ax1.grid(True, axis="y", alpha=0.25)
            ax2.bar(dk, [by_dur[k]["blind_bls_new_signal_recovery_fraction"] for k in dk], color="#0ea5e9")
            ax2.set_xlabel("Injected Duration (hours)"); ax2.set_ylabel("Recovery Fraction"); ax2.set_ylim(0, 1.05); ax2.grid(True, axis="y", alpha=0.25)

        else:
            fig, ax = plt.subplots(figsize=(8, 3), dpi=120)
            ax.text(0.5, 0.5, f"Unknown chart type: {chart_type}", ha="center", va="center")
            ax.set_axis_off()

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        return buf.getvalue()
    finally:
        if fig is not None:
            plt.close(fig)


def run_live_reproducibility_proof(project_root: Path, report_root: Path) -> Dict[str, Any]:
    """Execute real ASTROVET evaluation & figure scripts live and return verifiable proof."""
    import subprocess
    import sys
    import time

    steps: List[Dict[str, Any]] = []
    fig_out_dir = report_root / "live_proof_figs"
    fig_out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Real FITS audit on TIC 1942622 (if present) or SPOC 390651552
    fits_candidates = [
        project_root / "data" / "uploads" / "00532ea2af8a_20261212_093320_astronet_tess_ffi_s0039-0000000001942622_tess_v01_llc.fits",
        project_root / "data" / "raw" / "mast" / "tess_s0023_390651552_spoc_lc.fits",
    ]
    sample_fits = next((p for p in fits_candidates if p.is_file()), None)
    if sample_fits:
        t0 = time.perf_counter()
        try:
            from astropy.io import fits
            import numpy as np
            with fits.open(sample_fits) as hdul:
                d = hdul[1].data
                q = d["QUALITY"]
                good = int(np.sum(q == 0))
                bad = int(np.sum(q != 0))
                btjd0 = float(d["TIME"][q == 0][0])
                flux_col = "SAP_FLUX" if "SAP_FLUX" in d.names else ("PDCSAP_FLUX" if "PDCSAP_FLUX" in d.names else d.names[1])
                flux0 = float(d[flux_col][q == 0][0])
            steps.append({
                "name": "1. Real TESS FITS Binary Audit",
                "command": f"astropy.io.fits.open('{sample_fits.name}')",
                "exit_code": 0,
                "duration_sec": round(time.perf_counter() - t0, 3),
                "output": f"File: {sample_fits.name} ({sample_fits.stat().st_size} bytes) | Rows: {len(d)} | Accepted (QUALITY=0): {good} | Rejected: {bad} | First BTJD: {btjd0:.5f} | First {flux_col}: {flux0:.7f}",
            })
        except Exception as exc:
            steps.append({
                "name": "1. Real TESS FITS Binary Audit",
                "command": f"astropy.io.fits.open('{sample_fits.name}')",
                "exit_code": 1,
                "duration_sec": round(time.perf_counter() - t0, 3),
                "output": str(exc),
            })

    data_root = Path(r"D:\Final Year Project\ASTROVET_data\artifacts\models\planet_disposition_prototype\ssl_physics_fusion")
    features_npz = data_root / "planet_fusion_features.npz"
    splits_json = data_root / "astrovet_ssl_physics_fusion_splits.json"
    audit_json = data_root / "planet_fusion_feature_audit.json"
    model_joblib = project_root / "artifacts" / "models" / "fusion_classifier.joblib"
    inj_json = project_root / "artifacts" / "reports" / "injection_recovery_paired_v2.json"
    boot_out = report_root / "live_proof_bootstrap.json"

    if features_npz.is_file() and splits_json.is_file() and audit_json.is_file() and model_joblib.is_file():
        cmds = [
            (
                "2. Frozen Model Host-Bootstrap Evaluation",
                [
                    sys.executable, str(project_root / "scripts" / "evaluate_frozen_model.py"),
                    "--model", str(model_joblib),
                    "--features", str(features_npz),
                    "--splits", str(splits_json),
                    "--feature-audit", str(audit_json),
                    "--output", str(boot_out),
                    "--resamples", "200",
                ],
            ),
            (
                "3. Live Overview Performance Figure",
                [
                    sys.executable, str(project_root / "scripts" / "plot_research_performance.py"),
                    "--features", str(features_npz),
                    "--splits", str(splits_json),
                    "--model", str(model_joblib),
                    "--bootstrap-json", str(boot_out),
                    "--output-dir", str(fig_out_dir),
                ],
            ),
            (
                "4. Live Confusion Matrix, Tradeoff & Injection Figures",
                [
                    sys.executable, str(project_root / "scripts" / "plot_additional_research_figures.py"),
                    "--features", str(features_npz),
                    "--splits", str(splits_json),
                    "--model", str(model_joblib),
                    "--bootstrap-json", str(boot_out),
                    "--injection-json", str(inj_json),
                    "--output-dir", str(fig_out_dir),
                ],
            ),
        ]
        for label, cmd in cmds:
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True, timeout=90)
            out_txt = (proc.stdout or "").strip() or (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
            steps.append({
                "name": label,
                "command": " ".join(Path(c).name if i == 1 else c for i, c in enumerate(cmd[:2])) + " ...",
                "exit_code": proc.returncode,
                "duration_sec": round(time.perf_counter() - t0, 2),
                "output": out_txt[-800:],
            })
    else:
        steps.append({
            "name": "2. Frozen Model Evaluation Scripts",
            "command": "scripts/evaluate_frozen_model.py",
            "exit_code": 1,
            "duration_sec": 0.0,
            "output": "External ASTROVET_data feature bundle not found at D:\\Final Year Project\\ASTROVET_data\\...",
        })

    boot_data = _read_json(boot_out) or {}
    stamp = int(time.time())
    figures = [
        {"name": p.name, "url": f"/artifacts/reports/live_proof_figs/{p.name}?t={stamp}"}
        for p in sorted(fig_out_dir.glob("*.png"))
    ]
    return {
        "steps": steps,
        "bootstrap_summary": {
            "test_events": boot_data.get("test_events"),
            "test_hosts": boot_data.get("test_hosts"),
            "confusion_matrix": boot_data.get("confusion_matrix_tn_fp_fn_tp"),
            "metrics": boot_data.get("metrics"),
            "model_sha256": ((boot_data.get("provenance") or {}).get("model") or {}).get("sha256"),
        } if boot_data else None,
        "figures": figures,
    }
