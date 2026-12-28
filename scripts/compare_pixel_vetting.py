"""Compare the pre-existing ASTROVET score and validation-selected pixel vetting."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from collect_pixel_vetting import matched_rows
from compare_catboost import plt, summarize, threshold_for_recall
from compare_centroid_catboost import CENTROIDS, score, verify_dv_rows
from compare_event_vetting import read_fits_checks
from astrovet.models.centroid import CENTROID_FEATURE_NAMES, centroid_features
from astrovet.models.dv_vetting import DV_COLUMNS, vetting_features
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.models.pixel_vetting import pixel_adjusted_score


FLOOR = 126 / 137
VAL_TARGET = 0.94


def load_evidence(directory, events):
    evidence = []
    for event in events:
        path = directory / f"{event}.json"
        if not path.exists():
            raise ValueError(f"TPF retrieval has not finished for {event}")
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["event"] != event:
            raise ValueError(f"Unexpected cached pixel event: {event}")
        evidence.append(entry)
    return evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "splits", "cohort", "reference", "dv-dir", "fits-dir",
                 "ssl-checkpoint", "event-reference", "measurements", "output-dir"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    rows = matched_rows(args.features, args.splits, args.cohort, args.reference)
    val = rows.loc[rows.matched & rows.validation].reset_index(drop=True)
    test = rows.loc[rows.matched & rows.test].reset_index(drop=True)
    model = AstrovetFusionModel.load(args.event_reference / "fusion_catboost_event_vetting.joblib")
    validate_ssl_checkpoint_compatibility(model, "ssl", args.ssl_checkpoint)
    dv = verify_dv_rows(val, args.dv_dir, list(dict.fromkeys(
        (*CENTROIDS, *DV_COLUMNS, "tce_time0bt", "tce_duration")))).to_dict("records")
    with np.load(args.features, allow_pickle=False) as archive:
        index = pd.Index(archive["row_ids"]).get_indexer(val.row_id)
        if (index < 0).any():
            raise ValueError("Validation rows were not found in the feature cache")
        cached, names = archive["X"][index], archive["feature_names"].tolist()
    centroid = pd.DataFrame([centroid_features(row) for row in dv])
    expanded = pd.DataFrame(vetting_features(row, tuple(model.provenance["spoc_dv_vetting_groups"])) for row in dv)
    per_event = pd.DataFrame(read_fits_checks(dv, val, args.fits_dir))
    if model.provenance.get("extra_vetting_checks") != ["events"]:
        raise ValueError("Expected the saved event-check CatBoost")
    if [*names, *CENTROID_FEATURE_NAMES,
        *expanded.columns, *per_event.columns] != model.feature_names:
        raise ValueError("The validation feature order differs from the event CatBoost schema")
    val_scores = score(model, np.column_stack((cached, centroid, expanded, per_event)).astype(np.float32))
    val_evidence = load_evidence(args.measurements, val.event)
    if sum(r["status"] == "measured" for r in val_evidence) < len(val) * 0.6:
        raise ValueError("Insufficient pixel coverage on validation to select a reliable policy")
    val_y = val.target.to_numpy()
    best = None
    for offset, sig, events, penalty, bonus, weak in product(
        (0.65, 1.0, 1.5), (3, 6, 12), (1, 2), (0.5, 1.5, 3.0), (0.0, 0.3), (0.0, 0.7)
    ):
        policy = dict(min_offset_pixels=offset, min_off_target_significance=sig, min_events=events,
                      off_target_penalty=penalty, on_target_bonus=bonus, weak_signal_penalty=weak)
        adjusted = np.array([pixel_adjusted_score(s, e, policy) for s, e in zip(val_scores, val_evidence)])
        fp = []
        for target in (FLOOR, VAL_TARGET, 0.96):
            threshold = threshold_for_recall(val_y, adjusted, target)
            fp.append(int(np.sum((val_y == 0) & (adjusted >= threshold))))
        rank = (sum(fp), -average_precision_score(val_y, adjusted), penalty + bonus + weak)
        if best is None or rank < best[0]:
            best = rank, policy, adjusted
    _, policy, val_adjusted = best
    cutoff = threshold_for_recall(val_y, val_adjusted, VAL_TARGET)
    policy["threshold"] = cutoff

    prior = pd.read_csv(args.event_reference / "predictions.csv").set_index("event", verify_integrity=True)
    if len(test) != 230 or int(test.target.sum()) != 137 or set(test.event) != set(prior.index):
        raise ValueError("This run does not match the same 230 verified candidates")
    prior = prior.loc[test.event]
    np.testing.assert_array_equal(prior.label, test.target)
    np.testing.assert_allclose(prior["ExoMiner++"], test.exominer, atol=1e-12, rtol=0)
    test_evidence = load_evidence(args.measurements, test.event)
    base = prior.followup_catboost.to_numpy()
    new = np.array([pixel_adjusted_score(s, e, policy) for s, e in zip(base, test_evidence)])
    y = test.target.to_numpy()
    nasa = test.exominer.to_numpy()
    models = {
        "Event-check CatBoost": (base, float(model.provenance["evaluation_threshold"])),
        "ASTROVET with pixels": (new, cutoff),
        "ExoMiner++": (nasa, 0.5),
    }
    locked = {name: summarize(y, s, t) for name, (s, t) in models.items()}
    matched = {name: summarize(y, s, threshold_for_recall(y, s, FLOOR)) for name, (s, _) in models.items()}
    old_cut = matched["Event-check CatBoost"]["threshold"]
    new_cut = matched["ASTROVET with pixels"]["threshold"]
    predictions = prior.reset_index().assign(pixel_vetted_score=new).merge(
        pd.DataFrame(test_evidence), on="event", validate="one_to_one")
    predictions["previous_equal_recall_alert"] = base >= old_cut
    predictions["pixel_equal_recall_alert"] = new >= new_cut
    predictions["pixel_locked_alert"] = new >= cutoff
    audit = predictions[(y == 0) & ((base >= old_cut) | (new >= new_cut))].copy()
    audit["toi_disposition"] = test.disposition.to_numpy()[audit.index]
    passed = locked["ASTROVET with pixels"]
    order = pd.DataFrame({"label": y, "score": new}).groupby("score").label.agg(["sum", "count"]).sort_index(ascending=False)
    tp, fp = order["sum"].cumsum(), (order["count"] - order["sum"]).cumsum()
    report = {
        "candidate_count": len(y), "positives": int(y.sum()), "policy": policy,
        "validation_tpf_measured": sum(e["status"] == "measured" for e in val_evidence),
        "test_tpf_measured": sum(e["status"] == "measured" for e in test_evidence),
        "validation": summarize(val_y, val_adjusted, cutoff),
        "locked_thresholds": locked, "equal_recall_sweep": matched,
        "locked_meets_goal": passed["recall"] >= FLOOR and passed["fp"] <= 6,
        "maximum_recall_at_six_test_false_alarms": float(tp[fp <= 6].max() / y.sum()) if (fp <= 6).any() else 0.0,
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "pixel_policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictions.to_csv(out / "predictions.csv", index=False)
    audit.to_csv(out / "false_alarm_audit.csv", index=False)
    figure, axes = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for label, (scores, _) in models.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        line, = axes.step(recall, precision, where="pre", label=label)
        axes.scatter(locked[label]["recall"], locked[label]["precision"], color=line.get_color())
    axes.axvline(FLOOR, color=".45", linestyle=":", label="91.97% recall")
    axes.set(xlim=(.74, 1.005), ylim=(.6, 1.01), title="Pixel vetting on 230 verified TESS candidates",
             xlabel="Recall", ylabel="Precision")
    axes.legend(loc="lower left", frameon=False)
    axes.grid(alpha=.2)
    figure.savefig(out / "precision_recall.png", dpi=300)
    plt.close(figure)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
