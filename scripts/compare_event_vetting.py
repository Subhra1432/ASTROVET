"""Test transit consistency and geometry on the frozen shared-candidate benchmark."""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, precision_recall_curve

from compare_catboost import PARTITIONS, fingerprint, partition_masks, plt, summarize, threshold_for_recall
from compare_centroid_catboost import CENTROIDS, score, verify_dv_rows, verify_nasa_scores
from train_ssl_physics_fusion import verify_ssl_host_partition
from astrovet.models.calibration import PlattCalibrator
from astrovet.models.centroid import CENTROID_FEATURE_NAMES, centroid_features, dv_candidate_id
from astrovet.models.dv_vetting import DV_COLUMNS, DV_FIELDS, vetting_features
from astrovet.models.vetting_checks import EXTRA_DV_COLUMNS, additional_dv_features, light_curve_checks
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder


RECALL_FLOOR = 126 / 137  # Prior benchmark reference, displayed as 91.97%.
VALIDATION_RECALL = 0.95  # Margin against recall drift between splits.


def read_fits_checks(dv, cohort, directory):
    manifest = json.loads((directory / "download_manifest.json").read_text(encoding="utf-8"))
    files = {
        (int(row["tic_id"]), int(row["sector"])): directory / Path(row["path"]).name
        for row in manifest["files"] if row["status"] in ("DOWNLOADED", "CACHED")
    }
    paths = [files[int(row.ticid), int(row.sectors.split("-")[0][1:])] for row in cohort.itertuples()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(light_curve_checks, paths, dv))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "feature-audit", "splits", "host-manifest", "ssl-checkpoint",
                 "cohort", "dv-dir", "fits-dir", "reference-dir", "expanded-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference_dir
    baseline = AstrovetFusionModel.load(args.expanded_dir / "fusion_catboost_dv_vetting.joblib")
    validate_ssl_checkpoint_compatibility(baseline, "ssl", args.ssl_checkpoint)
    audit = json.loads(args.feature_audit.read_text(encoding="utf-8"))
    hosts = json.loads(args.host_manifest.read_text(encoding="utf-8"))["metadata"]["host_ids_by_split"]
    verify_ssl_host_partition(SelfSupervisedTransitEncoder.load_checkpoint(args.ssl_checkpoint),
                              args.host_manifest, hosts)
    for key in ("cohort_sha256", "ssl_checkpoint_sha256"):
        if not audit.get(key) or audit[key] != baseline.provenance.get(key):
            raise ValueError(f"Feature audit disagrees with the centroid model on {key}")
    with np.load(args.features, allow_pickle=False) as archive:
        data = {field: archive[field] for field in ("X", "y", "hosts", "row_ids", "feature_names")}
    labels = data["y"]
    masks = partition_masks(data, json.loads(args.splits.read_text(encoding="utf-8")), hosts)
    train, validation, calibration, test = (masks[name] for name in PARTITIONS)

    cohort = pd.read_csv(args.cohort, low_memory=False).iloc[data["row_ids"]].reset_index(drop=True)
    np.testing.assert_array_equal(cohort.ticid, data["hosts"])
    np.testing.assert_array_equal(cohort.target, labels)
    np.testing.assert_array_equal(cohort.disposition.map({"CP": 1, "KP": 1, "FP": 0, "FA": 0}), labels)
    ids = np.array([dv_candidate_id(row.ticid, row.tce_plnt_num, row.sectors) for row in cohort.itertuples()])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate compound TCE IDs")
    nasa_labeled, nasa_unlabeled = (reference / f"nasa_{kind}.csv" for kind in ("labeled", "unlabeled"))
    nasa, matched = verify_nasa_scores(cohort, ids, nasa_labeled, nasa_unlabeled)
    val_paired = validation & matched

    columns = list(dict.fromkeys((*CENTROIDS, *DV_COLUMNS, *EXTRA_DV_COLUMNS, "tce_time0bt")))
    dv = verify_dv_rows(cohort, args.dv_dir, columns).to_dict("records")
    centroid = np.column_stack((data["X"], np.stack([centroid_features(row) for row in dv])))
    centroid_names = [*data["feature_names"].tolist(), *CENTROID_FEATURE_NAMES]
    groups = tuple(baseline.provenance["spoc_dv_vetting_groups"])
    measurements = pd.DataFrame(vetting_features(row, groups) for row in dv)
    expanded = np.column_stack((centroid, measurements.to_numpy(dtype=np.float32)))
    expanded_names = centroid_names + measurements.columns.tolist()
    if expanded_names != baseline.feature_names:
        raise ValueError("The cached feature schema differs from the expanded DV baseline")
    optional = {
        "geometry": pd.DataFrame(additional_dv_features(row) for row in dv),
        "events": pd.DataFrame(read_fits_checks(dv, cohort, args.fits_dir)),
    }
    print(f"Verified light curves and DV data for {len(dv)} candidates", flush=True)
    trials = []
    best = None
    default_settings = baseline.classifier.get_params()
    combinations = (("geometry",), ("events",), ("geometry", "events"))
    for combination in combinations:
        extra = pd.concat([optional[group] for group in combination], axis=1)
        matrix = np.column_stack((expanded, extra.to_numpy(dtype=np.float32)))
        names = expanded_names + extra.columns.tolist()
        pools = [Pool(matrix[mask], labels[mask], feature_names=names) for mask in (train, validation)]
        for depth, weight, rate in itertools.product((4, 6, 7), (None, "Balanced"), (0.035, 0.07)):
            classifier = CatBoostClassifier(**{
                **default_settings, "depth": depth, "auto_class_weights": weight, "learning_rate": rate,
            })
            classifier.fit(pools[0], eval_set=pools[1], use_best_model=True, early_stopping_rounds=40)
            val_scores = classifier.predict_proba(matrix[val_paired])[:, 1]
            val_labels = labels[val_paired]
            recall_grid = (RECALL_FLOOR, VALIDATION_RECALL, 0.97)
            false_alarms = [
                int(((val_scores >= threshold_for_recall(val_labels, val_scores, recall)) & (val_labels == 0)).sum())
                for recall in recall_grid
            ]
            ap = float(average_precision_score(val_labels, val_scores))
            rank = (sum(false_alarms), -ap)
            trial = {"checks": combination, "depth": depth, "class_weights": weight, "learning_rate": rate,
                     "validation_false_alarms": false_alarms, "validation_ap": ap,
                     "trees": classifier.tree_count_}
            trials.append(trial)
            if best is None or rank < best[0]:
                best = rank, classifier, matrix, names, trial

    _, classifier, matrix, names, selected = best
    challenger = AstrovetFusionModel(random_state=42)
    challenger.classifier = classifier
    challenger.feature_names = names
    challenger.is_fitted = True
    challenger.calibrator = PlattCalibrator().fit(
        classifier.predict_proba(matrix[calibration])[:, 1], labels[calibration])
    challenger.calibrator.provenance = "Separate host-disjoint TOI calibration partition."
    val_scores = score(challenger, matrix[val_paired])
    threshold = threshold_for_recall(labels[val_paired], val_scores, VALIDATION_RECALL)
    challenger.provenance = {
        **baseline.provenance, "feature_names": names,
        "extra_vetting_checks": list(selected["checks"]),
        "validation_pr_auc": selected["validation_ap"], "evaluation_threshold": threshold,
        "model_selection": "Fewest validation false alarms summed across three recall targets; AP breaks ties.",
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    saved = AstrovetFusionModel.load(challenger.save(out / "fusion_catboost_event_vetting.joblib"))

    paired = test & matched
    y = labels[paired]
    prior = pd.read_csv(args.expanded_dir / "predictions.csv").set_index("event", verify_integrity=True)
    if paired.sum() != 230 or y.sum() != 137 or set(ids[paired]) != set(prior.index):
        raise ValueError("The verified test population has changed")
    prior = prior.loc[ids[paired]]
    np.testing.assert_array_equal(prior.label, y)
    np.testing.assert_array_equal(prior.host, data["hosts"][paired])
    np.testing.assert_allclose(prior["ExoMiner++"], nasa.score.to_numpy()[paired], atol=1e-12, rtol=0)
    np.testing.assert_allclose(prior["expanded_dv_catboost"], score(baseline, expanded[paired]), atol=1e-12, rtol=0)
    new_scores = score(saved, matrix[paired])
    np.testing.assert_allclose(new_scores, score(challenger, matrix[paired]), atol=1e-12, rtol=0)
    models = {
        "Expanded DV CatBoost": (prior["expanded_dv_catboost"].to_numpy(), baseline.provenance["evaluation_threshold"]),
        "Follow-up CatBoost": (new_scores, threshold),
        "ExoMiner++": (prior["ExoMiner++"].to_numpy(), 0.5),
    }
    locked = {name: summarize(y, scores, cutoff) for name, (scores, cutoff) in models.items()}
    swept = {name: summarize(y, scores, threshold_for_recall(y, scores, RECALL_FLOOR))
             for name, (scores, _) in models.items()}
    benchmark = locked["ExoMiner++"]
    result = {
        "cohort_checksum_matches_original": fingerprint(args.cohort)["sha256"] == audit["cohort_sha256"],
        "verified_test_events": int(paired.sum()), "verified_test_hosts": int(prior.host.nunique()),
        "recall_floor": RECALL_FLOOR, "validation_recall_target": VALIDATION_RECALL,
        "validation_model_selection_recall_grid": [RECALL_FLOOR, VALIDATION_RECALL, 0.97],
        "validation": summarize(labels[val_paired], val_scores, threshold),
        "trials": trials, "selected": selected, "feature_names": names,
        "locked_thresholds_test": locked, "descriptive_test_threshold_sweep": swept,
        "beats_nasa_without_recall_loss": (
            locked["Follow-up CatBoost"]["recall"] >= RECALL_FLOOR
            and locked["Follow-up CatBoost"]["precision"] > benchmark["precision"]
            and locked["Follow-up CatBoost"]["fp"] < benchmark["fp"]
        ),
        "inputs": {key: fingerprint(getattr(args, key)) for key in
                   ("features", "feature_audit", "splits", "host_manifest", "ssl_checkpoint", "cohort")},
        "reference_predictions": fingerprint(args.expanded_dir / "predictions.csv"),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    predictions = prior.assign(followup_catboost=new_scores).reset_index()
    predictions.to_csv(out / "predictions.csv", index=False)
    old_alert = predictions.expanded_dv_catboost >= swept["Expanded DV CatBoost"]["threshold"]
    new_alert = predictions.followup_catboost >= swept["Follow-up CatBoost"]["threshold"]
    audit = predictions.loc[(predictions.label == 0) & (old_alert | new_alert)].copy()
    audit["previous_alert_at_equal_recall"] = old_alert[audit.index]
    audit["new_alert_at_equal_recall"] = new_alert[audit.index]
    audit["new_alert_at_validation_threshold"] = audit.followup_catboost >= threshold
    audit["exominer_alert_at_0_5"] = audit["ExoMiner++"] >= 0.5
    diagnostics = pd.concat(optional.values(), axis=1).loc[paired].assign(event=ids[paired])
    audit = audit.merge(diagnostics, on="event", validate="one_to_one")
    audit.to_csv(out / "false_alarm_audit.csv", index=False)

    figure, axes = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for name, (scores, _) in models.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        line, = axes.step(recall, precision, where="pre", label=name)
        axes.scatter(locked[name]["recall"], locked[name]["precision"], color=line.get_color(), zorder=3)
    axes.axvline(RECALL_FLOOR, linestyle=":", color=".4", label="91.97% recall floor")
    axes.set(xlabel="Recall", ylabel="Precision", xlim=(0.7, 1.005), ylim=(0.55, 1.01),
             title="High-recall comparison on 230 verified SPOC events")
    axes.legend(loc="lower left", frameon=False)
    axes.grid(alpha=.2)
    figure.savefig(out / "precision_recall.png", dpi=300)
    plt.close(figure)
    print(json.dumps({key: result[key] for key in (
        "selected", "locked_thresholds_test", "descriptive_test_threshold_sweep",
        "beats_nasa_without_recall_loss")}, indent=2))


if __name__ == "__main__":
    main()
