"""Train expanded SPOC DV CatBoost and compare against the frozen shared-candidate benchmark."""

import argparse
import itertools
import json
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
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder


RECALL_FLOOR = 126 / 137  # Prior benchmark reference, displayed as 91.97%.
VALIDATION_RECALL = 0.95  # Margin against recall drift between splits.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "feature-audit", "splits", "host-manifest", "ssl-checkpoint",
                 "cohort", "dv-dir", "reference-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference_dir
    baseline = AstrovetFusionModel.load(reference / "fusion_catboost_centroid.joblib")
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

    dv = verify_dv_rows(cohort, args.dv_dir, [*CENTROIDS, *DV_COLUMNS]).to_dict("records")
    centroid = np.column_stack((data["X"], np.stack([centroid_features(row) for row in dv])))
    centroid_names = [*data["feature_names"].tolist(), *CENTROID_FEATURE_NAMES]
    if centroid_names != baseline.feature_names:
        raise ValueError("The cached feature schema differs from the centroid baseline")

    trials = []
    best = None
    groups = tuple(DV_FIELDS)
    combinations = itertools.chain.from_iterable(itertools.combinations(groups, n) for n in (1, 2, 3))
    default_settings = baseline.classifier.get_params()
    for combination in combinations:
        measurements = pd.DataFrame(vetting_features(row, combination) for row in dv)
        matrix = np.column_stack((centroid, measurements.to_numpy(dtype=np.float32)))
        names = centroid_names + measurements.columns.tolist()
        pools = [Pool(matrix[mask], labels[mask], feature_names=names) for mask in (train, validation)]
        for depth, weight in itertools.product((3, 5, 6), (None, "Balanced")):
            classifier = CatBoostClassifier(**{
                **default_settings, "depth": depth, "auto_class_weights": weight,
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
            trial = {"groups": combination, "depth": depth, "class_weights": weight,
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
        "spoc_dv_vetting_groups": list(selected["groups"]),
        "validation_pr_auc": selected["validation_ap"], "evaluation_threshold": threshold,
        "model_selection": "Fewest validation false alarms summed across three recall targets; AP breaks ties.",
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    saved = AstrovetFusionModel.load(challenger.save(out / "fusion_catboost_dv_vetting.joblib"))

    paired = test & matched
    y = labels[paired]
    prior = pd.read_csv(reference / "predictions.csv").set_index("event", verify_integrity=True)
    if paired.sum() != 230 or y.sum() != 137 or set(ids[paired]) != set(prior.index):
        raise ValueError("The verified test population has changed")
    prior = prior.loc[ids[paired]]
    np.testing.assert_array_equal(prior.label, y)
    np.testing.assert_array_equal(prior.host, data["hosts"][paired])
    np.testing.assert_allclose(prior["ExoMiner++"], nasa.score.to_numpy()[paired], atol=1e-12, rtol=0)
    np.testing.assert_allclose(prior["CatBoost + centroids"], score(baseline, centroid[paired]), atol=1e-12, rtol=0)
    new_scores = score(saved, matrix[paired])
    np.testing.assert_allclose(new_scores, score(challenger, matrix[paired]), atol=1e-12, rtol=0)
    models = {
        "Centroid CatBoost": (prior["CatBoost + centroids"].to_numpy(), baseline.provenance["evaluation_threshold"]),
        "Expanded DV CatBoost": (new_scores, threshold),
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
            locked["Expanded DV CatBoost"]["recall"] >= RECALL_FLOOR
            and locked["Expanded DV CatBoost"]["precision"] > benchmark["precision"]
            and locked["Expanded DV CatBoost"]["fp"] < benchmark["fp"]
        ),
        "inputs": {key: fingerprint(getattr(args, key)) for key in
                   ("features", "feature_audit", "splits", "host_manifest", "ssl_checkpoint", "cohort")},
        "reference_predictions": fingerprint(reference / "predictions.csv"),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    prior.assign(expanded_dv_catboost=new_scores).reset_index().to_csv(out / "predictions.csv", index=False)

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
