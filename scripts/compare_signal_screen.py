"""Retrospective rescore of the fixed 178 stars, using separate training and validation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from compare_catboost import summarize, threshold_for_recall
from compare_eclipse_vetting import load_benchmark
from astrovet.models.eclipse import binary_evidence, eclipse_adjusted_score
from astrovet.models.signal_screen import combine, signal_features

REPORTS = Path("artifacts/reports")
OLD = REPORTS/"unseen_expanded"
OUT = REPORTS/"expanded_vetting_v2"
DATA = Path("../ASTROVET_data")


def measurements(ids, verify):
    folder = REPORTS/"centroid_comparison"
    ref = pd.concat([pd.read_csv(folder/"nasa_labeled.csv"),
                     pd.read_csv(folder/"nasa_unlabeled.csv").rename(columns={
                         "TCE ID":"uid", "Orbital Period [day]":"tce_period",
                         "Transit Epoch [BTJD]":"tce_time0bk"})]).set_index("uid")
    hosts = set(int(event.split("-")[0]) for event in ids)
    records = {}
    for path in sorted((DATA/"raw/mast_tce_single_sector").glob("*.csv")):
        rows = pd.read_csv(path, comment="#", low_memory=False)
        use = rows.ticid.isin(hosts) & (rows.sectors == path.name.split("-")[1])
        for row in rows[use].to_dict("records"):
            event = f"{int(row['ticid'])}-{int(row['tce_plnt_num'])}-S{int(row['sectors'][1:])}"
            if event in ids:
                if event in records:
                    raise ValueError(f"Duplicate {event}")
                if event in verify:
                    period = row["tce_period"]
                    epoch = row["tce_time0bt"]
                    r = ref.loc[event]
                    phase = abs((epoch-r.tce_time0bk+period/2)%period-period/2)
                    if not (abs(period/r.tce_period-1) <= .005 and phase <= .08):
                        raise ValueError(f"Ephemeris mismatch {event}")
                records[event] = signal_features(row)
    if ids - records.keys():
        raise ValueError("Missing DV rows")
    return pd.DataFrame.from_dict(records, orient="index").astype("float32")


def main():
    OUT.mkdir(exist_ok=True)
    eclipse = REPORTS/"eclipse_vetting"
    x, y, train, val, _, pixel, *_ = load_benchmark(
        DATA, REPORTS, eclipse, Path("artifacts/models/ssl_encoder_trainhosts_v1.npz"))
    gaia = pd.read_csv(eclipse/"gaia_dr3.csv", index_col="event").reindex(x.index[val])
    base = np.array([eclipse_adjusted_score(s, binary_evidence(a, b))
                     for s, a, b in zip(pixel[val], x[val].to_dict("records"), gaia.to_dict("records"))])
    freeze = json.loads((OLD/"freeze.json").read_text())
    buffered = freeze["thresholds"]["tess_gaia"]["buffered_threshold"]
    np.testing.assert_allclose(threshold_for_recall(y[val], base, .94), buffered)
    chosen = pd.read_csv(OLD/"selection.csv", index_col="uid")
    pool = pd.read_csv(OLD/"eligible.csv", index_col="uid")
    reserved = set(freeze["excluded_hosts"]) | set(x.index.str.split("-").str[0].astype(int))
    assert len(chosen) == chosen.target_id.nunique() == 178 and not reserved.intersection(chosen.target_id)
    extra = pool[pool.label.isin(["EB", "NTP"]) &
                 ~pool.target_id.isin(reserved | set(chosen.target_id))].sort_values("selection").head(6000)
    assert extra.target_id.is_unique and len(extra) == 6000
    for table in (chosen, extra):
        np.testing.assert_array_equal(table.index.str.split("-").str[0].astype(int), table.target_id)
    labels = pd.Series(y[train], index=x.index[train], name="label")
    labels = pd.concat([labels, pd.Series(0, index=extra.index, name="label")])
    matrix = measurements(set(labels.index) | set(x.index[val]) | set(chosen.index), set(extra.index) | set(chosen.index))
    model = CatBoostClassifier(iterations=350, depth=6, learning_rate=.06, l2_leaf_reg=5,
                               auto_class_weights="Balanced", random_seed=42, thread_count=4,
                               allow_writing_files=False, verbose=False)
    model.fit(matrix.loc[labels.index], labels)
    valid = model.predict_proba(matrix.loc[x.index[val]])[:, 1]
    # Give both sources meaningful weight. Break validation FP ties by average precision.
    grid = []
    for weight in (.25, .5, .75):
        scores = combine(base, valid, weight)
        grid.append(dict(weight=weight, **summarize(y[val], scores, threshold_for_recall(y[val], scores, .94))))
    best = min(grid, key=lambda r: (r["fp"], -r["average_precision"]))
    policy = dict(weight=best["weight"], threshold=best["threshold"], validation=grid,
                  training=len(labels), additional_negatives=extra.label.value_counts().to_dict())
    (OUT/"policy.json").write_text(json.dumps(policy, indent=2))
    model.save_model(str(OUT/"screen.cbm"))
    labels.to_csv(OUT/"training.csv", index_label="event")
    pd.DataFrame(dict(label=y[val], gaia=base, screen=valid), index=x.index[val]).to_csv(OUT/"validation.csv")
    frame = pd.read_csv(OLD/"predictions.csv", index_col="event")
    assert frame.index.is_unique and set(frame.index) == set(chosen.index)
    frame = frame.loc[chosen.index]
    np.testing.assert_array_equal(frame.host, chosen.target_id)
    np.testing.assert_array_equal(frame.reference_label, chosen.label)
    np.testing.assert_array_equal(frame.label, chosen.positive.astype(int))
    np.testing.assert_allclose(frame["ExoMiner++"], chosen.score)
    model = CatBoostClassifier().load_model(str(OUT/"screen.cbm"))
    np.testing.assert_allclose(valid, model.predict_proba(matrix.loc[x.index[val]])[:, 1])
    frame["screen"] = model.predict_proba(matrix.loc[frame.index])[:, 1]
    frame["updated"] = combine(frame.gaia_score, frame.screen, best["weight"])
    runs = {"buffered": ("gaia_score", buffered), "standard": ("gaia_score", freeze["thresholds"]["tess_gaia"]["threshold"]),
            "updated": ("updated", best["threshold"]), "ExoMiner++": ("ExoMiner++", .5)}
    results = {k: summarize(frame.label.to_numpy(), frame[col].to_numpy(), cut) for k,(col,cut) in runs.items()}
    assert results["buffered"]["fp"] == 13 and results["buffered"]["tp"] == 74
    frame["before"] = frame.gaia_score >= buffered
    frame["after"] = frame.updated >= best["threshold"]
    frame.to_csv(OUT/"predictions.csv")
    errors = frame[(frame.label == 0) & (frame.before | frame.after)].copy()
    errors["status"] = np.select([~errors.after, ~errors.before], ["removed", "new"], default="retained")
    from catboost import Pool
    shap = model.get_feature_importance(Pool(matrix.loc[errors.index]), type="ShapValues")
    for sign, key in [(1, "supporting"), (-1, "opposing")]:
        errors[key] = [", ".join(matrix.columns[i] for i in np.argsort(-sign*row)[:3] if sign*row[i]>0)
                       for row in shap[:, :-1]]
    errors.join(matrix).to_csv(OUT/"false_alarm_audit.csv")
    (OUT/"results.json").write_text(json.dumps(results, indent=2))
    print(pd.DataFrame(results).T.round(5).to_string())
    print(errors[["reference_label","gaia_score","screen","updated","status"]].round(3))


if __name__ == "__main__":
    main()
