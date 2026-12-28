"""Test eclipse screening on the same verified SPOC/ExoMiner++ events."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from collect_eclipse_features import load_data
from compare_catboost import PARTITIONS, fingerprint, partition_masks, summarize, threshold_for_recall
from compare_centroid_catboost import score, verify_nasa_scores
from compare_pixel_vetting import VAL_TARGET, load_evidence
from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility
from astrovet.models.pixel_vetting import pixel_adjusted_score

FLOOR = 126 / 137


def load_benchmark(data_root, reports, out, checkpoint):
    data, cohort, events, directory = load_data(data_root)
    splits = json.loads((directory / "astrovet_ssl_physics_fusion_splits.json").read_text())
    manifest = data_root / "labels/planet_cohort/planet_ssl_host_split_manifest.json"
    hosts = json.loads(manifest.read_text())["metadata"]["host_ids_by_split"]
    masks = partition_masks(data, splits, hosts)
    train, val, calibration, test = (masks[name] for name in PARTITIONS)
    for left in masks:
        for right in masks:
            if left != right and set(data["hosts"][masks[left]]) & set(data["hosts"][masks[right]]):
                raise ValueError("Host split leakage")
    ref = reports / "centroid_comparison"
    nasa, matched = verify_nasa_scores(cohort, events, ref/"nasa_labeled.csv", ref/"nasa_unlabeled.csv")
    val, test = val & matched, test & matched
    if val.sum() != 217 or test.sum() != 230 or data["y"][test].sum() != 137:
        raise ValueError("Changed frozen validation/test membership")
    ev = reports / "event_vetting_comparison/fusion_catboost_event_vetting.joblib"
    model = AstrovetFusionModel.load(ev)
    validate_ssl_checkpoint_compatibility(model, "ssl", checkpoint)
    audit = json.loads((directory / "planet_fusion_feature_audit.json").read_text())
    for key in ("cohort_sha256", "ssl_checkpoint_sha256"):
        if not audit[key] or audit[key] != model.provenance[key]:
            raise ValueError(f"Model disagrees with feature provenance on {key}")
    features = pd.read_csv(out / "measurements.csv", index_col="event", float_precision="round_trip")
    np.testing.assert_array_equal(features.index, events)
    original = features.filter(regex=r"^(dv_|check_)")
    if [*data["feature_names"], *original.columns] != model.feature_names:
        raise ValueError("Original feature schema mismatch")
    matrix = np.column_stack((data["X"], original)).astype(np.float32)
    pixel_dir = reports / "pixel_vetting"
    policy = json.loads((pixel_dir / "pixel_policy.json").read_text())
    paired = val | test
    raw = np.full(len(test), np.nan)
    raw[paired] = score(model, matrix[paired])
    pixel = np.full(len(test), np.nan)
    evidence = load_evidence(pixel_dir / "measurements", events[paired])
    pixel[paired] = [pixel_adjusted_score(s, row, policy) for s, row in zip(raw[paired], evidence)]
    prior = pd.read_csv(pixel_dir / "predictions.csv", index_col="event")
    if not prior.index.is_unique or set(prior.index) != set(events[test]):
        raise ValueError("The test set differs from the previous pixel audit")
    prior = prior.loc[events[test]]
    np.testing.assert_array_equal(prior.host, data["hosts"][test])
    np.testing.assert_array_equal(prior.label, data["y"][test])
    for col, values in [("ExoMiner++", nasa.score.to_numpy()), ("followup_catboost", raw),
                        ("pixel_vetted_score", pixel)]:
        np.testing.assert_allclose(prior[col], values[test], atol=1e-10, rtol=0)
    return features, data["y"], train, val, test, pixel, prior, cohort, policy


def at_most_six(labels, scores):
    """Count complete score ties. Thresholds are for retrospective description only."""
    series = pd.DataFrame({"y": labels, "s": scores}).groupby("s").y.agg(["sum", "count"])
    counts = series.sort_index(ascending=False).cumsum()
    valid = counts["count"] - counts["sum"] <= 6
    return int(counts.loc[valid, "sum"].max()) if valid.any() else 0


def report_row(labels, scores, threshold):
    locked = summarize(labels, scores, threshold)
    sweep = summarize(labels, scores, threshold_for_recall(labels, scores, FLOOR))
    return {
        "locked": locked,
        "equal_recall": sweep,
        "max_tp_with_six_fp": at_most_six(labels, scores),
        "locked_goal_met": locked["recall"] >= FLOOR and locked["fp"] <= 6,
        "equal_recall_goal_met": sweep["recall"] >= FLOOR and sweep["fp"] <= 6,
    }


def comparison_plot(out, summaries):
    """Make the fixed-cutoff result visually distinct from the retrospective sweep."""
    from compare_catboost import plt

    rows = [("pixel_same_validation_target", "Pixel baseline"), ("ExoMiner++", "ExoMiner++"),
            ("tess", "Eclipse checks"), ("tess_gaia", "Eclipses + Gaia")]
    rows = [(key, name) for key, name in rows if key in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    positions = np.arange(len(rows))
    for ax, kind, title in zip(axes, ("locked", "buffered", "equal_recall"),
                               ("91.97% validation target", "94% validation target", "91.97% matched test recall")):
        metrics = []
        for name, _ in rows:
            if kind == "buffered" and name == "pixel_same_validation_target":
                name = "pixel"
            metrics.append(summaries[name].get(kind, summaries[name]["locked"]))
        counts = [row["fp"] for row in metrics]
        ax.barh(positions, counts, height=0.52, color=["#8896a9", "#52647c", "#087679", "#044048"][:len(rows)])
        ax.axvline(6, color="#222", linestyle=":", linewidth=1)
        for idx, row in enumerate(metrics):
            ax.text(max(row["fp"], 6) + .18, idx, f"{row['fp']}  ({100*row['recall']:.2f}%)",
                    va="center", fontsize=9)
        ax.set_yticks(positions, [label for _, label in rows])
        ax.set_xlim(0, 16)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_title(title, loc="left", fontsize=11, pad=12, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.14, right=.99, top=.74, bottom=.21, wspace=.10)
    fig.suptitle("False alarms on the same 230 TESS candidates", x=.035, ha="left", fontsize=15, weight="bold")
    fig.text(.035, .059, "Parentheses show recall among 137 planets. The dotted line marks six false alarms. "
             "ExoMiner++ uses 0.50 in the first two panels.", fontsize=9)
    fig.text(.035, .014, "Retrospective comparison on previously inspected events. Gaia adds independent velocity data where available.", fontsize=9)
    fig.savefig(out / "comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    from astrovet.models.eclipse import binary_evidence, eclipse_adjusted_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../ASTROVET_data"))
    parser.add_argument("--reports", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/models/ssl_encoder_trainhosts_v1.npz"))
    parser.add_argument("--with-gaia", action="store_true")
    args = parser.parse_args()
    out = args.reports / "eclipse_vetting"
    x, y, train, val, test, pixel, prior, cohort, policy = load_benchmark(
        args.data_root, args.reports, out, args.checkpoint)
    summaries = {}
    results = prior.copy()
    results["toi_disposition"] = cohort.disposition.to_numpy()[test]
    results = results.join(x.filter(regex="^(eb_|dv_odd_even_depth_stat|dv_radius_earth|dv_model_snr)"))
    modes = {"tess": [None] * len(x)}
    if args.with_gaia:
        gaia = pd.read_csv(out / "gaia_dr3.csv", index_col="event", dtype={"Source": "string"})
        np.testing.assert_array_equal(gaia.index, x.index[val | test])
        gaia = gaia.reindex(x.index)
        modes["tess_gaia"] = gaia.to_dict("records")
        results = results.join(gaia[["Source", "separation_arcsec", "o_RV", "RVgof", "RVchi2", "RVamp"]])
    thresholds = {}
    measures = x.to_dict("records")
    challengers = {}
    for mode, velocities in modes.items():
        flags = pd.DataFrame([binary_evidence(row, rv) for row, rv in zip(measures, velocities)], index=x.index)
        adjusted = np.full(len(x), np.nan)
        paired = val | test
        adjusted[paired] = [eclipse_adjusted_score(s, f)
                            for s, f in zip(pixel[paired], flags[paired].to_dict("records"))]
        # The same minimum recall on validation for each new rule, before test metrics.
        cutoff = threshold_for_recall(y[val], adjusted[val], FLOOR)
        challengers[mode] = (adjusted, flags)
        # Additional sensitivity check using the previous pixel analysis's 94% validation target.
        # This alternative was evaluated after inspecting the first screen's test results.
        buffered = threshold_for_recall(y[val], adjusted[val], VAL_TARGET)
        thresholds[mode] = {
            "threshold": cutoff, "validation": summarize(y[val], adjusted[val], cutoff),
            "pixel_recall_target": VAL_TARGET, "buffered_threshold": buffered,
            "buffered_validation": summarize(y[val], adjusted[val], buffered),
        }
    (out / "eclipse_policy.json").write_text(json.dumps(thresholds, indent=2)+"\n", encoding="utf-8")
    summaries["pixel"] = report_row(y[test], pixel[test], policy["threshold"])
    comparable_cut = threshold_for_recall(y[val], pixel[val], FLOOR)
    summaries["pixel_same_validation_target"] = report_row(y[test], pixel[test], comparable_cut)
    summaries["ExoMiner++"] = report_row(y[test], prior["ExoMiner++"].to_numpy(), 0.5)
    old = (y[test] == 0) & prior.pixel_equal_recall_alert.to_numpy()
    np.testing.assert_array_equal(prior.pixel_equal_recall_alert,
                                  pixel[test] >= summaries["pixel"]["equal_recall"]["threshold"])
    if old.sum() != 8:
        raise ValueError("Previous false alarm set changed")
    in_audit = old.copy()
    for mode, (adjusted, flags) in challengers.items():
        cutoff = thresholds[mode]["threshold"]
        stats = report_row(y[test], adjusted[test], cutoff)
        stats["validation"] = thresholds[mode]["validation"]
        stats["buffered_validation"] = thresholds[mode]["buffered_validation"]
        stats["buffered"] = summarize(y[test], adjusted[test], thresholds[mode]["buffered_threshold"])
        stats["buffered_goal_met"] = stats["buffered"]["recall"] >= FLOOR and stats["buffered"]["fp"] <= 6
        stats["training_flag_counts"] = {
            name: {"positive": int(flags.loc[train & (y == 1), name].sum()),
                   "negative": int(flags.loc[train & (y == 0), name].sum())}
            for name in flags if name != "variable_velocity"
        }
        if mode == "tess_gaia":
            stats["coverage"] = {
                partition: {
                    "queried": int(mask.sum()),
                    "matched": int(gaia.loc[mask, "Source"].count()),
                    "rv_complete": int(gaia.loc[mask, ["o_RV", "RVgof", "RVchi2", "RVamp"]].notna().all(axis=1).sum()),
                    "rv_flags": int(flags.loc[mask, "variable_velocity"].sum()),
                } for partition, mask in (("validation", val), ("test", test))
            }
        results[mode+"_score"] = adjusted[test]
        results[mode+"_warnings"] = [" ".join(k for k, value in row.items() if value)
                                     for row in flags[test].to_dict("records")]
        for kind in ("locked", "equal_recall", "buffered"):
            selected = adjusted[test] >= stats[kind]["threshold"]
            results[mode+"_"+kind+"_alert"] = selected
            in_audit |= selected & (y[test] == 0)
            stats[kind]["removed_from_old_eight"] = int((old & ~selected).sum())
            stats[kind]["new_vs_old_eight"] = int((~old & selected & (y[test] == 0)).sum())
            old_tp = (y[test] == 1) & prior.pixel_equal_recall_alert.to_numpy()
            stats[kind]["lost_planets_vs_pixel_equal"] = int((old_tp & ~selected).sum())
            stats[kind]["gained_planets_vs_pixel_equal"] = int((~old_tp & selected & (y[test] == 1)).sum())
        summaries[mode] = stats
    results.to_csv(out / "predictions.csv")
    results.loc[in_audit].to_csv(out / "false_alarm_audit.csv")
    results.loc[old].to_csv(out / "original_eight.csv")
    changed = results.filter(regex=r"^tess.*_alert$").ne(results.pixel_equal_recall_alert, axis=0).any(axis=1)
    results.loc[changed & (results.label == 1)].to_csv(out / "planet_changes.csv")
    audit = args.data_root / "artifacts/models/planet_disposition_prototype/ssl_physics_fusion/planet_fusion_feature_audit.json"
    cohort_file = args.data_root / "labels/planet_cohort/planet_disposition_cohort.csv"
    files = [out/"measurements.csv", args.reports/"pixel_vetting/predictions.csv", cohort_file]
    if args.with_gaia:
        files.append(out/"gaia_dr3.csv")
    report = {"total": int(test.sum()), "planets": int(y[test].sum()), "validation": int(val.sum()),
              "cohort_checksum_matches_original": fingerprint(cohort_file)["sha256"] == json.loads(
                  audit.read_text())["cohort_sha256"],
              "inputs": {path.name: fingerprint(path)["sha256"] for path in files},
              "benchmark": "Previously inspected, retrospective. Cutoffs chosen on validation except equal_recall.",
              "buffered": "Additional comparison after initial evaluation, applying the prior pixel validation target.",
              "results": summaries}
    (out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    comparison_plot(out, summaries)
    for name, stats in summaries.items():
        for kind in ("locked", "equal_recall", "buffered"):
            if kind not in stats:
                continue
            row = stats[kind]
            print(name, kind, "TP", row["tp"], "FP", row["fp"], "threshold", round(row["threshold"], 7))


if __name__ == "__main__":
    main()
