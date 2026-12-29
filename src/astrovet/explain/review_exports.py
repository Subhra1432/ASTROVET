"""Run-specific figures and portable exports derived from one saved dashboard record."""
import csv
import json
import math
import re
from io import StringIO
from pathlib import Path
from threading import RLock
from uuid import uuid4

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

LOCK = RLock()
LABELS = {
    "ingress_fraction": "Fraction spent entering the dip",
    "tce_prad": "Estimated object radius",
    "tce_model_chisq_reduced": "Transit fit error",
    "tce_impact": "Transit impact parameter",
    "tce_model_snr": "Signal to noise",
    "tce_ror": "Object to star radius ratio",
    "gaia_ruwe": "Gaia astrometric fit",
    "tce_dicco_msky_significance": "Source offset significance",
    "tce_ditco_msky_significance": "Target offset significance",
    "tce_bin_oedp_stat": "Alternating depth difference",
    "tce_depth": "Dip depth",
    "tce_duration": "Dip duration",
    "wst_depth": "Weak secondary depth",
    "robust_fraction": "Robust signal fraction",
}


def _number(value):
    return value if isinstance(value, (float, int)) and math.isfinite(value) else None


def _label(key):
    prefix = "Repeated · " if key.startswith("repeat_") else ""
    base = key.removeprefix("repeat_")
    return prefix + LABELS.get(base, base.replace("_", " ").capitalize())


def report_data(run):
    """Preserve recorded decisions, units and missing checks without rescoring."""
    exp = run.get("score_explanation") or {}
    v5 = run.get("score_type") == "archive_v5"
    first = (exp.get("primary") or {}) if v5 else {}
    check = (exp.get("verification") or {}) if v5 else {}
    profile = check.get("profile")
    profile = [_number(v) for v in profile] if isinstance(profile, list) and len(profile) == 200 else []
    if not any(x is not None for x in profile):
        profile = []
    effects = [{"feature": item["feature"], "label": _label(item["feature"]),
                "contribution": item["contribution"]} for item in first.get("effects", [])
               if item.get("feature") and _number(item.get("contribution")) is not None]
    status = check.get("status", "unavailable") if v5 else "not_applicable"
    message = {
        "agrees": "V7 agrees with V5. Both models reached the same decision. Check the transit and possible sources of contamination before follow-up.",
        "disagrees": "V7 disagrees with V5. V5 keeps the decision. Inspect the folded dip, gaps and alternating depths before acting.",
        "not_applicable": exp.get("fallback_reason") or "This run used the light-curve model. V7 applies to matched archive events only.",
    }.get(status, check.get("message") or "No V7 verification was recorded for this event.")
    diag = run.get("diagnostics") or {}
    return dict(
        candidate_id=run["candidate_id"], run_id=run["run_id"], saved_at=run.get("saved_at"),
        primary_model="V5" if v5 else "Light-curve model", score_type=run.get("score_type"),
        decision=run.get("class_or_triage_state"), primary_score=_number(first.get("score", run.get("astrovet_raw_score"))),
        primary_cutoff=_number(first.get("threshold")), v7_status=status,
        v7_score=_number(check.get("score")), v7_cutoff=_number(check.get("threshold")),
        v7_selected=check.get("selected"), interpretation=message,
        exominer_score=_number(run.get("baseline_score")), exominer_source=run.get("baseline_execution_mode"),
        followup_score=_number(run.get("calibrated_planet_like_probability")) if not v5 else None,
        period_days=_number((run.get("ephemeris") or {}).get("period_days")),
        depth_ppm=_number(diag.get("transit_depth_fitted_ppm")),
        duration_hours=_number(diag.get("transit_duration_fitted_hours")),
        signal_to_noise=_number(diag.get("transit_snr")),
        score_scale="0 to 1", tree_shap_mean_raw=effects,
        v7_normalized_flux=profile, v7_time_in_durations=[(i+.5)/40-2.5 for i in range(len(profile))],
        review_flags=run.get("active_reasons") or [],
    )


def _csv(rows):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    for row in rows:
        writer.writerow(["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                         else v for v in row])
    return stream.getvalue()


def _plot(summary, kind, target):
    fig = Figure(figsize=(9, 5.3), layout="constrained")
    ax = fig.subplots()
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#334155")
    if kind == "tree_shap":
        effects = summary["tree_shap_mean_raw"]
        y = list(range(len(effects)))
        values = [row["contribution"] for row in effects]
        extent = max(max(map(abs, values)), .01)
        ax.barh(y, values, color=["#14756b" if v >= 0 else "#b84732" for v in values], height=.55)
        ax.set_yticks(y, [item["label"] for item in effects])
        ax.invert_yaxis()
        ax.set_xlim(-1.4*extent, 1.4*extent)
        ax.axvline(0, lw=.9, color="#475569")
        for i, v in enumerate(values):
            ax.annotate(f"{v:+.3f}", (v, i), xytext=(5 if v>=0 else -5, 0),
                        textcoords="offset points", va="center", ha="left" if v>=0 else "right")
        ax.set_xlabel("Mean raw contribution     /     left lowers the score, right raises it", labelpad=12)
        title = "V5   /   TreeSHAP feature effects"
    else:
        ax.axvspan(-.5, .5, color="#dceffa")
        ax.axvline(0, lw=1, color="#82a3bf", ls="--")
        ax.scatter(summary["v7_time_in_durations"], summary["v7_normalized_flux"],
                   color="#126e77", s=16)
        ax.set_xlim(-2.5,2.5)
        ax.set_xlabel("Time from mid-transit in transit durations", labelpad=10)
        ax.set_ylabel("Normalized brightness")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(6))
        title = "V7 Feedback   /   Reprocessed light curve"
    ax.grid(axis="x" if kind == "tree_shap" else "y", color="#e2e8f0")
    ax.set_title(title + "    ·    " + summary["candidate_id"], fontsize=14, loc="left",
                 weight="bold", color="#162c47", pad=16)
    fig.savefig(target, format="png", dpi=185, pad_inches=.16, bbox_inches="tight")


def prepare_exports(run, root: Path):
    """Generate portable per-run files. Never mix events with identical candidate IDs."""
    from astrovet.ui.run_history import run_directory

    directory = run_directory(root, run["run_id"])
    s = report_data(run)
    prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", s["candidate_id"]) + "_" + run["run_id"][:8]
    files = {}

    def publish(key, suffix, text=None):
        path = directory / (prefix + suffix)
        with LOCK:
            if not path.is_file():
                tmp = directory / (uuid4().hex + ".tmp")
                try:
                    if text is None:
                        _plot(s, key, tmp)
                    else:
                        tmp.write_text(text, encoding="utf-8", newline="")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        files[key] = f"/artifacts/reports/{run['run_id']}/{path.name}"

    publish("json", "_review.json", json.dumps(s, allow_nan=False, indent=2))
    fields = [k for k, v in s.items() if not isinstance(v, (list, dict))]
    publish("csv", "_scores.csv", _csv([fields, [s[k] for k in fields]]))
    if s["tree_shap_mean_raw"]:
        publish("tree_shap", "_tree_shap.png")
        publish("effects_csv", "_tree_shap.csv", _csv([["feature","mean_raw_contribution"]] +
                [[r["feature"],r["contribution"]] for r in s["tree_shap_mean_raw"]]))
    if s["v7_normalized_flux"]:
        publish("profile", "_v7_profile.png")
        publish("profile_csv", "_v7_profile.csv", _csv([["time_in_durations","normalized_flux"],
                *zip(s["v7_time_in_durations"],s["v7_normalized_flux"])]))
    return {"summary": s, "files": files}
