"""
Reviewable candidate evidence report generator (Markdown & JSON).

Scientific safeguards:
- Clear header statement:
  "ASTROVET is a candidate-prioritization and triage aid for human review.
  A high score is NOT a planet confirmation. A low score is NOT proof of absence."
- Integrates Box Least Squares (BLS) and Transit Least Squares (TLS) periodograms.
- Evaluates period agreement and harmonic relations against provided candidate ephemeris.
- Recovers candidate parameters when ephemeris is missing without fabricating example values.
- Real observed data is strictly prioritized; synthetic fixtures require explicit opt-in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

from astrovet.schemas.candidate import CandidateRecord, Ephemeris
from astrovet.schemas.prediction import AstrovetPrediction, PhysicsDiagnostics
from astrovet.explain.reasons import get_reason_explanation


def generate_candidate_markdown_report(
    candidate: CandidateRecord,
    prediction: AstrovetPrediction,
    plot_relative_path: Optional[str] = None,
    output_path: Optional[str | Path] = None,
) -> str:
    """
    Format a comprehensive, reviewable Markdown vetting card including BLS/TLS verification.
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    triage = prediction.triage_state.value
    p_diag = prediction.physics_diagnostics
    pgram = getattr(prediction, "periodogram_diagnostics", None) or p_diag.periodogram_summary or {}

    baseline_score_display = (
        f"`{prediction.baseline_score:.4f}`"
        if prediction.baseline_score is not None
        else "*Unavailable (NOT_FOUND in reference catalog)*"
    )

    bls = pgram.get("bls", {})
    tls = pgram.get("tls", {})

    lines = [
        f"# ASTROVET Candidate Vetting Report: `{candidate.candidate_id}`",
        "",
        "## Executive summary",
        "",
        f"ASTROVET assigned this candidate a **{triage.replace('_', ' ').lower()}** review status and a raw model score of **{prediction.astrovet_raw_score:.1%}**. This score ranks the candidate for follow-up; it is not the probability that a planet exists. Review the light curve, independent period searches, transit fit, and warning codes together before deciding what to investigate next.",
        "",
        "The tables below separate measured or fitted values from model outputs. A value marked N/A means that the corresponding check was unavailable or not reported for this run. No single graph or score establishes a planet discovery.",
        "",
        "> [!IMPORTANT]",
        "> **Scientific Status:** ASTROVET is a candidate-prioritization and triage aid for human review.",
        "> A high model score is **NOT** a planet confirmation or statistical validation.",
        "> A low model score is **NOT** proof that the target star hosts no planets.",
        "",
        f"**Report Generated:** {now_utc}  ",
        f"**Execution Run ID:** `{prediction.run_id}`  ",
        f"**ASTROVET Model Version:** `{prediction.model_version}`  ",
        f"**Synthetic / Demo Fixture:** `{'YES — DEMO / FIXTURE (NO SCIENTIFIC CLAIMS)' if prediction.is_synthetic else 'NO (OBSERVED FLIGHT DATA)'}`  ",
        "",
        "---",
        "",
        "## 1. Candidate Identity & Ephemeris",
        "",
        "| Parameter | Value | Unit / Standard |",
        "|---|---|---|",
        f"| **Candidate ID** | `{candidate.candidate_id}` | Canonical Compound Key |",
        f"| **Host Star (TIC ID)** | `{candidate.tic_id}` | TESS Input Catalog |",
        f"| **TCE Planet Number** | `{candidate.planet_num}` | SPOC Integer Event # |",
        f"| **Sector Run** | `{candidate.sector_run}` | TESS Observing Sector(s) |",
        f"| **Orbital Period** | `{candidate.ephemeris.period_days:.5f}` | Days |",
        f"| **Transit Epoch** | `{candidate.ephemeris.epoch_bjd_tdb:.4f}` | {candidate.ephemeris.time_convention} |",
        f"| **Transit Duration** | `{candidate.ephemeris.duration_hours:.3f}` | Hours |",
        f"| **Reported / Fitted Depth** | `{candidate.ephemeris.transit_depth_ppm or 'N/A'}` | ppm |",
        f"| **Gaia DR3 RUWE** | `{candidate.gaia_ruwe or 'N/A'}` | Astrometric Quality |",
        f"| **Ground Truth Source Label** | `{candidate.label_raw or 'UNLABELED'}` | Source Catalog Record |",
        "",
        "## 2. Vetting Classification & Model Scores",
        "",
        "| Model Branch | Score | Confidence / Uncertainty | Status / Source |",
        "|---|---|---|---|",
        f"| **NASA ExoMiner++ (Baseline)** | {baseline_score_display} | `+/- {prediction.baseline_uncertainty if prediction.baseline_uncertainty is not None else 'N/A'}` | {prediction.baseline_prediction.upstream_model if prediction.baseline_prediction else 'N/A'} ({prediction.baseline_prediction.execution_mode if prediction.baseline_prediction else 'N/A'}) |",
    ]

    # Render calibrated probability only when is_calibrated and value is present
    if prediction.score_type == "archive_v5":
        lines.append(f"| **V5 primary** | {prediction.astrovet_raw_score:.4f} | Uncertainty unavailable | Uncalibrated |")
    elif prediction.is_calibrated and prediction.calibrated_planet_like_probability is not None:
        calib_prov = prediction.calibration_provenance if getattr(prediction, "calibration_provenance", None) else "Calibration provenance not recorded"
        score_label = "TOI-Cohort Calibrated Planet-Like Score" if "selected TOI" in str(calib_prov) else "Calibrated Planet-Like Probability"
        lines.extend([
            f"| **ASTROVET Raw Score** | `{prediction.astrovet_raw_score:.4f}` | Predictive Unc: `+/- {prediction.predictive_uncertainty:.3f}` | `{prediction.score_type}` |",
            f"| **{score_label}** | **`{prediction.calibrated_planet_like_probability:.4f}`** | Fitted Platt Calibrator | {calib_prov} |",
            *(["> **Calibration limit:** This score is calibrated on a selected TOI follow-up cohort and is not a population-wide planet probability."] if "selected TOI" in str(calib_prov) else []),
        ])
    else:
        score_label = "Uncalibrated Fitted Fusion Score" if prediction.score_type == "fitted_fusion_score" else "ASTROVET Score (Uncalibrated Heuristic)"
        lines.extend([
            f"| **{score_label}** | `{prediction.astrovet_raw_score:.4f}` | Predictive Unc: `+/- {prediction.predictive_uncertainty:.3f}` | Calibration was not applied |",
        ])

    lines.extend([
        "",
        f"### Actionable Triage Recommendation: **`{triage}`**",
        "",
        "**How to use this result.** Treat the status as an order for human review. Inspect the strongest supporting and conflicting evidence below, then compare it with independent observations or catalog information where available. The status is not a final scientific classification.",
        "",
        f"- **Out-Of-Distribution (OOD) Flag:** `{'YES (ANOMALY)' if prediction.ood_flag else 'NO'}`",
        f"- **Missing Diagnostic Modalities:** `{', '.join(prediction.missing_modalities) if prediction.missing_modalities else 'None (All Available)'}`",
        "",
        "## 3. Physics-Informed Diagnostics",
        "",
        "A transit fit compares the observed dip with a simplified model of a planet crossing a star. Depth describes how much light is lost, duration describes how long the dip lasts, and signal-to-noise describes how clearly it stands above measurement variation. Odd and even events should have similar depths for a simple repeating transit; a secondary eclipse may point to a different explanation. These checks are indicators, not proof.",
        "",
        "| Diagnostic | Value | Availability | Scientific Interpretation |",
        "|---|---|---|---|",
        f"| **Fitted Transit Depth** | `{p_diag.transit_depth_fitted_ppm or 'N/A'} ppm` | `{p_diag.modality_availability.get('transit_model_fit', False)}` | Approximate limb-darkened template fit |",
        f"| **Fitted Duration** | `{p_diag.transit_duration_fitted_hours or 'N/A'} hours` | `{p_diag.modality_availability.get('transit_model_fit', False)}` | Contact I-IV approximate duration |",
        f"| **Transit SNR** | `{p_diag.transit_snr or 'N/A'}` | `{p_diag.modality_availability.get('transit_model_fit', False)}` | Signal-to-noise of transit signature |",
        f"| **Reduced Chi-Squared** | `{p_diag.fit_chi2_reduced or 'N/A'}` | `{p_diag.modality_availability.get('transit_model_fit', False)}` | Template residual goodness-of-fit |",
        f"| **Odd vs Even Consistency** | `{p_diag.odd_even_consistent if p_diag.odd_even_consistent is not None else 'N/A'}` | `{p_diag.modality_availability.get('odd_even_comparison', False)}` | Depth difference: `{p_diag.odd_even_depth_diff_ppm or 'N/A'} ppm` |",
        f"| **Secondary Eclipse Detected** | `{p_diag.secondary_eclipse_detected if p_diag.secondary_eclipse_detected is not None else 'N/A'}` | `{p_diag.modality_availability.get('secondary_eclipse_search', False)}` | Phase 0.5 depth: `{p_diag.secondary_depth_ppm or 'N/A'} ppm` |",
        f"| **Event Consistency** | `{p_diag.transit_count_observed or 0} events observed` | `{p_diag.modality_availability.get('cross_event_consistency', False)}` | Depth scatter: `{p_diag.transit_depth_scatter_ppm or 'N/A'} ppm` |",
        f"| **Physical Plausibility** | `{'PASSED' if p_diag.plausibility_all_passed else 'FAILED'}` | Validated | Period > 0, Dur < Period, Feasible Depth |",
        "",
        "## 4. Periodicity Search & Verification (BLS & TLS)",
        "",
        "BLS and TLS search for repeating dips using different templates. Compare their best periods with each other and with the candidate period. Agreement supports a repeatable signal; a multiple or fraction of the reported period can indicate a harmonic. Disagreement or an unavailable search calls for closer inspection, but does not by itself rule out a planet.",
        "",
        "> [!NOTE]",
        "> **Periodicity Interpretation Notice:** Box Least Squares (BLS) and Transit Least Squares (TLS) detect repeating",
        "> flux decrements. A high SDE or SNR confirms signal periodicity, but does **NOT** validate a planet;",
        "> stellar pulsations, rotational modulation, and eclipsing binaries also produce prominent periodogram peaks.",
        "",
        "| Parameter / Metric | Candidate Ephemeris | Box Least Squares (BLS) | Transit Least Squares (TLS) |",
        "|---|---|---|---|",
        f"| **Orbital Period (Days)** | `{candidate.ephemeris.period_days:.5f}` | `{bls.get('best_period_days', 'N/A')}` | `{tls.get('best_period_days', 'N/A')}` |",
        f"| **Detection Statistic** | Reference Baseline | `SNR = {bls.get('peak_snr', 'N/A')}` | `SDE = {tls.get('sde', 'N/A')}` |",
        f"| **Epoch (BTJD)** | `{candidate.ephemeris.epoch_bjd_tdb:.4f}` | `{bls.get('best_t0_btjd', 'N/A')}` | `{tls.get('best_t0_btjd', 'N/A')}` |",
        f"| **Duration (Hours)** | `{candidate.ephemeris.duration_hours:.3f}` | `{bls.get('best_duration_hours', 'N/A')}` | `{tls.get('best_duration_hours', 'N/A')}` |",
        f"| **Fitted Depth (ppm)** | `{candidate.ephemeris.transit_depth_ppm or 'N/A'}` | `{bls.get('best_depth_ppm', 'N/A')}` | `{tls.get('best_depth_ppm', 'N/A')}` |",
        f"| **Odd/Even Mismatch** | Standard Screen | N/A | `{tls.get('odd_even_mismatch', 'N/A')}` |",
        f"| **Period Agreement** | Ground Truth | `{'MATCH (' + str(bls.get('period_diff_percent')) + '%)' if bls.get('is_period_match') else ('HARMONIC (' + str(bls.get('harmonic_relation')) + ')' if bls.get('is_harmonic') else ('DIFF ' + str(bls.get('period_diff_percent')) + '%' if bls.get('period_diff_percent') is not None else 'N/A'))}` | `{'MATCH (' + str(tls.get('period_diff_percent')) + '%)' if tls.get('is_period_match') else ('HARMONIC (' + str(tls.get('harmonic_relation')) + ')' if tls.get('is_harmonic') else ('DIFF ' + str(tls.get('period_diff_percent')) + '%' if tls.get('period_diff_percent') is not None else 'N/A'))}` |",
        "",
        ("- **BLS and TLS period comparison** requires results from both searches."
         if pgram.get("period_agreement_diff_percent") is None else
         f"- **BLS and TLS period comparison** — {'agreement' if pgram.get('period_agreement') else 'disagreement'} "
         f"({pgram['period_agreement_diff_percent']}% difference)."),
        "",
        "## 5. Human-Review Evidence & Reason Codes",
        "",
        "Reason codes name checks that need attention. Read each code beside the corresponding graph or measurement; several codes can describe the same underlying issue and should not be counted as independent evidence.",
        "",
    ])

    if prediction.reason_codes:
        for rcode in prediction.reason_codes:
            desc = get_reason_explanation(rcode)
            lines.append(f"- **`{rcode}`**: {desc}")
    else:
        lines.append("- *No negative diagnostic anomalies detected. Candidate exhibits consistent transit-like characteristics.*")

    lines.append("")
    explanation = getattr(prediction, "explanation", {}) or {}
    lines.extend(["## 6. Score Explanation", ""])
    lines.append("These contributions describe how the trained scoring model responded to its input features. Positive values push its score upward and negative values push it downward. They do not measure the physical cause of the dip, and embedding features are learned numerical patterns rather than directly measured planet properties.")
    lines.append("")
    basis = explanation.get("basis", "unavailable")
    lines.append(f"- **Explanation basis:** `{basis}`")
    if explanation.get("primary", {}).get("effects"):
        lines.append("- **V5 mean TreeSHAP contributions on the raw model scale:**")
        for item in explanation["primary"]["effects"]:
            lines.append(f"  - `{item['feature']}`: `{item['contribution']:+.5f}`")
    if "top_contributions" in explanation:
        lines.append("- **Largest additive logit contributions:**")
        for item in explanation["top_contributions"]:
            lines.append(f"  - `{item['feature']}`: `{item['logit_contribution']:+.5f}`")
        lines.append(f"- **Classifier intercept:** `{explanation.get('intercept', 'N/A')}`")
        lines.append(f"- **Reconstructed classifier logit:** `{explanation.get('logit_reconstruction', 'N/A')}`")
    if "positive_signal" in explanation:
        signal = explanation["positive_signal"]
        lines.append(f"- **Positive heuristic input:** `{signal['feature']}` = `{signal['value']:.4f}`")
        for name, value in explanation.get("penalties", {}).items():
            lines.append(f"- **Heuristic penalty ({name.replace('_', ' ')}):** `{value:.4f}`")
        lines.append(f"- **Score after clipping:** `{explanation.get('raw_score_after_clipping', 'N/A')}`")
    if explanation.get("note"):
        lines.append(f"- {explanation['note']}")
    if explanation.get("fallback_reason"):
        lines.append("- " + explanation["fallback_reason"])
    if prediction.score_type == "archive_v5":
        lines.append("- V5 uses archived diagnostics. The V7 cross-check uses the separate feedback encoder.")
    elif prediction.score_type == "fitted_fusion_score":
        lines.append("- SSL embeddings are learned representations; their contribution is shown above, but it is an association learned by this research head, not direct physical evidence or causal proof.")
    else:
        lines.append("- SSL embeddings are representation features; without a trained downstream decision head, they do not independently classify a planet candidate.")
    lines.append("")
    if plot_relative_path:
        lines.extend([
            "## 7. Diagnostic Plots",
            "",
            f"![Vetting Diagnostic Plots]({plot_relative_path})",
            "",
        ])

    lines.extend([
        "---",
        "**Provenance & Attribution Notice:**",
        "ASTROVET combines available reference-baseline scores with physics diagnostics and BLS/TLS periodicity screening; a trained self-supervised representation is optional.",
        "Attributions describe model sensitivity patterns, not causal proof of physical reality.",
    ])

    report_text = "\n".join(lines)

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(report_text)

    return report_text


def vet_and_generate_report(
    candidate_id: str = "390651552-1-S23",
    output_dir: str | Path = "artifacts/reports",
    fits_file: Optional[str | Path] = None,
    run_id: str = "run_vet_001",
    period: Optional[float] = None,
    epoch: Optional[float] = None,
    duration: Optional[float] = None,
    depth: Optional[float] = None,
    search_periods: bool = True,
    min_period_days: float = 0.5,
    max_period_days: Optional[float] = None,
    baseline_mode: str = "catalog",
    container_fallback: bool = True,
    encoder_mode: str = "ssl",
    ssl_checkpoint: Optional[str | Path] = None,
    allow_synthetic: bool = False,
    synthetic_fixture_ok: bool = False,
    model_artifact: Optional[str | Path] = None,
    on_stage_update: Optional[Any] = None,
    *,
    dashboard_pair: bool = False,
    spoc_dv_table: Optional[str | Path] = None,
) -> dict:
    """
    End-to-end programmatic pipeline for candidate vetting and report generation.
    Integrates BLS/TLS periodograms and enforces real observed data discipline.
    """
    import pandas as pd
    from astrovet.ids import resolve_candidate_identity
    from astrovet.ingest.mast import fetch_tess_lightcurve, is_fits_synthetic_fixture
    from astrovet.lightcurves.reader import read_tess_fits_lightcurve
    from astrovet.lightcurves.quality import filter_quality_cadences
    from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve
    from astrovet.views.folding import extract_transit_views
    from astrovet.views.periodogram import run_periodicity_search
    from astrovet.physics.diagnostics import run_physics_diagnostics
    from astrovet.baseline.adapter import ExoMinerBaselineAdapter
    from astrovet.ssl.encoder import LightCurvePCAPrototypeEncoder
    from astrovet.models.fusion import AstrovetFusionModel
    from astrovet.explain.plots import generate_candidate_diagnostic_plot, generate_lightcurve_explainer_plot, build_diagnostic_chart_data
    from astrovet.schemas.candidate import CandidateRecord, Ephemeris
    from astrovet.baseline.adapter import find_default_catalog_path

    # Reject synthetic baseline selection before attempting data retrieval so
    # the opt-in guard is deterministic even on machines without local FITS.
    if baseline_mode == "synthetic" and not (allow_synthetic or synthetic_fixture_ok):
        raise ValueError(
            "Baseline mode 'synthetic' requires explicit opt-in (--allow-synthetic). "
            "Normal scientific workflows require a real catalog or container baseline."
        )

    project_root = Path(os.environ.get("ASTROVET_PROJECT_ROOT", Path(__file__).resolve().parents[3])).expanduser().resolve()
    if not Path(output_dir).is_absolute():
        output_dir = project_root / output_dir

    cand_ident = resolve_candidate_identity(candidate_id=candidate_id)
    req_candidate_id = cand_ident.candidate_id
    req_tic = cand_ident.tic_id
    req_plnt = cand_ident.planet_num
    req_sec = cand_ident.sector_run

    try:
        sec_num = int(req_sec.split("-")[0].replace("S", ""))
    except Exception:
        sec_num = 23

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Obtain real observed light curve
    is_synth_lightcurve = False
    resolved_fits: Optional[Path] = None

    if fits_file and not Path(fits_file).is_file():
        raise FileNotFoundError(f"Explicit FITS input does not exist: {fits_file}")
    if fits_file and Path(fits_file).is_file():
        resolved_fits = Path(fits_file)
    else:
        # Check standard local MAST storage for this TIC
        local_data_root = project_root / "data" / "raw" / "mast"
        local_candidates = list(local_data_root.glob(f"*{req_tic}*.fits"))
        if local_candidates:
            resolved_fits = local_candidates[0]
        else:
            # Check nested mastDownload directory
            nested = list(local_data_root.glob(f"**/*{req_tic}*_lc.fits"))
            if nested:
                resolved_fits = nested[0]

    if resolved_fits is None:
        if allow_synthetic or synthetic_fixture_ok:
            fetch_res = fetch_tess_lightcurve(
                tic_id=req_tic,
                output_dir=project_root / "data" / "fixtures",
                sector=sec_num,
                offline_mode=True,
                fixture_if_offline=True,
            )
            resolved_fits = Path(fetch_res["product_file"])
            is_synth_lightcurve = bool(fetch_res.get("is_synthetic_fixture", False))
        else:
            raise FileNotFoundError(
                f"No observed light curve FITS provided or found locally for TIC {req_tic}. "
                f"Please supply a valid FITS file via fits_file parameter or download using 'astrovet data fetch'. "
                f"Silent synthetic fallback is disabled."
            )
    else:
        is_synth_lightcurve = is_fits_synthetic_fixture(resolved_fits)
        if is_synth_lightcurve and not (allow_synthetic or synthetic_fixture_ok):
            raise ValueError(
                f"The provided FITS light curve '{resolved_fits}' is a synthetic test fixture, but allow_synthetic is False. "
                f"Normal scientific workflows require real observed data. To evaluate synthetic fixtures for testing, pass --allow-synthetic explicitly."
            )

    raw_lc = read_tess_fits_lightcurve(resolved_fits)
    from astrovet.explain.processing_report import (
        PipelineStageTracker,
        inspect_fits_table_quality,
        build_before_after_plot_series,
        assemble_processing_report,
    )
    tracker = PipelineStageTracker(on_update=on_stage_update)
    fits_audit_raw = inspect_fits_table_quality(resolved_fits)
    tracker.finish(
        tracker.start(
            "fits_reading",
            "FITS Light-Curve Reading",
            "Reads the binary table HDU, detects pipeline origin (SPOC/QLP/generic), selects the primary flux column, and computes empirical median cadence.",
            rows_in=int(fits_audit_raw.get("total_rows", len(raw_lc.time))),
        ),
        status="done",
        rows_out=int(len(raw_lc.time)),
        rows_removed=0,
        params={
            "pipeline_origin": raw_lc.pipeline_origin,
            "selected_flux_column": fits_audit_raw.get("selected_flux_column"),
            "cadence_seconds": raw_lc.cadence_seconds,
            "format": fits_audit_raw.get("format"),
        },
    )

    qf_token = tracker.start(
        "quality_filter",
        "Quality & Finite Cadence Filtering",
        "Removes cadences with non-finite time/flux, non-positive flux, or SPOC quality flags matching the active bitmask.",
        rows_in=int(len(raw_lc.time)),
    )
    clean_t, clean_f, clean_fe, q_rep = filter_quality_cadences(raw_lc.time, raw_lc.flux, raw_lc.flux_err, raw_lc.quality)
    fb = fits_audit_raw.get("filter_breakdown", {})
    tracker.finish(
        qf_token,
        status="done",
        rows_out=int(len(clean_t)),
        rows_removed=int(len(raw_lc.time) - len(clean_t)),
        changes={
            "non_finite_time": fb.get("non_finite_time", 0),
            "non_finite_flux": fb.get("non_finite_flux", 0),
            "non_positive_flux": fb.get("non_positive_flux", 0),
            "quality_flagged": fb.get("quality_flagged", 0),
            "both_bad_and_flagged": fb.get("both_bad_and_flagged", 0),
        },
        params={"quality_bitmask": int(q_rep.get("bitmask_used", 6575))},
    )

    tracker.add_unavailable(
        "outlier_removal",
        "Outlier Removal (Sigma-Clipping)",
        "Not available — ASTROVET does not run an outlier-removal or sigma-clipping stage.",
    )

    centroid_measurements = None
    if spoc_dv_table is not None:
        from astrovet.models.centroid import read_dv_candidate

        if (is_synth_lightcurve or raw_lc.pipeline_origin != "TESS_SPOC"
                or raw_lc.tic_id != req_tic or raw_lc.cadence_seconds is None
                or abs(raw_lc.cadence_seconds - 120) > 5):
            raise ValueError("SPOC DV centroids require a matching observed two-minute SPOC light curve")
        sector_start, _, sector_end = req_sec.upper().removeprefix("S").partition("-")
        if raw_lc.sector is None or not int(sector_start) <= raw_lc.sector <= int(sector_end or sector_start):
            raise ValueError("The light curve sector lies outside the SPOC DV search run")
        if any(value is not None for value in (period, epoch, duration, depth)):
            raise ValueError("The SPOC DV table supplies the ephemeris for this run")
        centroid_measurements = read_dv_candidate(spoc_dv_table, req_candidate_id)
        period, epoch, duration, depth = (
            float(centroid_measurements[field])
            for field in ("tce_period", "tce_time0bt", "tce_duration", "tce_depth")
        )

    archive_event = None
    fallback_reason = None
    if dashboard_pair and not is_synth_lightcurve and spoc_dv_table is None:
        from astrovet.models import dashboard_pair as pair
        model_root = Path(os.environ.get("ASTROVET_BUNDLE_ROOT", project_root)) / "artifacts/reports"
        try:
            archive_event, fallback_reason = pair.lookup(
                model_root, req_candidate_id, raw_lc, (period, epoch, duration, depth))
            if archive_event is not None:
                decision = pair.primary(model_root, archive_event[0])
                period, epoch, duration, depth = archive_event[1]
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("V5 unavailable: %s", exc)
            archive_event = None
            fallback_reason = "V5 could not load the event or model."

    # 2. Ephemeris Resolution: Supplied args -> Catalog Lookup -> BLS/TLS Recovery
    eph_token = tracker.start(
        "ephemeris_resolution",
        "Ephemeris Resolution",
        "Checks user-supplied orbital parameters, otherwise looks up the candidate in the NASA ExoMiner++ SPOC S1–S67 catalog.",
        rows_in=int(len(clean_t)),
    )
    dash_csv = find_default_catalog_path(project_root)
    cat_df = pd.read_csv(dash_csv, low_memory=False) if dash_csv and dash_csv.is_file() else pd.DataFrame()
    matched_row = None
    if len(cat_df) > 0 and "TCE ID" in cat_df.columns:
        match_mask = cat_df["TCE ID"] == req_candidate_id
        if match_mask.any():
            matched_row = cat_df[match_mask].iloc[0]

    resolved_period = period
    resolved_epoch = epoch
    resolved_duration = duration
    resolved_depth = depth
    ruwe = 1.0
    label_val = "UNREVIEWED"

    eph_source = "unresolved_will_search"
    if period is not None:
        eph_source = "spoc_dv_table" if centroid_measurements is not None or archive_event is not None else "user_supplied"
    if resolved_period is None:
        if matched_row is not None:
            resolved_period = float(matched_row.get("Orbital Period [day]", 0.0))
            resolved_epoch = float(matched_row.get("Transit Epoch [BTJD]", 0.0))
            resolved_duration = float(matched_row.get("Transit Duration [hour]", 0.0))
            resolved_depth = float(matched_row.get("Transit Depth [ppm]", 0.0))
            ruwe = float(matched_row.get("Gaia RUWE", 1.0))
            label_val = "PC"
            eph_source = "catalog_lookup"
    tracker.finish(
        eph_token,
        status="done",
        rows_out=int(len(clean_t)),
        rows_removed=0,
        params={
            "source": eph_source,
            "period_days": resolved_period,
            "epoch_btjd": resolved_epoch,
            "duration_hours": resolved_duration,
            "depth_ppm": resolved_depth,
        },
    )

    # 3. Periodicity Search & Ephemeris Recovery (BLS & TLS)
    periodogram_res: Dict[str, Any] = {}
    pg_token = tracker.start(
        "periodogram_search",
        "Dual Periodicity Search (BLS & TLS)",
        "Runs Box Least Squares (BLS) and Transit Least Squares (TLS) on the quality-filtered light curve before detrending to verify or recover repeating transits.",
        rows_in=int(len(clean_t)),
    )
    if search_periods:
        periodogram_res = run_periodicity_search(
            time=clean_t,
            flux=clean_f,
            flux_err=clean_fe,
            min_period_days=min_period_days,
            max_period_days=max_period_days,
            candidate_period=resolved_period,
            candidate_epoch=resolved_epoch,
            candidate_duration=resolved_duration,
        )
        bls_meta = periodogram_res.get("bls", {})
        tls_meta = periodogram_res.get("tls", {})
        tracker.finish(
            pg_token,
            status="done" if (bls_meta.get("is_available") or tls_meta.get("is_available")) else "failed",
            rows_out=int(len(clean_t)),
            rows_removed=0,
            params={
                "min_period_days": min_period_days,
                "max_period_days": max_period_days,
                "bls_best_period_days": bls_meta.get("best_period_days"),
                "bls_snr": bls_meta.get("peak_snr"),
                "tls_best_period_days": tls_meta.get("best_period_days"),
                "tls_sde": tls_meta.get("sde"),
                "period_agreement": periodogram_res.get("period_agreement"),
            },
        )
    else:
        tracker.finish(
            pg_token,
            status="not_available",
            rows_out=int(len(clean_t)),
            rows_removed=0,
            explanation="Periodogram search was disabled for this run (--no-search-periods).",
        )

    # Where no ephemeris existed, recover from BLS/TLS search
    if resolved_period is None or resolved_period <= 0.0:
        rec_eph = periodogram_res.get("recovered_ephemeris")
        if rec_eph:
            resolved_period = float(rec_eph["period_days"])
            resolved_epoch = float(rec_eph["epoch_btjd"])
            resolved_duration = float(rec_eph["duration_hours"])
            resolved_depth = float(rec_eph["depth_ppm"])
            label_val = f"RECOVERED_{rec_eph['source_algorithm']}"
        else:
            raise ValueError(
                f"Candidate '{req_candidate_id}' not found in catalog, no ephemeris was provided, "
                f"and automated BLS/TLS search was unable to recover a periodic transit signal."
            )

    if resolved_epoch is None:
        rec = periodogram_res.get("recovered_ephemeris")
        if rec and rec.get("epoch_btjd") is not None:
            resolved_epoch = float(rec["epoch_btjd"])
        else:
            raise ValueError(f"Candidate transit epoch (T0) is missing and could not be recovered from periodogram search.")
    if resolved_duration is None:
        rec = periodogram_res.get("recovered_ephemeris")
        if rec and rec.get("duration_hours") is not None:
            resolved_duration = float(rec["duration_hours"])
        else:
            raise ValueError(f"Candidate transit duration is missing and could not be recovered from periodogram search.")
    if resolved_depth is None:
        rec = periodogram_res.get("recovered_ephemeris")
        if rec and rec.get("depth_ppm") is not None:
            resolved_depth = float(rec["depth_ppm"])
        else:
            resolved_depth = 0.0

    # 4. Phase Folding & Multi-View Extraction
    norm_token = tracker.start(
        "normalization_detrending",
        "Segmented Normalization & Detrending",
        "Sorts cadences by time, splits on downlink gaps > 0.5 days, scales each segment by its robust median, and divides out a transit-masked Savitzky-Golay trend (polyorder=2).",
        rows_in=int(len(clean_t)),
    )
    norm_lc = segment_and_normalize_lightcurve(
        clean_t, clean_f, clean_fe,
        ephemeris_period_days=resolved_period,
        ephemeris_epoch_btjd=resolved_epoch,
        ephemeris_duration_hours=resolved_duration,
    )
    tracker.finish(
        norm_token,
        status="done",
        rows_out=int(len(norm_lc.time)),
        rows_removed=0,
        rows_changed=int(len(norm_lc.time)),
        changes={"segments_created": len(norm_lc.segments), "values_normalized_and_detrended": int(len(norm_lc.time))},
        params={
            "gap_threshold_days": 0.5,
            "savgol_max_window": 501,
            "savgol_polyorder": 2,
            "transit_masked": bool(resolved_period and resolved_epoch and resolved_duration),
            "segment_count": len(norm_lc.segments),
        },
    )

    import numpy as _np
    fold_valid_mask = (
        _np.isfinite(norm_lc.time)
        & _np.isfinite(norm_lc.flux_detrended)
        & _np.isfinite(norm_lc.flux_err_norm)
        & (norm_lc.flux_err_norm > 0.0)
    )
    fold_rows_out = int(_np.sum(fold_valid_mask))
    fold_token = tracker.start(
        "phase_folding",
        "Phase Folding & Multi-View Binning",
        "Drops cadences with non-finite/non-positive flux_err, folds on the orbital period, and creates binned views (200-bin primary zoom, 500-bin full orbit, odd/even, individual stamps).",
        rows_in=int(len(norm_lc.time)),
    )
    primary_zoom, full_orbit, odd_zoom, even_zoom, stamps = extract_transit_views(
        norm_lc.time, norm_lc.flux_detrended, norm_lc.flux_err_norm,
        resolved_period, resolved_epoch, resolved_duration,
    )
    tracker.finish(
        fold_token,
        status="done",
        rows_out=fold_rows_out,
        rows_removed=int(len(norm_lc.time) - fold_rows_out),
        changes={
            "bad_flux_err_removed": int(len(norm_lc.time) - fold_rows_out),
            "primary_zoom_bins": int(len(primary_zoom.flux)),
            "primary_zoom_valid_bins": int(_np.sum(primary_zoom.valid_mask)),
            "full_orbit_bins": int(len(full_orbit.flux)),
            "transit_stamps_extracted": int(len(stamps)),
        },
        params={
            "period_days": round(float(resolved_period), 5),
            "epoch_btjd": round(float(resolved_epoch), 4),
            "duration_hours": round(float(resolved_duration), 3),
            "num_transit_bins": 200,
        },
    )

    # 5. Physics Diagnostics (with Periodogram integration)
    phys_token = tracker.start(
        "physics_diagnostics",
        "Physics-Informed Diagnostics",
        "Fits an approximate transit model and evaluates odd/even depth consistency, secondary eclipse depth, cross-event consistency, and physical plausibility checks.",
        rows_in=int(fold_rows_out),
    )
    phys_diag, fit_res = run_physics_diagnostics(
        primary_zoom=primary_zoom,
        full_orbit=full_orbit,
        stamps=stamps,
        time=norm_lc.time,
        flux=norm_lc.flux_detrended,
        flux_err=norm_lc.flux_err_norm,
        period_days=resolved_period,
        epoch_btjd=resolved_epoch,
        duration_hours=resolved_duration,
        reported_depth_ppm=resolved_depth,
        periodogram_results=periodogram_res,
    )
    tracker.finish(
        phys_token,
        status="done",
        rows_out=int(fold_rows_out),
        rows_removed=0,
        params={
            "depth_ppm": phys_diag.transit_depth_fitted_ppm,
            "duration_hours": phys_diag.transit_duration_fitted_hours,
            "transit_snr": phys_diag.transit_snr,
            "reduced_chi2": phys_diag.fit_chi2_reduced,
            "odd_even_consistent": phys_diag.odd_even_consistent,
            "secondary_eclipse_detected": phys_diag.secondary_eclipse_detected,
            "plausibility_all_passed": phys_diag.plausibility_all_passed,
        },
    )

    # 6. Baseline Reference Branch (Catalog or Container)
    base_token = tracker.start(
        "baseline_exominer",
        "NASA ExoMiner++ Baseline Reference",
        "Looks up the published NASA ExoMiner++ SPOC 2-min S1–S67 catalog score (or runs the optional Docker container). Missing scores remain None.",
        rows_in=1,
    )
    if baseline_mode == "synthetic":
        if not (allow_synthetic or synthetic_fixture_ok):
            raise ValueError(
                "Baseline mode 'synthetic' requires explicit opt-in (--allow-synthetic). "
                "Normal scientific workflows require real catalog or container baseline."
            )
        adapter = ExoMinerBaselineAdapter(catalog_path=None, is_synthetic=True)
        b_pred = adapter.predict_candidate(req_candidate_id, req_tic, req_plnt, req_sec)
    elif baseline_mode == "container":
        adapter = ExoMinerBaselineAdapter(catalog_path=dash_csv if dash_csv and dash_csv.is_file() else None, is_synthetic=False)
        b_pred = adapter.predict_via_container(
            candidate_id=req_candidate_id,
            fits_path=resolved_fits,
            period=resolved_period,
            epoch=resolved_epoch,
            duration_hours=resolved_duration,
            fallback_to_catalog=container_fallback,
        )
    else:  # catalog
        adapter = ExoMinerBaselineAdapter(catalog_path=dash_csv if dash_csv and dash_csv.is_file() else None, is_synthetic=False)
        b_pred = adapter.predict_candidate(req_candidate_id, req_tic, req_plnt, req_sec)
    tracker.finish(
        base_token,
        status="done" if (b_pred and b_pred.score is not None) else "not_available",
        rows_out=1,
        rows_removed=0,
        params={
            "mode": b_pred.execution_mode if b_pred else baseline_mode,
            "status": b_pred.status if b_pred else "UNAVAILABLE",
            "score": b_pred.score if b_pred else None,
        },
    )

    # Load the opt-in fusion artifact before embedding so its training-time
    # encoder fingerprint can be checked before any prediction is produced.
    from astrovet.models.fusion import AstrovetFusionModel, validate_ssl_checkpoint_compatibility

    configured_fusion = os.environ.get("ASTROVET_FUSION_MODEL")
    if model_artifact is None and configured_fusion:
        model_artifact = configured_fusion
        if not Path(model_artifact).is_file():
            raise FileNotFoundError(f"ASTROVET_FUSION_MODEL points to a missing file: {model_artifact}")
    if is_synth_lightcurve and model_artifact is None:
        fusion = AstrovetFusionModel()
    elif model_artifact and Path(model_artifact).is_file():
        fusion = AstrovetFusionModel.load(model_artifact)
    else:
        candidates = (
            project_root / "artifacts" / "models" / "fusion_classifier.joblib",
            project_root / "artifacts" / "models" / "astrovet_ssl_physics_fusion_research.joblib",
        )
        default_art = next((path for path in candidates if path.is_file()), None)
        if default_art and default_art.is_file():
            try:
                fusion = AstrovetFusionModel.load(default_art)
            except Exception:
                fusion = AstrovetFusionModel()
        else:
            fusion = AstrovetFusionModel()

    # Auto-resolve matching SSL checkpoint if not explicitly provided
    if ssl_checkpoint is None and encoder_mode == "ssl" and not is_synth_lightcurve:
        configured_ssl = os.environ.get("ASTROVET_SSL_CHECKPOINT")
        if configured_ssl:
            configured_path = Path(configured_ssl).expanduser().resolve()
            if not configured_path.is_file():
                raise FileNotFoundError(f"ASTROVET_SSL_CHECKPOINT points to a missing file: {configured_path}")
            ssl_checkpoint = configured_path
        else:
            ssl_candidates = (
                project_root / "artifacts" / "models" / "ssl_encoder_trainhosts_v1.npz",
                project_root / "artifacts" / "models" / "ssl_encoder_real_qlp_trainhosts_v2.npz",
                project_root / "data" / "checkpoints" / "ssl_transit_encoder.npz",
            )
            found_ssl = next((p for p in ssl_candidates if p.is_file()), None)
            if found_ssl:
                ssl_checkpoint = str(found_ssl)

    validate_ssl_checkpoint_compatibility(fusion, encoder_mode, ssl_checkpoint)

    # 7. Representation Branch (SSL Neural Encoder vs PCA Prototype)
    ssl_token = tracker.start(
        "ssl_autoencoder",
        "SSL Autoencoder Embedding (2-layer MLP)",
        "Encodes the 200-bin phase-folded transit profile into a 16-dimensional L2-normalized embedding. Missing bins are linearly interpolated inside the encoder.",
        rows_in=int(len(primary_zoom.flux)),
    )
    nan_bins_in = int(_np.sum(~_np.isfinite(primary_zoom.flux)))
    if encoder_mode == "ssl":
        # Never feed random, untrained weights into the fusion features. A missing
        # checkpoint means this modality is unavailable, not a random embedding.
        emb = None
        if ssl_checkpoint:
            checkpoint_path = Path(ssl_checkpoint)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"SSL checkpoint does not exist: {checkpoint_path}")
            from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder
            encoder = SelfSupervisedTransitEncoder.load_checkpoint(checkpoint_path)
            if not encoder.is_fitted:
                raise ValueError(f"SSL checkpoint is not trained: {checkpoint_path}")
            if getattr(encoder, "data_source", "").upper() == "SYNTHETIC_DEMO":
                raise ValueError("Synthetic-demo SSL checkpoints cannot be used for observed-data vetting.")
            flux_2d = primary_zoom.flux if primary_zoom.flux.ndim == 2 else primary_zoom.flux.reshape(1, -1)
            emb = encoder.encode(flux_2d)[0]
    else:
        pca_enc = LightCurvePCAPrototypeEncoder(embedding_dim=16)
        emb = pca_enc.encode(primary_zoom.flux)
    phys_diag.modality_availability["ssl_representation"] = emb is not None
    tracker.finish(
        ssl_token,
        status="done" if emb is not None else "not_available",
        rows_out=int(len(emb)) if emb is not None else 0,
        rows_removed=0,
        rows_changed=nan_bins_in if emb is not None else 0,
        changes={"nan_bins_interpolated": nan_bins_in} if emb is not None else {},
        params={
            "encoder_mode": encoder_mode,
            "embedding_dim": int(len(emb)) if emb is not None else None,
            "checkpoint": Path(ssl_checkpoint).name if ssl_checkpoint else None,
        },
        explanation=(
            "Encoded 200-bin folded transit view into a 16-D embedding."
            if emb is not None
            else "No trained SSL checkpoint available; representation modality omitted."
        ),
    )

    tracker.add_unavailable(
        "clustering",
        "Clustering",
        "Not available — no clustering stage (e.g., k-means, UMAP, or t-SNE) is implemented in ASTROVET.",
    )

    # 8. Late Fusion & Triage
    fusion_description = "Combines physics diagnostics and SSL features to score the candidate and assign a triage state."
    if fusion.provenance.get("requires_spoc_dv_centroids"):
        fusion_description = "CatBoost combines physics diagnostics, SSL features, and the SPOC difference-image centroid measurements."
    if fusion.provenance.get("spoc_dv_vetting_groups"):
        fusion_description = "CatBoost combines physics, learned light-curve features, and additional SPOC vetting statistics."
    if archive_event is not None:
        fusion_description = "V5 ranks the archived SPOC event. V7 Feedback checks the light curve separately when eligible."
    clf_token = tracker.start(
        "classification_fusion",
        "Feature Fusion, Classification & Calibration",
        fusion_description,
        rows_in=1,
    )
    if archive_event is not None:
        check = pair.verify(model_root, archive_event, decision, resolved_fits, raw_lc)
        pred = pair.prediction(req_candidate_id, req_tic, decision, check, b_pred, phys_diag, run_id)
    else:
        pred = fusion.predict_single(
            candidate_id=req_candidate_id,
            tic_id=req_tic,
            baseline_pred=b_pred,
            physics_diag=phys_diag,
            ssl_embedding=emb,
            calibrator=None,
            run_id=run_id,
            centroid_measurements=centroid_measurements,
            vetting_fits_path=resolved_fits,
        )
        if fallback_reason:
            pred.explanation["fallback_reason"] = fallback_reason
    tracker.finish(
        clf_token,
        status="done",
        rows_out=1,
        rows_removed=0,
        params={
            "score_type": pred.score_type,
            "raw_score": pred.astrovet_raw_score,
            "calibrated_score": pred.calibrated_planet_like_probability,
            "is_calibrated": pred.is_calibrated,
            "triage_state": pred.triage_state.value,
            "feature_count": archive_event[0].shape[1] if archive_event is not None else (len(fusion.feature_names) if fusion.feature_names else 30),
        },
    )
    if is_synth_lightcurve or (b_pred and b_pred.is_synthetic):
        pred.is_synthetic = True
        # Keep synthetic demo/test outputs isolated from normal scientific reports
        out_dir_str = str(out_dir).replace("\\", "/")
        if out_dir_str.endswith("artifacts/reports"):
            out_dir = out_dir.parent / "synthetic_demo"
            out_dir.mkdir(parents=True, exist_ok=True)

    # Attach periodogram diagnostics to prediction
    pred.periodogram_diagnostics = periodogram_res

    # Add reason codes for periodogram results if diagnostic anomalies exist
    bls = periodogram_res.get("bls", {})
    tls = periodogram_res.get("tls", {})
    if tls.get("is_harmonic") or bls.get("is_harmonic"):
        if "PERIODICITY_HARMONIC_DETECTED" not in pred.reason_codes:
            pred.reason_codes.append("PERIODICITY_HARMONIC_DETECTED")
    if (tls.get("compared_to_ephemeris") and not tls.get("is_period_match") and tls.get("sde", 0) > 8.0) or \
       (bls.get("compared_to_ephemeris") and not bls.get("is_period_match") and bls.get("peak_snr", 0) > 6.0):
        if "PERIODICITY_MISMATCH" not in pred.reason_codes:
            pred.reason_codes.append("PERIODICITY_MISMATCH")
    if tls.get("odd_even_mismatch") is not None and tls.get("odd_even_mismatch", 0) > 3.0:
        if "TLS_ODD_EVEN_MISMATCH" not in pred.reason_codes:
            pred.reason_codes.append("TLS_ODD_EVEN_MISMATCH")
    if search_periods and not bls.get("is_available") and not tls.get("is_available"):
        if "PERIODICITY_NOT_DETECTED" not in pred.reason_codes:
            pred.reason_codes.append("PERIODICITY_NOT_DETECTED")

    # 9. Diagnostic Plot Generation (6-Panel including Periodograms)
    plot_file = out_dir / f"{req_candidate_id}_diagnostics.png"
    generate_candidate_diagnostic_plot(
        candidate_id=req_candidate_id,
        time=norm_lc.time,
        flux=norm_lc.flux_detrended,
        primary_zoom=primary_zoom,
        fit_res=fit_res,
        odd_zoom=odd_zoom,
        even_zoom=even_zoom,
        full_orbit=full_orbit,
        output_path=plot_file,
        periodogram_results=periodogram_res,
        candidate_period=resolved_period,
    )
    lightcurve_plot_file = out_dir / f"{req_candidate_id}_lightcurve.png"
    generate_lightcurve_explainer_plot(
        time=norm_lc.time,
        flux=norm_lc.flux_detrended,
        folded_view=primary_zoom,
        fit_res=fit_res,
        output_path=lightcurve_plot_file,
    )

    # 10. Markdown Vetting Report
    cand_rec = CandidateRecord(
        candidate_id=req_candidate_id,
        tic_id=req_tic,
        planet_num=req_plnt,
        sector_run=req_sec,
        ephemeris=Ephemeris(
            period_days=resolved_period,
            epoch_bjd_tdb=resolved_epoch,
            duration_hours=resolved_duration,
            transit_depth_ppm=resolved_depth,
        ),
        gaia_ruwe=ruwe,
        label_raw=label_val,
    )
    report_file = out_dir / f"{req_candidate_id}_report.md"
    generate_candidate_markdown_report(
        candidate=cand_rec,
        prediction=pred,
        plot_relative_path=plot_file.name,
        output_path=report_file,
    )

    lc_visuals = build_before_after_plot_series(
        raw_time=raw_lc.time,
        raw_flux=raw_lc.flux,
        raw_quality=raw_lc.quality,
        clean_time=norm_lc.time,
        clean_flux_detrended=norm_lc.flux_detrended,
    )
    processing_report_file = out_dir / f"{req_candidate_id}_processing_report.json"
    processing_report = assemble_processing_report(
        run_id=run_id,
        candidate_id=req_candidate_id,
        tic_id=req_tic,
        sector=raw_lc.sector if raw_lc.sector is not None else sec_num,
        pipeline_origin=raw_lc.pipeline_origin,
        upload_summary=fits_audit_raw,
        stages=tracker.stages,
        lightcurve_visuals=lc_visuals,
        prediction=pred,
        output_path=processing_report_file,
    )

    return {
        "candidate": cand_rec,
        "prediction": pred,
        "report_file": report_file,
        "processing_report_file": processing_report_file,
        "processing_report": processing_report,
        "plot_file": plot_file,
        "lightcurve_plot_file": lightcurve_plot_file,
        "periodogram_results": periodogram_res,
        "chart_data": build_diagnostic_chart_data(
            time=norm_lc.time,
            flux_cleaned=norm_lc.flux_detrended,
            flux_raw=clean_f,
            primary_zoom=primary_zoom,
            fit_res=fit_res,
            odd_zoom=odd_zoom,
            even_zoom=even_zoom,
            full_orbit=full_orbit,
            periodogram_results=periodogram_res,
            candidate_period=resolved_period,
            odd_even_diff_ppm=phys_diag.odd_even_depth_diff_ppm,
            secondary_depth_ppm=phys_diag.secondary_depth_ppm,
        ),
    }

# Backward compatibility alias
run_explain_and_report = vet_and_generate_report
