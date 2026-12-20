"""Structured, real-run Data Processing Report builder for ASTROVET.

Strictly additive instrumentation: never alters model scores, filtering,
normalization, or scientific logic. Every metric and plotted point comes
directly from the executed pipeline run.
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits

from astrovet.lightcurves.quality import DEFAULT_SPOC_QUALITY_BITMASK, SPOC_FLAG_DESCRIPTIONS
from astrovet.provenance import compute_sha256


def _safe_float(val: Any, digits: int = 6) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


LIVE_JOBS_LOCK = threading.Lock()
LIVE_JOBS: Dict[str, Dict[str, Any]] = {}

PLANNED_STAGES: List[Dict[str, str]] = [
    {"stage": "fits_reading", "label": "FITS Light-Curve Reading"},
    {"stage": "quality_filter", "label": "Quality & Finite Cadence Filtering"},
    {"stage": "outlier_removal", "label": "Outlier Removal (Sigma-Clipping)"},
    {"stage": "ephemeris_resolution", "label": "Ephemeris Resolution"},
    {"stage": "periodogram_search", "label": "Dual Periodicity Search (BLS & TLS)"},
    {"stage": "normalization_detrending", "label": "Segmented Normalization & Detrending"},
    {"stage": "phase_folding", "label": "Phase Folding & Multi-View Binning"},
    {"stage": "physics_diagnostics", "label": "Physics-Informed Diagnostics"},
    {"stage": "baseline_exominer", "label": "NASA ExoMiner++ Baseline Reference"},
    {"stage": "ssl_autoencoder", "label": "SSL Autoencoder Embedding (2-layer MLP)"},
    {"stage": "clustering", "label": "Clustering"},
    {"stage": "classification_fusion", "label": "Feature Fusion, Classification & Calibration"},
]


def init_live_job(job_id: str, candidate_id: Optional[str] = None) -> None:
    """Create a live progress entry pre-populated with planned waiting stages."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with LIVE_JOBS_LOCK:
        # Keep registry bounded to the 30 most recent jobs
        if len(LIVE_JOBS) >= 30:
            oldest = next(iter(LIVE_JOBS))
            LIVE_JOBS.pop(oldest, None)
        LIVE_JOBS[job_id] = {
            "job_id": job_id,
            "candidate_id": candidate_id,
            "status": "running",
            "started_at_utc": now_iso,
            "updated_at_utc": now_iso,
            "error": None,
            "stages": [
                {
                    "stage": s["stage"],
                    "label": s["label"],
                    "status": "waiting",
                    "rows_in": None,
                    "rows_removed": None,
                    "rows_changed": None,
                    "rows_out": None,
                    "changes": {},
                    "params": {},
                    "duration_ms": 0.0,
                    "explanation": "Waiting for previous stage...",
                }
                for s in PLANNED_STAGES
            ],
        }


def update_live_job_stage(job_id: str, stage_record: Dict[str, Any]) -> None:
    """Update or append a stage record in the live progress entry."""
    if not job_id:
        return
    with LIVE_JOBS_LOCK:
        job = LIVE_JOBS.get(job_id)
        if not job:
            return
        job["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        target_name = stage_record.get("stage")
        for idx, existing in enumerate(job["stages"]):
            if existing.get("stage") == target_name:
                job["stages"][idx] = dict(stage_record)
                return
        job["stages"].append(dict(stage_record))


def complete_live_job(job_id: str, status: str = "done", error: Optional[str] = None) -> None:
    """Mark a live progress job as done or failed."""
    if not job_id:
        return
    with LIVE_JOBS_LOCK:
        job = LIVE_JOBS.get(job_id)
        if not job:
            return
        job["status"] = status
        job["error"] = str(error) if error else None
        job["updated_at_utc"] = datetime.now(timezone.utc).isoformat()


def get_live_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Return a snapshot copy of a live progress job."""
    with LIVE_JOBS_LOCK:
        job = LIVE_JOBS.get(job_id)
        if not job:
            return None
        return {
            **job,
            "stages": [dict(s) for s in job["stages"]],
        }


class PipelineStageTracker:
    """Collects structured per-stage execution logs with timing, row accounting, and live updates."""

    def __init__(self, on_update: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.stages: List[Dict[str, Any]] = []
        self._on_update = on_update

    def _emit(self, rec: Dict[str, Any]) -> None:
        if self._on_update is not None:
            try:
                self._on_update(rec)
            except Exception:
                pass

    def start(self, stage: str, label: str, explanation: str, rows_in: Optional[int] = None) -> Dict[str, Any]:
        token = {
            "stage": stage,
            "label": label,
            "explanation": explanation,
            "rows_in": rows_in,
            "_t0": time.perf_counter(),
        }
        self._emit({
            "stage": stage,
            "label": label,
            "status": "running",
            "rows_in": rows_in,
            "rows_removed": None,
            "rows_changed": 0,
            "rows_out": None,
            "changes": {},
            "params": {},
            "duration_ms": 0.0,
            "explanation": explanation,
        })
        return token

    def finish(
        self,
        token: Dict[str, Any],
        status: str = "done",
        rows_out: Optional[int] = None,
        rows_removed: Optional[int] = None,
        rows_changed: Optional[int] = None,
        changes: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        explanation: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        duration_ms = round((time.perf_counter() - token["_t0"]) * 1000.0, 2)
        rows_in = token.get("rows_in")
        if rows_removed is None and rows_in is not None and rows_out is not None:
            rows_removed = max(0, int(rows_in) - int(rows_out))
        rec: Dict[str, Any] = {
            "stage": token["stage"],
            "label": token["label"],
            "status": status,
            "rows_in": rows_in,
            "rows_removed": rows_removed,
            "rows_changed": rows_changed if rows_changed is not None else 0,
            "rows_out": rows_out,
            "changes": changes or {},
            "params": params or {},
            "duration_ms": duration_ms,
            "explanation": explanation if explanation is not None else token["explanation"],
        }
        if error:
            rec["error"] = str(error)
        self.stages.append(rec)
        self._emit(rec)
        return rec

    def add_unavailable(self, stage: str, label: str, reason: str) -> Dict[str, Any]:
        rec = {
            "stage": stage,
            "label": label,
            "status": "not_available",
            "rows_in": None,
            "rows_removed": None,
            "rows_changed": None,
            "rows_out": None,
            "changes": {},
            "params": {},
            "duration_ms": 0.0,
            "explanation": reason,
        }
        self.stages.append(rec)
        self._emit(rec)
        return rec


def inspect_fits_table_quality(
    fits_path: str | Path,
    gap_threshold_days: float = 0.5,
    quality_bitmask: int = DEFAULT_SPOC_QUALITY_BITMASK,
    selected_flux_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only audit of raw FITS table columns, NaNs, duplicates, gaps, and flags."""
    p = Path(fits_path)
    file_size = p.stat().st_size if p.is_file() else 0
    ext = "".join(p.suffixes).lower()
    fmt = "FITS.GZ" if ext.endswith(".fits.gz") else ("FITS" if ext.endswith(".fits") else ext.lstrip(".").upper())

    columns_info: List[Dict[str, Any]] = []
    missing_per_column: List[Dict[str, Any]] = []
    total_rows = 0
    dup_timestamp_count = 0
    dup_row_count = 0
    gaps: List[Dict[str, Any]] = []
    time_span: Dict[str, Any] = {
        "start_btjd": None,
        "end_btjd": None,
        "span_days": None,
        "cadence_seconds": None,
    }
    quality_flag_breakdown: List[Dict[str, Any]] = []
    filter_breakdown: Dict[str, int] = {
        "non_finite_time": 0,
        "non_finite_flux": 0,
        "non_positive_flux": 0,
        "quality_flagged": 0,
        "non_finite_only_or_non_positive": 0,
        "quality_flagged_only": 0,
        "both_bad_and_flagged": 0,
        "total_removed": 0,
        "total_retained": 0,
    }
    primary_flux_col = selected_flux_col

    with fits.open(p) as hdul:
        table_hdu = None
        for hdu in hdul[1:]:
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                table_hdu = hdu
                break
        if table_hdu is None or table_hdu.data is None:
            raise ValueError(f"FITS file '{p.name}' contains no binary table HDU.")

        table = table_hdu.data
        names = list(table.names or [])
        total_rows = len(table)

        # Auto-detect selected flux column matching reader.py priority
        upper_names = [n.upper() for n in names]
        if primary_flux_col is None:
            for cand in ("PDCSAP_FLUX", "KSPSAP_FLUX", "SAP_FLUX", "FLUX"):
                if cand in upper_names:
                    primary_flux_col = names[upper_names.index(cand)]
                    break

        for col_name in names:
            col_arr = np.asarray(table[col_name])
            dtype_str = str(col_arr.dtype)
            is_float = np.issubdtype(col_arr.dtype, np.floating) or np.issubdtype(col_arr.dtype, np.complexfloating)
            nan_count = 0
            inf_count = 0
            if col_arr.ndim == 1 and is_float:
                nan_count = int(np.sum(np.isnan(col_arr)))
                inf_count = int(np.sum(np.isinf(col_arr)))
            elif col_arr.ndim > 1 and is_float:
                nan_count = int(np.sum(np.any(np.isnan(col_arr), axis=tuple(range(1, col_arr.ndim)))))
                inf_count = int(np.sum(np.any(np.isinf(col_arr), axis=tuple(range(1, col_arr.ndim)))))
            missing_total = nan_count + inf_count
            pct = round((missing_total / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
            columns_info.append({
                "name": col_name,
                "dtype": dtype_str,
                "shape": list(col_arr.shape[1:]) if col_arr.ndim > 1 else [],
            })
            if missing_total > 0 or col_name.upper() in {
                "TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "KSPSAP_FLUX", "KSPSAP_FLUX_ERR", "SAP_FLUX", "SAP_FLUX_ERR", "FLUX", "FLUX_ERR", "QUALITY"
            }:
                missing_per_column.append({
                    "column": col_name,
                    "nan_count": nan_count,
                    "inf_count": inf_count,
                    "missing_count": missing_total,
                    "missing_percent": pct,
                    "handling": (
                        "Removed if TIME or selected flux is non-finite"
                        if col_name.upper() == "TIME" or (primary_flux_col and col_name.upper() == primary_flux_col.upper())
                        else "Kept as-is (error column filtered only during phase folding)" if "ERR" in col_name.upper()
                        else "Kept (not used for filtering)"
                    ),
                })

        # Time analysis: span, cadence, duplicates, gaps
        if "TIME" in upper_names and total_rows > 0:
            t_col = names[upper_names.index("TIME")]
            t_raw = np.asarray(table[t_col], dtype=np.float64)
            t_finite = t_raw[np.isfinite(t_raw)]
            if len(t_finite) > 0:
                t_sorted = np.sort(t_finite)
                time_span["start_btjd"] = _safe_float(t_sorted[0], 4)
                time_span["end_btjd"] = _safe_float(t_sorted[-1], 4)
                time_span["span_days"] = _safe_float(t_sorted[-1] - t_sorted[0], 4)
                diffs = np.diff(t_sorted)
                pos_diffs = diffs[diffs > 0]
                if len(pos_diffs) > 0:
                    time_span["cadence_seconds"] = _safe_float(np.median(pos_diffs) * 86400.0, 2)
                dup_timestamp_count = int(np.sum(diffs == 0.0))
                gap_idx = np.where(diffs > gap_threshold_days)[0]
                for gi in gap_idx:
                    gaps.append({
                        "start_btjd": _safe_float(t_sorted[gi], 4),
                        "end_btjd": _safe_float(t_sorted[gi + 1], 4),
                        "duration_days": _safe_float(diffs[gi], 4),
                    })

        # Exact duplicate check on (TIME, selected_flux) pairs if both exist
        if "TIME" in upper_names and primary_flux_col and total_rows > 0:
            t_raw = np.asarray(table[names[upper_names.index("TIME")]], dtype=np.float64)
            f_raw = np.asarray(table[primary_flux_col], dtype=np.float64)
            both_fin = np.isfinite(t_raw) & np.isfinite(f_raw)
            if np.any(both_fin):
                pairs = np.column_stack((t_raw[both_fin], f_raw[both_fin]))
                unique_pairs = np.unique(pairs, axis=0)
                dup_row_count = int(len(pairs) - len(unique_pairs))

        # Exact per-category filter breakdown matching quality.py
        if "TIME" in upper_names and primary_flux_col and total_rows > 0:
            t_raw = np.asarray(table[names[upper_names.index("TIME")]], dtype=np.float64)
            f_raw = np.asarray(table[primary_flux_col], dtype=np.float64)
            if "QUALITY" in upper_names:
                q_raw = np.asarray(table[names[upper_names.index("QUALITY")]], dtype=np.int32)
            else:
                q_raw = np.zeros(total_rows, dtype=np.int32)

            nf_time = ~np.isfinite(t_raw)
            nf_flux = ~np.isfinite(f_raw)
            np_flux = np.isfinite(f_raw) & (f_raw <= 0.0)
            bad_val = nf_time | nf_flux | np_flux
            q_bad = (q_raw & quality_bitmask) != 0

            retained = (~bad_val) & (~q_bad)
            filter_breakdown = {
                "non_finite_time": int(np.sum(nf_time)),
                "non_finite_flux": int(np.sum(nf_flux)),
                "non_positive_flux": int(np.sum(np_flux)),
                "quality_flagged": int(np.sum(q_bad)),
                "non_finite_only_or_non_positive": int(np.sum(bad_val & ~q_bad)),
                "quality_flagged_only": int(np.sum(q_bad & ~bad_val)),
                "both_bad_and_flagged": int(np.sum(bad_val & q_bad)),
                "total_removed": int(total_rows - np.sum(retained)),
                "total_retained": int(np.sum(retained)),
            }

            for bit, desc in SPOC_FLAG_DESCRIPTIONS.items():
                cnt = int(np.sum((q_raw & bit) > 0))
                if cnt > 0:
                    quality_flag_breakdown.append({
                        "bit": bit,
                        "description": desc,
                        "count": cnt,
                        "percent": round((cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
                        "removed_by_bitmask": bool((bit & quality_bitmask) != 0),
                    })

    total_gap_duration = round(sum(g["duration_days"] or 0.0 for g in gaps), 4)
    return {
        "file_name": p.name,
        "file_size_bytes": file_size,
        "format": fmt,
        "sha256": compute_sha256(p) if p.is_file() else None,
        "total_rows": total_rows,
        "column_count": len(columns_info),
        "selected_flux_column": primary_flux_col,
        "columns": columns_info,
        "time_span": time_span,
        "missing_per_column": missing_per_column,
        "gaps": {
            "threshold_days": gap_threshold_days,
            "count": len(gaps),
            "total_duration_days": total_gap_duration,
            "longest_gap_days": max((g["duration_days"] or 0.0 for g in gaps), default=0.0),
            "items": gaps[:50],
        },
        "duplicates": {
            "duplicate_timestamps": dup_timestamp_count,
            "duplicate_time_flux_pairs": dup_row_count,
            "handling": "Kept — ASTROVET does not run a deduplication stage.",
        },
        "outliers": {
            "status": "not_available",
            "removed_count": 0,
            "handling": "Not available — no outlier-removal (sigma-clipping) stage is implemented in the pipeline.",
        },
        "quality_flags": {
            "bitmask_used": quality_bitmask,
            "breakdown": quality_flag_breakdown,
            "handling": "Removed when bit is in quality bitmask (default 6575).",
        },
        "filter_breakdown": filter_breakdown,
    }


def build_before_after_plot_series(
    raw_time: np.ndarray,
    raw_flux: np.ndarray,
    raw_quality: np.ndarray,
    clean_time: np.ndarray,
    clean_flux_detrended: np.ndarray,
    quality_bitmask: int = DEFAULT_SPOC_QUALITY_BITMASK,
    max_points: int = 1200,
) -> Dict[str, Any]:
    """Build downsampled raw vs cleaned/detrended series with removed points highlighted."""
    t_raw = np.asarray(raw_time, dtype=np.float64)
    f_raw = np.asarray(raw_flux, dtype=np.float64)
    q_raw = np.asarray(raw_quality, dtype=np.int32)

    valid_t = np.isfinite(t_raw)
    finite_f = np.isfinite(f_raw) & (f_raw > 0.0)
    q_ok = (q_raw & quality_bitmask) == 0
    kept_mask = valid_t & finite_f & q_ok
    removed_quality_mask = valid_t & finite_f & (~q_ok)
    removed_nonpos_mask = valid_t & np.isfinite(f_raw) & (f_raw <= 0.0)
    missing_flux_mask = valid_t & (~np.isfinite(f_raw))

    # Downsample kept raw points
    kept_idx = np.flatnonzero(kept_mask)
    if len(kept_idx) > max_points:
        kept_idx = kept_idx[np.linspace(0, len(kept_idx) - 1, max_points, dtype=int)]
    raw_kept_t = [_safe_float(t_raw[i], 5) for i in kept_idx]
    raw_kept_f = [_safe_float(f_raw[i], 6) for i in kept_idx]

    # Downsample removed points (quality / non-positive) with actual y values
    rem_idx = np.flatnonzero(removed_quality_mask | removed_nonpos_mask)
    if len(rem_idx) > 400:
        rem_idx = rem_idx[np.linspace(0, len(rem_idx) - 1, 400, dtype=int)]
    removed_points = [
        {
            "t": _safe_float(t_raw[i], 5),
            "f": _safe_float(f_raw[i], 6),
            "reason": "non_positive_flux" if removed_nonpos_mask[i] else "quality_flagged",
        }
        for i in rem_idx
    ]

    # Downsample missing-flux timestamps (for gap/missing strip chart)
    miss_idx = np.flatnonzero(missing_flux_mask)
    if len(miss_idx) > 600:
        miss_idx = miss_idx[np.linspace(0, len(miss_idx) - 1, 600, dtype=int)]
    missing_timestamps = [_safe_float(t_raw[i], 5) for i in miss_idx]

    # Downsample cleaned/detrended series
    ct = np.asarray(clean_time, dtype=np.float64)
    cf = np.asarray(clean_flux_detrended, dtype=np.float64)
    c_fin = np.isfinite(ct) & np.isfinite(cf)
    c_idx = np.flatnonzero(c_fin)
    if len(c_idx) > max_points:
        c_idx = c_idx[np.linspace(0, len(c_idx) - 1, max_points, dtype=int)]
    clean_t_out = [_safe_float(ct[i], 5) for i in c_idx]
    clean_f_out = [_safe_float(cf[i], 6) for i in c_idx]

    return {
        "raw_kept": {"time": raw_kept_t, "flux": raw_kept_f, "total_points": int(np.sum(kept_mask))},
        "removed_points": {"items": removed_points, "total_points": int(np.sum(removed_quality_mask | removed_nonpos_mask))},
        "missing_flux_timestamps": {"time": missing_timestamps, "total_points": int(np.sum(missing_flux_mask))},
        "cleaned_detrended": {"time": clean_t_out, "flux": clean_f_out, "total_points": int(np.sum(c_fin))},
        "downsampled_limit": max_points,
    }


def assemble_processing_report(
    *,
    run_id: str,
    candidate_id: str,
    tic_id: Optional[int],
    sector: Optional[int | str],
    pipeline_origin: str,
    upload_summary: Dict[str, Any],
    stages: List[Dict[str, Any]],
    lightcurve_visuals: Dict[str, Any],
    prediction: Any,
    extra_warnings: Optional[List[str]] = None,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Assemble final JSON-serializable Data Processing Report."""
    warnings: List[str] = list(extra_warnings or [])

    fb = upload_summary.get("filter_breakdown", {})
    total_rows = int(upload_summary.get("total_rows") or 0)
    removed_total = int(fb.get("total_removed") or 0)
    if total_rows > 0:
        removed_pct = (removed_total / total_rows) * 100.0
        if removed_pct >= 50.0:
            warnings.append(f"High share of removed/missing data: {removed_pct:.1f}% of raw cadences were excluded.")
        elif removed_pct >= 25.0:
            warnings.append(f"Moderate share of removed/missing data: {removed_pct:.1f}% of raw cadences were excluded.")
    sel_col = upload_summary.get("selected_flux_column")
    for mc in upload_summary.get("missing_per_column", []):
        if sel_col and mc["column"].upper() == sel_col.upper() and mc["missing_percent"] >= 20.0:
            warnings.append(
                f"Selected flux column '{mc['column']}' has {mc['missing_percent']:.1f}% missing/non-finite values."
            )
    if upload_summary.get("duplicates", {}).get("duplicate_timestamps", 0) > 0:
        dup_n = upload_summary["duplicates"]["duplicate_timestamps"]
        warnings.append(f"Found {dup_n} duplicate timestamp(s); kept because no deduplication stage is implemented.")
    if upload_summary.get("gaps", {}).get("count", 0) > 0:
        g_cnt = upload_summary["gaps"]["count"]
        g_long = upload_summary["gaps"]["longest_gap_days"]
        warnings.append(f"Detected {g_cnt} time gap(s) > {upload_summary['gaps']['threshold_days']} d (longest: {g_long} d).")
    if tic_id is None:
        warnings.append("TIC ID header keyword is missing from the FITS file.")
    if sector is None:
        warnings.append("SECTOR header keyword is missing from the FITS file.")
    if prediction is not None:
        if prediction.baseline_score is None:
            warnings.append("NASA ExoMiner++ baseline score is unavailable for this target.")
        if not prediction.is_calibrated:
            warnings.append("Prediction score is uncalibrated (no fitted calibrator applied).")
        for mod in getattr(prediction, "missing_modalities", []) or []:
            if mod != "baseline_score":
                warnings.append(f"Diagnostic modality unavailable: {mod}.")

    top_features: List[Dict[str, Any]] = []
    expl = getattr(prediction, "explanation", None) or {}
    if isinstance(expl, dict) and expl.get("top_contributions"):
        top_features = [
            {
                "feature": str(item.get("feature", "")),
                "logit_contribution": _safe_float(item.get("logit_contribution"), 5),
                "direction": "planet-like (+)" if float(item.get("logit_contribution", 0.0)) >= 0 else "false-positive (-)",
            }
            for item in expl["top_contributions"][:10]
        ]

    report = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "candidate_id": candidate_id,
        "upload_summary": {
            "file_name": upload_summary.get("file_name"),
            "file_size_bytes": upload_summary.get("file_size_bytes"),
            "format": upload_summary.get("format"),
            "sha256": upload_summary.get("sha256"),
            "tic_id": tic_id,
            "sector": sector,
            "pipeline_origin": pipeline_origin,
            "total_rows": total_rows,
            "column_count": upload_summary.get("column_count"),
            "selected_flux_column": sel_col,
            "columns": upload_summary.get("columns", []),
            "time_span": upload_summary.get("time_span", {}),
        },
        "data_quality": {
            "missing_per_column": upload_summary.get("missing_per_column", []),
            "gaps": upload_summary.get("gaps", {}),
            "duplicates": upload_summary.get("duplicates", {}),
            "outliers": upload_summary.get("outliers", {}),
            "quality_flags": upload_summary.get("quality_flags", {}),
            "filter_breakdown": fb,
        },
        "stages": stages,
        "visuals": {
            **lightcurve_visuals,
            "cluster_plot": {
                "status": "not_available",
                "reason": "No clustering model (e.g., k-means, UMAP, or t-SNE) is implemented in ASTROVET.",
            },
        },
        "result": {
            "predicted_class": prediction.triage_state.value if prediction else None,
            "raw_score": _safe_float(prediction.astrovet_raw_score, 4) if prediction else None,
            "calibrated_score": _safe_float(prediction.calibrated_planet_like_probability, 4) if prediction else None,
            "is_calibrated": bool(prediction.is_calibrated) if prediction else False,
            "score_type": prediction.score_type if prediction else None,
            "predictive_uncertainty": _safe_float(prediction.predictive_uncertainty, 4) if prediction else None,
            "baseline_score": _safe_float(prediction.baseline_score, 4) if prediction else None,
            "top_features": top_features,
            "explanation_basis": expl.get("basis") if isinstance(expl, dict) else None,
            "reason_codes": list(getattr(prediction, "reason_codes", []) or []) if prediction else [],
        },
        "warnings": warnings,
        "total_duration_ms": round(sum(float(s.get("duration_ms") or 0.0) for s in stages), 2),
    }

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
