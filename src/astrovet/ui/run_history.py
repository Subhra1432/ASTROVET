"""Durable dashboard snapshots, alongside each run's immutable report artifacts."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from astrovet.views.periodogram import compute_tls_periodogram
from astrovet.explain.plots import generate_tls_profile_plot


def run_directory(report_root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Invalid saved run ID.")
    directory = (report_root / run_id).resolve()
    if directory.parent != report_root.resolve():
        raise ValueError("Invalid saved run directory.")
    return directory


def save_run(report_root: Path, payload: dict[str, Any], filename: str | None = None) -> None:
    """Publish the summary only after the complete dashboard payload is on disk."""
    directory = run_directory(report_root, payload["run_id"])
    directory.mkdir(parents=True, exist_ok=True)
    payload["saved_at"] = datetime.now(timezone.utc).isoformat()
    payload["input_filename"] = (filename or payload.get("fits_file_used", "FITS")).replace("\\", "/").rsplit("/", 1)[-1]
    payload["saved_result_url"] = f"/artifacts/reports/{directory.name}/dashboard_result.json"
    summary = {key: payload.get(key) for key in (
        "run_id", "candidate_id", "saved_at", "input_filename", "input_size_bytes",
        "astrovet_raw_score", "class_or_triage_state", "saved_result_url",
    )}
    for name, data in (("dashboard_result", payload), ("run_summary", summary)):
        temporary = directory / f"{name}.tmp"
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(directory / f"{name}.json")


def list_runs(report_root: Path) -> list[dict[str, Any]]:
    runs = []
    for path in report_root.glob("*/run_summary.json"):
        try:
            directory = run_directory(report_root, path.parent.name)
            summary = json.loads(path.read_text(encoding="utf-8"))
            if summary.get("run_id") == directory.name and (directory / "dashboard_result.json").is_file():
                runs.append(summary)
        except (OSError, ValueError, AttributeError):
            continue
    return sorted(runs, key=lambda run: run.get("saved_at", ""), reverse=True)


def load_run(report_root: Path, run_id: str) -> dict[str, Any]:
    directory = run_directory(report_root, run_id)
    result_path = directory / "dashboard_result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    # Older snapshots were created before the TLS backend was bundled. Rebuild
    # their TLS phase profile once from the retained chart data so an update of
    # the desktop app also repairs existing saved runs.
    chart_data = payload.get("chart_data") or {}
    periodogram = chart_data.get("periodogram") or {}
    tls = periodogram.get("tls") or {}
    time_series = chart_data.get("time_series") or {}
    # Only migrate real dashboard snapshots. Small synthetic payloads used by
    # API callers/tests may also contain chart-shaped data but are not saved
    # diagnostic reports and must remain byte-for-byte unchanged.
    has_saved_tls_panel = bool((payload.get("panel_urls") or {}).get("diag_tls_profile"))
    if (has_saved_tls_panel and not tls.get("is_available") and not tls.get("refresh_attempted")
            and time_series.get("time_btjd") and time_series.get("flux_cleaned")):
        tls["refresh_attempted"] = True
        try:
            refreshed = compute_tls_periodogram(
                np.asarray(time_series["time_btjd"], dtype=float),
                np.asarray(time_series["flux_cleaned"], dtype=float),
                candidate_period=periodogram.get("candidate_period_days"),
            )
            if refreshed.get("is_available"):
                tls = refreshed
                periodogram["tls"] = tls
                chart_data["periodogram"] = periodogram
                payload["chart_data"] = chart_data
                panel_name = f"{payload.get('candidate_id', run_id)}_panel_4_tls.png"
                generate_tls_profile_plot(tls, directory / panel_name)
                payload.setdefault("panel_urls", {})["diag_tls_profile"] = f"/artifacts/reports/{run_id}/{panel_name}"
                payload["active_reasons"] = [reason for reason in payload.get("active_reasons", []) if reason != "MISSING_TLS_PERIODOGRAM"]
            else:
                periodogram["tls"] = tls
                chart_data["periodogram"] = periodogram
                payload["chart_data"] = chart_data
            result_path.write_text(json.dumps(payload), encoding="utf-8")
        except Exception as exc:
            tls["reason"] = f"TLS refresh failed: {exc}"
            periodogram["tls"] = tls
            chart_data["periodogram"] = periodogram
            payload["chart_data"] = chart_data
    return payload
