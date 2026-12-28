"""Durable dashboard snapshots, alongside each run's immutable report artifacts."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from time import perf_counter_ns
from typing import Any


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
    # Rapid saves can share one UTC timestamp on Windows. Persist a high-resolution
    # tie breaker in the summary so a restart cannot reorder them by random run ID.
    summary["_save_order"] = perf_counter_ns()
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
                order = summary.pop("_save_order", 0)
                runs.append((order if isinstance(order, int) else 0, summary))
        except (OSError, ValueError, AttributeError):
            continue
    runs.sort(key=lambda pair: (pair[1].get("saved_at", ""), pair[0]), reverse=True)
    return [summary for _, summary in runs]


def load_run(report_root: Path, run_id: str) -> dict[str, Any]:
    """Load a snapshot unchanged. Display samples cannot reproduce a FITS analysis."""
    directory = run_directory(report_root, run_id)
    result_path = directory / "dashboard_result.json"
    return json.loads(result_path.read_text(encoding="utf-8"))
