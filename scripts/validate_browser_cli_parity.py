"""Run a real FITS browser-versus-CLI parity check and save provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
import re
from datetime import datetime, timezone
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from astrovet.explain.report import vet_and_generate_report  # noqa: E402
from astrovet.ui.server import (  # noqa: E402
    AstrovetDashboardHandler, resolve_ssl_checkpoint, resolve_fusion_model,
)


def stable(value):
    """Only wall-clock timestamps differ between otherwise identical searches."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k != "timestamp_utc"}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def stable_report(text):
    return "\n".join(
        line for line in text.splitlines()
        if not re.match(r"\*\*(Report Generated|Execution Run ID):", line)
    )


def file_provenance(path):
    if path is None:
        return None
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fits",
        type=Path,
        required=True,
    )
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--period", type=float)
    parser.add_argument("--epoch", type=float)
    parser.add_argument("--duration", type=float, help="Hours")
    parser.add_argument("--depth", type=float, help="Parts per million")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts/reports/browser_cli_parity_verification.json",
    )
    args = parser.parse_args()
    fits_path = args.fits.resolve()
    if not fits_path.is_file():
        parser.error(f"FITS input does not exist: {fits_path}")

    server = HTTPServer(("127.0.0.1", 0), AstrovetDashboardHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="astrovet-parity-") as temp_dir, \
                patch("astrovet.ui.server.generate_groq_explanation", return_value=(None, "Disabled in parity validation")), \
                patch("astrovet.ui.server.get_tess_cutout", side_effect=RuntimeError("Disabled in parity validation")):
            server.report_root = Path(temp_dir) / "browser"
            cli_result = vet_and_generate_report(
                fits_file=fits_path,
                candidate_id=args.candidate_id,
                output_dir=Path(temp_dir) / "cli",
                period=args.period,
                epoch=args.epoch,
                duration=args.duration,
                depth=args.depth,
                ssl_checkpoint=resolve_ssl_checkpoint(),
                model_artifact=resolve_fusion_model(),
            )
            cli_prediction = cli_result["prediction"]

            boundary = "----ASTROVETParityBoundary7MA4YWxkTrZu0gW"
            form_body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{fits_path.name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8") + fits_path.read_bytes()
            for field, value in (
                ("candidate_id", args.candidate_id),
                ("period", args.period),
                ("epoch", args.epoch),
                ("duration", args.duration),
                ("depth", args.depth),
            ):
                if value is None:
                    continue
                form_body += (
                    f"\r\n--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field}"\r\n\r\n{value}'
                ).encode("utf-8")
            form_body += f"\r\n--{boundary}--\r\n".encode("utf-8")

            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/upload_and_vet",
                data=form_body,
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}"
                },
                method="POST",
            )
            with urlopen(request, timeout=180) as response:
                browser_data = json.loads(response.read().decode("utf-8"))

            base_url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base_url + browser_data["report_url"], timeout=30) as response:
                browser_report = response.read().decode("utf-8")
            cli_report = Path(cli_result["report_file"]).read_text(encoding="utf-8")
            images_available = True
            for key in ("plot_url", "lightcurve_plot_url"):
                with urlopen(base_url + browser_data[key], timeout=30) as response:
                    images_available &= response.read(8) == b"\x89PNG\r\n\x1a\n"

        checks = {
            "candidate_id": browser_data["candidate_id"] == cli_prediction.candidate_id,
            "raw_score": abs(browser_data["astrovet_raw_score"] - cli_prediction.astrovet_raw_score) <= 1e-4,
            "triage": browser_data["class_or_triage_state"] == cli_prediction.triage_state.value,
            "baseline_score": browser_data["baseline_score"] == cli_prediction.baseline_score,
            "diagnostics": stable(browser_data["diagnostics"]) == stable(cli_prediction.physics_diagnostics.model_dump(mode="json")),
            "explanation": stable(browser_data["score_explanation"]) == stable(cli_prediction.explanation),
            "saved_report": stable_report(browser_report) == stable_report(cli_report),
            "plot_downloads": images_available,
        }
        cli_calibrated = cli_prediction.calibrated_planet_like_probability
        browser_calibrated = browser_data.get("calibrated_planet_like_probability")
        checks["calibrated_probability"] = (
            browser_calibrated is None and cli_calibrated is None
        ) or (
            browser_calibrated is not None
            and cli_calibrated is not None
            and abs(browser_calibrated - cli_calibrated) <= 1e-4
        )
        report = {
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "verified" if all(checks.values()) else "mismatch",
            "input": {
                "path": str(fits_path.relative_to(PROJECT_ROOT))
                if fits_path.is_relative_to(PROJECT_ROOT)
                else str(fits_path),
                "sha256": hashlib.sha256(fits_path.read_bytes()).hexdigest(),
                "bytes": fits_path.stat().st_size,
                "candidate_id": args.candidate_id,
                "ephemeris_overrides": {k: getattr(args, k) for k in ("period", "epoch", "duration", "depth")},
            },
            "models": {"ssl": file_provenance(resolve_ssl_checkpoint()), "fusion": file_provenance(resolve_fusion_model())},
            "scope": "Upload HTTP endpoint versus CLI engine; optional remote Groq and pixel retrieval disabled; not a rendered-browser test.",
            "report_sha256": {"browser": hashlib.sha256(browser_report.encode()).hexdigest(), "cli": hashlib.sha256(cli_report.encode()).hexdigest()},
            "upload_audit": browser_data["upload_audit"],
            "checks": checks,
            "browser": {
                "raw_score": browser_data["astrovet_raw_score"],
                "calibrated_probability": browser_calibrated,
                "triage": browser_data["class_or_triage_state"],
                "baseline_score": browser_data["baseline_score"],
            },
            "cli": {
                "raw_score": cli_prediction.astrovet_raw_score,
                "calibrated_probability": cli_calibrated,
                "triage": cli_prediction.triage_state.value,
                "baseline_score": cli_prediction.baseline_score,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if all(checks.values()) else 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
