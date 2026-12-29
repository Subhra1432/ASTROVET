"""
Lightweight local HTTP dashboard server for ASTROVET.
Provides interactive human review, candidate vetting, and secure TESS FITS upload interface.

Scientific safeguards:
- Preserves uploaded FITS originals unchanged under an isolated data/uploads directory.
- Rejects arbitrary server file paths requested from the browser.
- Enforces strict file type, magic byte, and size limits.
- Audits and displays SHA-256, metadata, cadence attrition, quality flag rejections, and segments.
- Automatically executes full vetting pipeline reusing vet_and_generate_report.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import math
import email
from email.policy import default as email_default_policy
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from typing import Any, Dict, Optional, Tuple
from uuid import uuid4

from astrovet.baseline.adapter import ExoMinerBaselineAdapter
from astrovet.explain.report import vet_and_generate_report
from astrovet.explain.pixel_preview import get_tess_cutout, render_tess_pixel_preview
from astrovet.explain.pdf_report import generate_saved_run_pdf, generate_legacy_report_pdf
from astrovet.explain.groq_explainer import generate_groq_explanation, answer_groq_project_question
from astrovet.explain.processing_report import (
    init_live_job,
    update_live_job_stage,
    complete_live_job,
    get_live_job,
)
from astrovet.explain.plots import generate_fit_residuals_plot, generate_session_cohort_plot
from astrovet.ui.evaluation_api import (
    build_evaluation_payload,
    build_reports_index,
    evaluate_uploaded_dataset,
    render_live_eval_chart_png,
    run_live_reproducibility_proof,
)
from astrovet.ids import parse_candidate_string, make_canonical_candidate_id, resolve_candidate_identity
from astrovet.ui.run_history import list_runs, load_run, save_run
from astrovet.lightcurves.validator import (
    store_uploaded_lightcurve,
    audit_lightcurve_fits,
    MAX_UPLOAD_SIZE_BYTES,
)


def _safe_round(value: Any, ndigits: int) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, ndigits)


UI_DIR = Path(__file__).parent / "static"
PROJECT_ROOT = Path(os.environ.get("ASTROVET_PROJECT_ROOT", Path(__file__).resolve().parent.parent.parent.parent)).expanduser().resolve()
EVALUATION_ROOT = Path(os.environ.get("ASTROVET_EVALUATION_ROOT", PROJECT_ROOT)).resolve()


def resolve_ssl_checkpoint() -> Optional[Path]:
    """Resolve an explicitly configured or project-local real-data encoder."""
    configured = os.environ.get("ASTROVET_SSL_CHECKPOINT")
    if configured:
        checkpoint = Path(configured).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"ASTROVET_SSL_CHECKPOINT points to a missing file: {checkpoint}")
        return checkpoint
    candidates = (
        PROJECT_ROOT / "artifacts" / "models" / "ssl_encoder_trainhosts_v1.npz",
        PROJECT_ROOT / "artifacts" / "models" / "ssl_encoder_real_qlp_trainhosts_v2.npz",
        PROJECT_ROOT / "data" / "checkpoints" / "ssl_transit_encoder.npz",
    )
    return next((path for path in candidates if path.is_file()), None)


def resolve_fusion_model() -> Optional[Path]:
    """Resolve an explicitly configured or project-local research fusion head."""
    configured = os.environ.get("ASTROVET_FUSION_MODEL")
    if configured:
        model = Path(configured).expanduser().resolve()
        if not model.is_file():
            raise FileNotFoundError(f"ASTROVET_FUSION_MODEL points to a missing file: {model}")
        return model
    candidates = (
        PROJECT_ROOT / "artifacts" / "models" / "fusion_classifier.joblib",
        PROJECT_ROOT / "artifacts" / "models" / "astrovet_ssl_physics_fusion_research.joblib",
    )
    return next((path for path in candidates if path.is_file()), None)


class AstrovetDashboardHandler(BaseHTTPRequestHandler):
    timeout = 30

    @property
    def report_root(self) -> Path:
        """Allow isolated validation servers without redirecting model/data lookup."""
        return Path(getattr(self.server, "report_root", PROJECT_ROOT / "artifacts" / "reports")).resolve()

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output concise
        pass

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == "/" or path == "/index.html":
            index_file = UI_DIR / "index.html"
            if index_file.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(index_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Index file not found")
            return

        elif path == "/archive-review.js":
            source = (UI_DIR / "archive-review.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(source)))
            self.end_headers()
            self.wfile.write(source)
            return

        elif path in ("/favicon.ico", "/app-icon.png"):
            icon_file = UI_DIR / path.lstrip("/")
            if not icon_file.is_file():
                self.send_error(404, "Icon not found")
                return
            data = icon_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/x-icon" if path.endswith(".ico") else "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(data)
            return

        elif path.startswith("/artifacts/reports/"):
            rel_path = path[len("/artifacts/reports/"):]
            report_root = self.report_root
            report_file = (report_root / rel_path).resolve()
            if report_file != report_root and report_root not in report_file.parents:
                self.send_error(404, "Artifact file not found")
                return
            if rel_path.startswith("research_figures/") and (EVALUATION_ROOT != PROJECT_ROOT or not report_file.is_file()):
                canonical_fig_root = (EVALUATION_ROOT / "artifacts" / "reports" / "research_figures").resolve()
                fallback_file = (EVALUATION_ROOT / "artifacts" / "reports" / rel_path).resolve()
                if (fallback_file == canonical_fig_root or canonical_fig_root in fallback_file.parents) and fallback_file.is_file():
                    report_file = fallback_file
            if report_file.is_file():
                mime, _ = mimetypes.guess_type(str(report_file))
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.end_headers()
                with open(report_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Artifact file not found")
            return

        elif path == "/api/review_exports":
            from astrovet.explain.review_exports import prepare_exports
            run_id = parse_qs(parsed_url.query).get("run_id", [""])[0]
            try:
                run = load_run(self.report_root, run_id)
                if run.get("run_id") != run_id:
                    raise ValueError("Run identity mismatch")
                exports = prepare_exports(run, self.report_root)
            except (ValueError, FileNotFoundError, KeyError):
                self._send_json_error(404, "Saved review unavailable.")
                return
            except OSError:
                self._send_json_error(500, "Could not write review files.")
                return
            self._send_json_success(exports)
            return

        elif path == "/api/report_pdf":
            run_id = parse_qs(parsed_url.query).get("run_id", [None])[0]
            candidate_id = parse_qs(parsed_url.query).get("candidate_id", [None])[0]
            try:
                reference = PROJECT_ROOT / "artifacts" / "reports" / "research_figures" / "toi700d_reference_cutout.png"
                if run_id:
                    pdf_file = generate_saved_run_pdf(load_run(self.report_root, run_id), self.report_root, reference)
                elif candidate_id:
                    pdf_file = generate_legacy_report_pdf(self.report_root, candidate_id, reference)
                else:
                    raise ValueError("Missing report identifier.")
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", f'attachment; filename="{pdf_file.name}"')
                self.send_header("Content-Length", str(pdf_file.stat().st_size))
                self.end_headers()
                with pdf_file.open("rb") as source:
                    self.wfile.write(source.read())
            except (ValueError, FileNotFoundError):
                self._send_json_error(404, "Saved run not found.")
            except (OSError, KeyError):
                self._send_json_error(500, "Could not build the PDF report.")
            return

        elif path == "/api/runs":
            run_id = parse_qs(parsed_url.query).get("run_id", [None])[0]
            try:
                payload = load_run(self.report_root, run_id) if run_id else {"runs": list_runs(self.report_root)}
                self._send_json_success(payload)
            except FileNotFoundError:
                self._send_json_error(404, "Saved run not found.")
            except ValueError:
                self._send_json_error(400, "Invalid saved run ID or unreadable saved result.")
            except OSError:
                self._send_json_error(500, "Could not read saved results from disk.")
            return

        elif path == "/api/evaluation":
            self._send_json_success(build_evaluation_payload(self.report_root, EVALUATION_ROOT))
            return

        elif path == "/api/reports":
            self._send_json_success(build_reports_index(self.report_root, EVALUATION_ROOT))
            return

        elif path == "/api/live_eval_chart":
            query = parse_qs(parsed_url.query)
            chart_type = query.get("type", ["session_overview"])[0]
            cid = query.get("candidate_id", [None])[0]
            try:
                png_bytes = render_live_eval_chart_png(chart_type, self.report_root, EVALUATION_ROOT, candidate_id=cid)
            except (ValueError, KeyError, TypeError, IndexError):
                self._send_json_error(404, "The saved measurements for this chart are missing or incomplete.")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(png_bytes)))
            self.end_headers()
            self.wfile.write(png_bytes)
            return

        elif path == "/api/job_status":
            query = parse_qs(parsed_url.query)
            job_id = (query.get("job_id", [""])[0] or "").strip()
            if not job_id:
                self._send_json_error(400, "job_id query parameter is required.")
                return
            job = get_live_job(job_id)
            if job is None:
                self._send_json_success({"job_id": job_id, "status": "waiting", "stages": []})
                return
            self._send_json_success(job)
            return

        elif path == "/api/vet":
            query = parse_qs(parsed_url.query)
            candidate_id_param = query.get("candidate_id", [None])[0]
            if not candidate_id_param or not candidate_id_param.strip():
                self._send_json_error(400, "candidate_id query parameter is required. A real candidate ID must be specified (e.g. 390651552-1-S23).")
                return

            candidate_id = candidate_id_param.strip()
            fits_file_param = query.get("fits_file", [None])[0]
            fits_file = fits_file_param.strip() if fits_file_param and fits_file_param.strip() else None
            retry_id = query.get("retry_run_id", [None])[0]
            previous = {}
            if retry_id:
                try:
                    previous = load_run(self.report_root, retry_id)
                    fits_file = previous.get("fits_file_used")
                    if previous.get("candidate_id") != candidate_id or not fits_file or not Path(fits_file).is_file():
                        raise ValueError
                except (ValueError, OSError):
                    self._send_json_error(400, "The original file could not be found. Please upload it again.")
                    return
            retrieve_mast = query.get("retrieve_mast", ["false"])[0].lower() in ["true", "1", "yes"]
            baseline_mode = query.get("baseline_mode", [os.environ.get("ASTROVET_BASELINE_MODE", "catalog")])[0]
            job_id = (query.get("job_id", [""])[0] or "").strip() or None
            if baseline_mode not in {"catalog", "container"}:
                self._send_json_error(400, "baseline_mode must be 'catalog' or 'container'.")
                return

            # Security: prevent arbitrary filesystem access from browser
            if fits_file:
                p_fits = Path(fits_file).resolve()
                allowed_roots = [
                    (PROJECT_ROOT / "data").resolve(),
                    (PROJECT_ROOT / "artifacts").resolve(),
                ]
                # Also allow an explicitly configured dataset directory if set
                external_dataset_env = os.environ.get("ASTROVET_DATA_DIR", "").strip()
                if external_dataset_env:
                    external_dataset = Path(external_dataset_env).expanduser().resolve()
                    if external_dataset.is_dir():
                        allowed_roots.append(external_dataset)

                is_allowed = any(root == p_fits or root in p_fits.parents for root in allowed_roots)
                if not is_allowed:
                    self._send_json_error(400, "Arbitrary server file paths are not permitted. Please upload your FITS light curve using the upload control.")
                    return

            try:
                period = float(query["period"][0]) if "period" in query and query["period"][0] else None
                epoch = float(query["epoch"][0]) if "epoch" in query and query["epoch"][0] else None
                duration = float(query["duration"][0]) if "duration" in query and query["duration"][0] else None
                depth = float(query["depth"][0]) if "depth" in query and query["depth"][0] else None
            except (TypeError, ValueError):
                self._send_json_error(400, "period, epoch, duration, and depth must be numeric values.")
                return
            if any(value is not None and not math.isfinite(value) for value in (period, epoch, duration, depth)):
                self._send_json_error(400, "period, epoch, duration, and depth must be finite numeric values.")
                return
            if period is not None and period <= 0 or duration is not None and duration <= 0:
                self._send_json_error(400, "period and duration must be greater than zero.")
                return
            if depth is not None and depth <= 0:
                self._send_json_error(400, "depth must be greater than zero.")
                return

            try:
                cand_ident = resolve_candidate_identity(candidate_id=candidate_id)
            except Exception as e:
                self._send_json_error(400, f"Invalid candidate ID format: {e}")
                return

            # An explicit upload or retry always takes precedence over cached data.
            if not fits_file:
                from astrovet.models.dashboard_pair import cached_lightcurve
                fits_file = cached_lightcurve(PROJECT_ROOT, cand_ident.candidate_id)

            # Real data verification: check local FITS or explicit online MAST retrieval
            if not fits_file:
                local_data_root = (PROJECT_ROOT / "data" / "raw" / "mast")
                local_candidates = list(local_data_root.glob(f"*{cand_ident.tic_id}*.fits"))
                if not local_candidates:
                    nested = list(local_data_root.glob(f"**/*{cand_ident.tic_id}*_lc.fits"))
                    if nested:
                        local_candidates = nested

                if local_candidates:
                    fits_file = str(local_candidates[0])
                elif retrieve_mast:
                    from astrovet.ingest.mast import fetch_tess_lightcurve
                    try:
                        sec_num = int(cand_ident.sector_run.split("-")[0].replace("S", ""))
                    except Exception:
                        sec_num = 23
                    try:
                        fetch_res = fetch_tess_lightcurve(
                            tic_id=cand_ident.tic_id,
                            output_dir=local_data_root,
                            sector=sec_num,
                            offline_mode=False,
                            fixture_if_offline=False,
                        )
                        fits_file = str(fetch_res["product_file"])
                    except Exception as e:
                        self._send_json_error(502,
                            f"Official MAST retrieval failed for TIC {cand_ident.tic_id} Sector {sec_num}: {e}. "
                            f"Silent synthetic fallback is disabled."
                        )
                        return
                else:
                    self._send_json_error(400,
                        f"No real observed FITS light curve found locally for TIC {cand_ident.tic_id}. "
                        f"Please supply an explicit fits_file path or pass retrieve_mast=true to download official SPOC data. "
                        f"Silent synthetic fallback is disabled."
                    )
                    return

            # A failed TLS search can affect the period, fit, score and reports.
            # Retry the whole analysis from the original measurements in a new run.
            retry_audit = None
            if retry_id:
                try:
                    retry_audit = audit_lightcurve_fits(Path(fits_file))
                except (ValueError, OSError):
                    self._send_json_error(400, "Could not read the saved light curve. Please upload it again.")
                    return
                digest = (previous.get("upload_audit") or {}).get("sha256")
                if digest and retry_audit["sha256"] != digest:
                    self._send_json_error(400, "The saved file has changed. Please upload the original FITS file again.")
                    return

            try:
                payload = self._execute_vetting(
                    candidate_id=candidate_id,
                    fits_file=fits_file,
                    period=period,
                    epoch=epoch,
                    duration=duration,
                    depth=depth,
                    baseline_mode=baseline_mode,
                    job_id=job_id,
                )
                payload["input_size_bytes"] = Path(fits_file).stat().st_size
                if retry_id:
                    payload["upload_audit"] = retry_audit
                    payload["retry_of"] = retry_id
                save_run(self.report_root, payload, filename=previous.get("input_filename"))
                try:
                    generate_saved_run_pdf(payload, self.report_root, PROJECT_ROOT / "artifacts" / "reports" / "research_figures" / "toi700d_reference_cutout.png")
                except Exception as pdf_error:
                    payload["pdf_status"] = f"PDF will be generated when requested: {pdf_error}"
                self._send_json_success(payload)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json_error(500, str(e))
            return

        else:
            self.send_error(404, "Endpoint not found")

    def do_POST(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == "/api/save_download":
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return
            try:
                content_length = int(content_length_header)
                body_bytes = self.rfile.read(content_length)
                payload = json.loads(body_bytes.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json_error(400, "Invalid JSON payload.")
                return

            req_url = str(payload.get("url") or "").strip()
            raw_filename = str(payload.get("filename") or "").strip()
            content = payload.get("content")
            encoding = str(payload.get("encoding") or "utf-8").lower()

            file_bytes: Optional[bytes] = None
            resolved_name = Path(raw_filename).name if raw_filename else ""

            try:
                if req_url:
                    parsed_req = urlparse(req_url)
                    req_path = parsed_req.path
                    if req_path.startswith("/artifacts/reports/"):
                        rel_path = req_path[len("/artifacts/reports/"):]
                        report_root = self.report_root
                        report_file = (report_root / rel_path).resolve()
                        if report_file != report_root and report_root not in report_file.parents:
                            self._send_json_error(404, "Artifact file not found.")
                            return
                        if rel_path.startswith("research_figures/") and (EVALUATION_ROOT != PROJECT_ROOT or not report_file.is_file()):
                            canonical_fig_root = (EVALUATION_ROOT / "artifacts" / "reports" / "research_figures").resolve()
                            fallback_file = (EVALUATION_ROOT / "artifacts" / "reports" / rel_path).resolve()
                            if (fallback_file == canonical_fig_root or canonical_fig_root in fallback_file.parents) and fallback_file.is_file():
                                report_file = fallback_file
                        if not report_file.is_file():
                            self._send_json_error(404, "Artifact file not found.")
                            return
                        file_bytes = report_file.read_bytes()
                        if not resolved_name:
                            resolved_name = report_file.name
                    elif req_path == "/api/report_pdf":
                        qs = parse_qs(parsed_req.query)
                        run_id = qs.get("run_id", [None])[0]
                        candidate_id = qs.get("candidate_id", [None])[0]
                        reference = PROJECT_ROOT / "artifacts" / "reports" / "research_figures" / "toi700d_reference_cutout.png"
                        if run_id:
                            pdf_file = generate_saved_run_pdf(load_run(self.report_root, run_id), self.report_root, reference)
                        elif candidate_id:
                            pdf_file = generate_legacy_report_pdf(self.report_root, candidate_id, reference)
                        else:
                            self._send_json_error(400, "Missing report identifier.")
                            return
                        file_bytes = pdf_file.read_bytes()
                        if not resolved_name:
                            resolved_name = pdf_file.name
                    else:
                        self._send_json_error(400, "Unsupported download URL.")
                        return
                elif content is not None:
                    if encoding == "base64":
                        b64_str = str(content)
                        if "," in b64_str and b64_str.startswith("data:"):
                            b64_str = b64_str.split(",", 1)[1]
                        file_bytes = base64.b64decode(b64_str)
                    else:
                        file_bytes = str(content).encode("utf-8")
                else:
                    self._send_json_error(400, "Missing url or content.")
                    return

                safe_name = Path(resolved_name or "astrovet_download.bin").name
                if not safe_name or safe_name in (".", ".."):
                    safe_name = "astrovet_download.bin"

                downloads_dir = Path.home() / "Downloads" / "ASTROVET"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                dest = downloads_dir / safe_name
                dest.write_bytes(file_bytes)
                self._send_json_success({"status": "ok", "saved_path": str(dest), "filename": safe_name})
            except (ValueError, FileNotFoundError):
                self._send_json_error(404, "Requested file not found.")
            except (OSError, KeyError) as exc:
                self._send_json_error(500, f"Could not save download: {exc}")
            return

        if path in ["/api/upload_and_vet", "/api/upload"]:
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return

            try:
                content_length = int(content_length_header)
            except ValueError:
                self._send_json_error(400, "Invalid Content-Length header.")
                return

            if content_length < 0:
                self._send_json_error(400, "Content-Length must not be negative.")
                return

            if content_length > MAX_UPLOAD_SIZE_BYTES:
                self._send_json_error(413, f"Upload size exceeds {MAX_UPLOAD_SIZE_BYTES // (1024*1024)}MB limit.")
                return

            body_bytes = self.rfile.read(content_length)
            content_type = self.headers.get("Content-Type", "")

            file_bytes: Optional[bytes] = None
            filename = "uploaded_lightcurve.fits"
            candidate_id: Optional[str] = None
            period: Optional[float] = None
            epoch: Optional[float] = None
            duration: Optional[float] = None
            depth: Optional[float] = None
            baseline_mode = os.environ.get("ASTROVET_BASELINE_MODE", "catalog")
            job_id: Optional[str] = None
            numeric_fields = {}

            if "multipart/form-data" in content_type:
                # Parse standard multipart/form-data using standard library email parser
                header_lines = f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
                msg = email.message_from_bytes(header_lines + body_bytes, policy=email_default_policy)
                if not msg.is_multipart():
                    self._send_json_error(400, "Malformed multipart form-data payload.")
                    return

                for part in msg.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    fn = part.get_filename()
                    payload = part.get_payload(decode=True)

                    if name == "file" or fn:
                        file_bytes = payload
                        if fn:
                            filename = fn
                    elif name == "candidate_id" and payload:
                        candidate_id = payload.decode("utf-8", errors="ignore").strip()
                    elif name in {"period", "epoch", "duration", "depth"} and payload:
                        value = payload.decode("utf-8", errors="strict").strip()
                        if value:
                            numeric_fields[name] = value
                    elif name == "baseline_mode" and payload:
                        value = payload.decode("utf-8", errors="ignore").strip().lower()
                        if value in {"catalog", "container"}:
                            baseline_mode = value
                    elif name == "job_id" and payload:
                        job_id = payload.decode("utf-8", errors="ignore").strip() or None
            else:
                # Raw binary upload with query parameters
                file_bytes = body_bytes
                query = parse_qs(parsed_url.query)
                if "filename" in query and query["filename"][0]:
                    filename = query["filename"][0]
                if "candidate_id" in query and query["candidate_id"][0]:
                    candidate_id = query["candidate_id"][0].strip()
                if query.get("baseline_mode") and query["baseline_mode"][0] in {"catalog", "container"}:
                    baseline_mode = query["baseline_mode"][0]
                if query.get("job_id") and query["job_id"][0]:
                    job_id = query["job_id"][0].strip() or None
                for name in ("period", "epoch", "duration", "depth"):
                    if query.get(name) and query[name][0]:
                        numeric_fields[name] = query[name][0]

            try:
                parsed_fields = {key: float(value) for key, value in numeric_fields.items()}
            except (ValueError, TypeError):
                self._send_json_error(400, "period, epoch, duration, and depth must be numeric values.")
                return
            if any(not math.isfinite(value) for value in parsed_fields.values()):
                self._send_json_error(400, "period, epoch, duration, and depth must be finite numeric values.")
                return
            if any(parsed_fields.get(key, 1) <= 0 for key in ("period", "duration", "depth")):
                self._send_json_error(400, "period, duration, and depth must be greater than zero.")
                return
            period, epoch, duration, depth = (parsed_fields.get(key) for key in ("period", "epoch", "duration", "depth"))

            if not file_bytes:
                self._send_json_error(400, "No file content was provided in the upload request.")
                return

            # Validate and store file in ignored uploads directory
            uploads_dir = PROJECT_ROOT / "data" / "uploads"
            try:
                stored_path, sha256_hash = store_uploaded_lightcurve(
                    data=file_bytes,
                    filename=filename,
                    upload_dir=uploads_dir,
                )
            except ValueError as val_err:
                self._send_json_error(400, str(val_err))
                return
            except Exception as e:
                self._send_json_error(500, f"Failed to store uploaded file safely: {e}")
                return

            # Perform comprehensive FITS audit
            try:
                audit_result = audit_lightcurve_fits(stored_path)
            except ValueError as audit_err:
                self._send_json_error(400, f"FITS Validation Failed: {audit_err}")
                return
            except Exception as e:
                self._send_json_error(500, f"FITS Light Curve Audit Error: {e}")
                return

            # Auto-resolve candidate_id if user left it blank
            if not candidate_id:
                meta = audit_result.get("metadata", {})
                tic_val = meta.get("tic_id")
                sec_val = meta.get("sector") or 1
                if tic_val:
                    candidate_id = f"{tic_val}-1-S{sec_val}"
                else:
                    candidate_id = f"UPLOAD-{sha256_hash[:8]}-1-S23"

            try:
                cand_ident = resolve_candidate_identity(candidate_id=candidate_id)
            except Exception as e:
                self._send_json_error(400, f"Invalid Candidate ID '{candidate_id}': {e}")
                return

            # Execute vetting pipeline
            try:
                payload = self._execute_vetting(
                    candidate_id=cand_ident.candidate_id,
                    fits_file=str(stored_path),
                    period=period,
                    epoch=epoch,
                    duration=duration,
                    depth=depth,
                    baseline_mode=baseline_mode,
                    job_id=job_id,
                )
                payload["upload_audit"] = audit_result
                payload["input_size_bytes"] = len(file_bytes)
                save_run(self.report_root, payload, filename=filename)
                try:
                    generate_saved_run_pdf(payload, self.report_root, PROJECT_ROOT / "artifacts" / "reports" / "research_figures" / "toi700d_reference_cutout.png")
                except Exception as pdf_error:
                    payload["pdf_status"] = f"PDF will be generated when requested: {pdf_error}"
                self._send_json_success(payload)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json_error(500, f"Vetting Pipeline Failure on uploaded file: {e}")
            return

        elif path == "/api/evaluate_dataset":
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return
            try:
                content_length = int(content_length_header)
            except ValueError:
                self._send_json_error(400, "Invalid Content-Length header.")
                return
            if content_length <= 0 or content_length > 60 * 1024 * 1024:
                self._send_json_error(400, "Dataset payload must be between 1 byte and 60 MB.")
                return
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                self._send_json_error(400, "multipart/form-data required.")
                return
            try:
                raw_body = self.rfile.read(content_length)
                header_lines = f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
                msg = email.message_from_bytes(header_lines + raw_body, policy=email_default_policy)
                if not msg.is_multipart():
                    self._send_json_error(400, "Malformed multipart form-data payload.")
                    return
                file_bytes: Optional[bytes] = None
                filename = "uploaded_dataset.csv"
                thresh_str = "0.5"
                for part in msg.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    fn = part.get_filename()
                    payload = part.get_payload(decode=True)
                    if name == "file" or fn:
                        file_bytes = payload
                        if fn:
                            filename = fn
                    elif name == "threshold" and payload:
                        thresh_str = payload.decode("utf-8", errors="ignore").strip() or "0.5"
            except Exception as e:
                self._send_json_error(400, f"Malformed upload: {e}")
                return
            if not file_bytes:
                self._send_json_error(400, "Missing 'file' field with a .csv or .npz dataset.")
                return
            try:
                threshold = float(thresh_str)
            except ValueError:
                self._send_json_error(400, "Enter a numeric threshold between 0.05 and 0.95.")
                return
            try:
                result = evaluate_uploaded_dataset(
                    file_bytes=file_bytes,
                    filename=filename,
                    report_root=self.report_root,
                    project_root=PROJECT_ROOT,
                    threshold=threshold,
                )
                self._send_json_success(result)
            except ValueError as e:
                self._send_json_error(400, str(e))
            except Exception as e:
                self._send_json_error(500, f"Dataset evaluation failed: {e}")
            return

        elif path == "/api/run_live_proof":
            try:
                proof = run_live_reproducibility_proof(PROJECT_ROOT, self.report_root, EVALUATION_ROOT)
                self._send_json_success(proof)
            except Exception as e:
                self._send_json_error(500, f"Live proof failed: {e}")
            return

        elif path == "/api/groq_key":
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return
            try:
                content_length = int(content_length_header)
                if content_length <= 0 or content_length > 4096:
                    self._send_json_error(400, "Invalid payload size.")
                    return
                req_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except Exception:
                self._send_json_error(400, "Invalid JSON payload.")
                return
            api_key = str((req_data or {}).get("api_key", "")).strip()
            if api_key:
                os.environ["GROQ_API_KEY"] = api_key
                self._send_json_success({"configured": True, "status": "GROQ_API_KEY saved in local server memory for this session."})
            else:
                os.environ.pop("GROQ_API_KEY", None)
                self._send_json_success({"configured": False, "status": "Groq API key cleared. Groq explanation is off."})
            return

        elif path == "/api/groq_explain":
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return
            try:
                content_length = int(content_length_header)
                if content_length <= 0 or content_length > 65536:
                    self._send_json_error(400, "Invalid payload size.")
                    return
                req_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except Exception:
                self._send_json_error(400, "Invalid JSON payload.")
                return
            summary_payload = (req_data or {}).get("summary") or (req_data or {}).get("candidate") or {}
            if not isinstance(summary_payload, dict) or not summary_payload:
                self._send_json_error(400, "Candidate summary object is required.")
                return
            explanation, status_msg = generate_groq_explanation(summary_payload)
            self._send_json_success({"groq_explanation": explanation, "groq_explanation_status": status_msg})
            return

        elif path == "/api/chat":
            content_length_header = self.headers.get("Content-Length")
            if not content_length_header:
                self._send_json_error(411, "Content-Length header required.")
                return
            try:
                content_length = int(content_length_header)
            except ValueError:
                self._send_json_error(400, "Invalid Content-Length header.")
                return
            if content_length <= 0 or content_length > 524288:
                self._send_json_error(400, "Chat request payload size must be between 1 and 524288 bytes.")
                return
            try:
                req_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except Exception:
                self._send_json_error(400, "Invalid JSON payload.")
                return
            if not isinstance(req_data, dict):
                self._send_json_error(400, "JSON object payload expected.")
                return
            question = str(req_data.get("question", "")).strip()
            if not question:
                self._send_json_error(400, "Question cannot be empty.")
                return
            context = req_data.get("context") if isinstance(req_data.get("context"), dict) else (
                req_data.get("candidate") if isinstance(req_data.get("candidate"), dict) else None
            )
            history = req_data.get("history") if isinstance(req_data.get("history"), list) else None
            answer, status_msg = answer_groq_project_question(
                question=question,
                context_summary=context,
                history=history,
                mode=req_data.get("mode") if req_data.get("mode") in ("graph_lesson", "table_lesson") else "chat",
            )
            self._send_json_success({"answer": answer, "status": status_msg})
            return

        else:
            self.send_error(404, "Endpoint not found")

    def _execute_vetting(
        self,
        candidate_id: str,
        fits_file: str,
        period: Optional[float] = None,
        epoch: Optional[float] = None,
        duration: Optional[float] = None,
        depth: Optional[float] = None,
        baseline_mode: str = "catalog",
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run complete vetting pipeline strictly with real observed data."""
        # Every request owns its artifacts. Concurrent or repeated candidate runs
        # must not change the report behind an already displayed result link.
        run_directory = self.report_root / uuid4().hex
        artifact_prefix = f"/artifacts/reports/{run_directory.name}"
        if job_id:
            init_live_job(job_id, candidate_id=candidate_id)
        try:
            res = vet_and_generate_report(
                candidate_id=candidate_id,
                output_dir=run_directory,
                fits_file=fits_file,
                period=period,
                epoch=epoch,
                duration=duration,
                depth=depth,
                baseline_mode=baseline_mode,
                search_periods=True,
                synthetic_fixture_ok=False,
                allow_synthetic=False,
                encoder_mode="ssl",
                ssl_checkpoint=resolve_ssl_checkpoint(),
                model_artifact=resolve_fusion_model(),
                dashboard_pair=True,
                on_stage_update=(lambda rec: update_live_job_stage(job_id, rec)) if job_id else None,
            )
            if job_id:
                complete_live_job(job_id, status="done")
        except Exception as exc:
            if job_id:
                complete_live_job(job_id, status="failed", error=str(exc))
            raise
        pred = res["prediction"]
        b_pred = pred.baseline_prediction
        b_mode = b_pred.execution_mode if b_pred else "UNAVAILABLE"
        baseline_status = b_pred.status if b_pred else "NOT_RUN"
        baseline_message = None
        if pred.baseline_score is None:
            raw = (b_pred.raw_output or {}) if b_pred else {}
            container_error = raw.get("container_error")
            if b_pred and b_pred.execution_mode == "CONTAINER_PROCESS":
                container_error = container_error or raw.get("stderr") or raw.get("error")
            if baseline_mode == "container":
                if raw.get("container_notice"):
                    baseline_message = (
                        "Live Docker ExoMiner++ is unavailable on this host and this target is not in the SPOC S1–S67 catalog. "
                        "ASTROVET's independent result is unaffected."
                    )
                elif container_error:
                    error_text = str(container_error)
                    if "out-of-memory" in error_text.lower() or "out of memory" in error_text.lower():
                        baseline_message = "The Docker baseline ran out of memory before returning a score. ASTROVET's independent result is unaffected."
                    elif "timeout" in error_text.lower():
                        baseline_message = "The Docker comparison timed out before returning a score. ASTROVET's independent result is unaffected."
                    else:
                        baseline_message = "The Docker baseline did not return a score. ASTROVET's independent result is unaffected."
                else:
                    baseline_message = "The Docker baseline did not return a score for this candidate. ASTROVET's independent result is unaffected."
            else:
                baseline_message = "This target is not in the official NASA ExoMiner reference catalog (SPOC 2-min S1–S67). ASTROVET's independent result is unaffected."
        is_synthetic = bool(pred.is_synthetic or (b_pred and b_pred.is_synthetic))

        pdiag = pred.physics_diagnostics
        pgram = getattr(pred, "periodogram_diagnostics", None) or pdiag.periodogram_summary or {}

        pixel_image_url = None
        pixel_image_message = "Pixel image has not been loaded."
        candidate = res["candidate"]
        try:
            sector_value = str(candidate.sector_run).strip().upper().removeprefix("S").split("-")[0]
            sector_number = int(sector_value)
            cutout_path = get_tess_cutout(
                tic_id=candidate.tic_id,
                sector=sector_number,
                cache_dir=PROJECT_ROOT / "data" / "pixel_cutouts",
            )
            pixel_path = run_directory / f"{pred.candidate_id}_pixel_view.png"
            pixel_info = render_tess_pixel_preview(
                cutout_path=cutout_path,
                output_path=pixel_path,
                tic_id=candidate.tic_id,
                sector=sector_number,
            )
            pixel_image_url = f"{artifact_prefix}/{pixel_path.name}"
            cadence_label = "quality-clear frames" if pixel_info["used_quality_clear"] else "available frames"
            pixel_image_message = (
                f"TESS pixel view: median of {pixel_info['cadences_used']:,} {cadence_label}, "
                f"{pixel_info['pixel_shape'][1]} × {pixel_info['pixel_shape'][0]} pixels."
            )
        except Exception as exc:
            print(f"[ASTROVET] TESS pixel preview unavailable: {exc}")
            pixel_image_message = "No matching TESS pixel image could be loaded. The light-curve result is still available."

        # Groq is an optional explanation layer. Send only identifier-free
        # review facts and measured diagnostics; scores and triage remain local.
        groq_explanation = None
        if is_synthetic:
            groq_explanation_status = "AI explanation is disabled for synthetic data."
        else:
            physics = pdiag.model_dump()
            bls_info = pgram.get("bls", {})
            tls_info = pgram.get("tls", {})
            top_clues = []
            if isinstance(pred.explanation, dict) and pred.explanation.get("top_contributions"):
                for item in pred.explanation["top_contributions"][:4]:
                    top_clues.append({
                        "feature": str(item.get("feature", "")),
                        "direction": "higher" if float(item.get("logit_contribution", 0.0)) >= 0 else "lower",
                    })
            groq_summary = {
                "review_decision": pred.triage_state.value,
                "score_type": str(pred.score_type),
                "astrovet_score_pct": _safe_round(pred.astrovet_raw_score * 100.0, 1) if pred.astrovet_raw_score is not None else None,
                "calibrated_comparison_pct": _safe_round(pred.calibrated_planet_like_probability * 100.0, 1) if pred.calibrated_planet_like_probability is not None else None,
                "nasa_exominer_pct": _safe_round(pred.baseline_score * 100.0, 1) if pred.baseline_score is not None else None,
                "calibration_available": bool(pred.is_calibrated),
                "uncertainty_level": (
                    "higher" if pred.predictive_uncertainty is not None and pred.predictive_uncertainty >= 0.3
                    else "lower" if pred.predictive_uncertainty is not None
                    else "not available"
                ),
                "ssl_representation_available": bool(pdiag.modality_availability.get("ssl_representation", False)),
                "top_model_clues": top_clues,
                "dip_measurements": {
                    "depth_ppm": _safe_round(physics.get("transit_depth_fitted_ppm"), 2),
                    "duration_hours": _safe_round(physics.get("transit_duration_fitted_hours"), 3),
                    "fit_chi2_reduced": _safe_round(physics.get("fit_chi2_reduced"), 3),
                    "odd_even_diff_ppm": _safe_round(physics.get("odd_even_depth_diff_ppm"), 2),
                    "odd_even_consistent": physics.get("odd_even_consistent"),
                    "secondary_depth_ppm": _safe_round(physics.get("secondary_depth_ppm"), 2),
                    "secondary_eclipse_detected": physics.get("secondary_eclipse_detected"),
                },
                "period_search": {
                    "bls_period_days": _safe_round(bls_info.get("best_period_days"), 4) if bls_info.get("is_available") else None,
                    "bls_snr": _safe_round(bls_info.get("peak_snr"), 2) if bls_info.get("is_available") else None,
                    "tls_period_days": _safe_round(tls_info.get("best_period_days"), 4) if tls_info.get("is_available") else None,
                    "tls_sde": _safe_round(tls_info.get("sde"), 2) if tls_info.get("is_available") else None,
                    "period_searches_agree": pgram.get("period_agreement"),
                },
                "pixel_preview_available": pixel_image_url is not None,
                "review_flags": [str(reason)[:120] for reason in (pred.reason_codes or [])[:10]],
            }
            try:
                groq_explanation, groq_explanation_status = generate_groq_explanation(groq_summary)
            except Exception:
                # Optional AI failures must never fail the science workflow.
                groq_explanation_status = "AI explanation unavailable. ASTROVET's result is unchanged."

        panel_files = {
            "diag_full_series": f"{pred.candidate_id}_panel_1_timeseries.png",
            "diag_folded_transit": f"{pred.candidate_id}_panel_2_folded.png",
            "diag_periodogram": f"{pred.candidate_id}_panel_3_periodogram.png",
            "diag_tls_profile": f"{pred.candidate_id}_panel_4_tls.png",
            "diag_odd_even": f"{pred.candidate_id}_panel_5_odd_even.png",
            "diag_secondary": f"{pred.candidate_id}_panel_6_secondary.png",
        }
        panel_urls = {
            key: f"{artifact_prefix}/{fname}"
            for key, fname in panel_files.items()
            if (run_directory / fname).is_file()
        }

        chart_data = res.get("chart_data", {})
        fit_residuals_url: Optional[str] = None
        cohort_context_url: Optional[str] = None
        try:
            fit_path = run_directory / f"{pred.candidate_id}_fit_residuals.png"
            if generate_fit_residuals_plot(pred.candidate_id, chart_data.get("folded_primary") or {}, fit_path):
                fit_residuals_url = f"{artifact_prefix}/{pred.candidate_id}_fit_residuals.png"
            session_log = self.report_root / "_session_runs.json"
            try:
                existing_runs = json.loads(session_log.read_text(encoding="utf-8")) if session_log.is_file() else []
            except Exception:
                existing_runs = []
            if not isinstance(existing_runs, list):
                existing_runs = []
            existing_runs.append({
                "candidate_id": pred.candidate_id,
                "astrovet_raw_score": pred.astrovet_raw_score,
                "transit_snr": pdiag.transit_snr,
            })
            existing_runs = existing_runs[-25:]
            session_log.write_text(json.dumps(existing_runs), encoding="utf-8")
            coh_path = run_directory / f"{pred.candidate_id}_cohort_context.png"
            if generate_session_cohort_plot(pred.candidate_id, existing_runs, coh_path):
                cohort_context_url = f"{artifact_prefix}/{pred.candidate_id}_cohort_context.png"
        except Exception:
            pass

        return {
            "run_id": run_directory.name,
            "candidate_id": pred.candidate_id,
            "baseline_score": pred.baseline_score,
            "baseline_execution_mode": b_mode,
            "baseline_status": baseline_status,
            "baseline_message": baseline_message,
            "astrovet_raw_score": pred.astrovet_raw_score,
            "score_type": pred.score_type,
            "is_calibrated": pred.is_calibrated,
            "calibration_provenance": pred.calibration_provenance,
            "calibrated_planet_like_probability": pred.calibrated_planet_like_probability,
            "class_or_triage_state": pred.triage_state.value,
            "predictive_uncertainty": pred.predictive_uncertainty,
            "ssl_representation_available": bool(pdiag.modality_availability.get("ssl_representation", False)),
            "score_explanation": pred.explanation,
            "groq_explanation": groq_explanation,
            "groq_explanation_status": groq_explanation_status,
            "is_synthetic": is_synthetic,
            "synthetic_disclaimer": (
                "DEMONSTRATION / SYNTHETIC FIXTURE: Scores are generated from a synthetic test fixture. "
                "They are NOT real flight model predictions and carry NO scientific claims."
                if is_synthetic else "Real observed TESS light-curve product; source and cadence are shown in the ingestion audit."
            ),
            "fits_file_used": str(fits_file),
            "lightcurve_plot_url": f"{artifact_prefix}/{pred.candidate_id}_lightcurve.png",
            "pixel_image_url": pixel_image_url,
            "pixel_image_message": pixel_image_message,
            "plot_url": f"{artifact_prefix}/{pred.candidate_id}_diagnostics.png",
            "panel_urls": panel_urls,
            "fit_residuals_url": fit_residuals_url,
            "cohort_context_url": cohort_context_url,
            "chart_data": chart_data,
            "ephemeris": {
                "period_days": res["candidate"].ephemeris.period_days if res.get("candidate") else None,
                "epoch_bjd_tdb": res["candidate"].ephemeris.epoch_bjd_tdb if res.get("candidate") else None,
                "duration_hours": res["candidate"].ephemeris.duration_hours if res.get("candidate") else None,
                "transit_depth_ppm": res["candidate"].ephemeris.transit_depth_ppm if res.get("candidate") else None,
            },
            "report_url": f"{artifact_prefix}/{pred.candidate_id}_report.md",
            "processing_report_url": f"{artifact_prefix}/{pred.candidate_id}_processing_report.json",
            "processing_report": res.get("processing_report"),
            "diagnostics": pred.physics_diagnostics.model_dump(),
            "periodogram": {
                "bls": pgram.get("bls", {"is_available": False, "reason": "BLS not executed"}),
                "tls": pgram.get("tls", {"is_available": False, "reason": "TLS not executed"}),
                "period_agreement": pgram.get("period_agreement"),
                "period_agreement_diff_percent": pgram.get("period_agreement_diff_percent"),
            },
            "active_reasons": pred.reason_codes,
        }

    def _send_json_error(self, status: int, message: str) -> None:
        data = json.dumps({"error": message}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json_success(self, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_dashboard_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Start local interactive HTTP dashboard."""
    server = ThreadingHTTPServer((host, port), AstrovetDashboardHandler)
    server.daemon_threads = True
    print(f"[ASTROVET Dashboard] Listening at http://{host}:{port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ASTROVET Dashboard Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    args = parser.parse_args()
    run_dashboard_server(host=args.host, port=args.port)
