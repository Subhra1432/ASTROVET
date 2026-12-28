"""Saved dashboard results survive refresh/restart without running inference."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from uuid import uuid4

from astrovet.ui.run_history import list_runs, load_run, save_run
from astrovet.ui.server import AstrovetDashboardHandler


class TestSavedRuns(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.start_server()

    def start_server(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), AstrovetDashboardHandler)
        self.server.report_root = self.root
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def tearDown(self):
        self.stop_server()
        self.temp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as response:
            return json.load(response)

    def payload(self):
        return {
            "run_id": uuid4().hex,
            "candidate_id": "390651552-1-S23",
            "fits_file_used": "data/uploads/stored_original.fits",
            "astrovet_raw_score": 0.7,
            "chart_data": {"time_series": {"time_btjd": [1, 2], "flux_cleaned": [1, 0.99]}},
            "processing_report": {"stages": [{"stage": "audit", "status": "done"}]},
            "diagnostics": {"transit_snr": 12},
        }

    def test_complete_results_survive_restart_and_repeated_candidates(self):
        payloads = [self.payload() for _ in range(8)]
        for payload in payloads:
            save_run(self.root, payload, filename="original.fits")
        self.stop_server()
        self.start_server()
        with patch.object(AstrovetDashboardHandler, "_execute_vetting", side_effect=AssertionError("Must not rerun")):
            summaries = self.get("/api/runs")["runs"]
            self.assertEqual(len(summaries), 8)
            self.assertEqual(summaries[0]["run_id"], payloads[-1]["run_id"])
            self.assertNotIn("chart_data", summaries[0])
            for payload in payloads:
                self.assertEqual(self.get(f'/api/runs?run_id={payload["run_id"]}'), payload)
                self.assertEqual(self.get(payload["saved_result_url"]), payload)

    def test_rapid_saves_stay_ordered_when_the_clock_returns_the_same_time(self):
        with patch("astrovet.ui.run_history.datetime") as clock:
            clock.now.return_value.isoformat.return_value = "2026-10-01T00:00:00+00:00"
            ids = ["a" * 32, "f" * 32, "b" * 32]
            for run_id in ids:
                save_run(self.root, dict(self.payload(), run_id=run_id))
        summaries = list_runs(self.root)
        self.assertEqual([row["run_id"] for row in summaries], ids[::-1])
        self.assertNotIn("_save_order", summaries[0])

    def test_upload_saves_audit_and_original_filename(self):
        payload = self.payload()
        audit = {"sha256": "test-file-digest", "metadata": {"tic_id": 390651552, "sector": 23}}
        with patch("astrovet.ui.server.store_uploaded_lightcurve", return_value=(self.root / "stored.fits", "test-file-digest")), \
             patch("astrovet.ui.server.audit_lightcurve_fits", return_value=audit), \
             patch.object(AstrovetDashboardHandler, "_execute_vetting", return_value=payload):
            request = urllib.request.Request(self.base + "/api/upload_and_vet?filename=original.fits", data=b"test fits bytes", headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(request) as response:
                result = json.load(response)
        saved = load_run(self.root, result["run_id"])
        self.assertEqual(saved, result)
        self.assertEqual(saved["upload_audit"], audit)
        self.assertEqual(saved["input_filename"], "original.fits")
        self.assertEqual(saved["input_size_bytes"], len(b"test fits bytes"))

    def test_reading_saved_run_never_recomputes_tls_from_chart_samples(self):
        for available in (True, False):
            with self.subTest(available=available):
                payload = self.payload()
                payload["panel_urls"] = {"diag_tls_profile": "panel_4_tls.png"}
                payload["periodogram"] = {"tls": {"is_available": available}}
                payload["chart_data"]["periodogram"] = {"tls": {"available": available}}
                save_run(self.root, payload)
                path = self.root / payload["run_id"] / "dashboard_result.json"
                original = path.read_bytes()
                self.assertEqual(self.get(f'/api/runs?run_id={payload["run_id"]}'), payload)
                self.assertEqual(path.read_bytes(), original)

    def test_retry_uses_original_fits_and_saves_separately(self):
        stored = self.root / "data" / "uploads" / "stored.fits"
        stored.parent.mkdir(parents=True)
        stored.write_bytes(b"observed")
        previous = self.payload()
        previous["fits_file_used"] = str(stored)
        previous["upload_audit"] = {"sha256": "original"}
        previous["periodogram"] = {"tls": {"is_available": False, "reason": "fap.csv not found"}}
        previous["chart_data"]["periodogram"] = {"tls": {"available": False, "refresh_attempted": True}}
        save_run(self.root, previous, "original.fits")
        url = f'/api/vet?candidate_id={previous["candidate_id"]}&retry_run_id={previous["run_id"]}'
        with patch("astrovet.ui.server.PROJECT_ROOT", self.root), \
             patch("astrovet.ui.server.audit_lightcurve_fits", return_value={"sha256": "changed"}) as audit, \
             patch.object(AstrovetDashboardHandler, "_execute_vetting", return_value=self.payload()) as vet:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.get(url)
            self.assertEqual(error.exception.code, 400)
            vet.assert_not_called()
            audit.return_value = previous["upload_audit"]
            result = self.get(url)
            self.assertEqual(vet.call_args.kwargs["fits_file"], str(stored))
            self.assertIsNone(vet.call_args.kwargs["period"])
        self.assertEqual(result["retry_of"], previous["run_id"])
        self.assertNotEqual(result["run_id"], previous["run_id"])
        self.assertEqual(result["input_filename"], "original.fits")
        self.assertEqual(load_run(self.root, previous["run_id"]), previous)
        self.assertEqual(load_run(self.root, result["run_id"]), result)

    def test_selected_server_file_run_is_saved(self):
        fits_file = self.root / "observed.fits"
        fits_file.write_bytes(b"observed")
        payload = self.payload()
        payload["fits_file_used"] = str(fits_file)
        with patch("astrovet.ui.server.PROJECT_ROOT", self.root), \
             patch.object(AstrovetDashboardHandler, "_execute_vetting", return_value=payload):
            # The configured data root remains the only allowed server input location.
            with patch.dict("os.environ", {"ASTROVET_DATA_DIR": str(self.root)}):
                from urllib.parse import urlencode
                result = self.get("/api/vet?" + urlencode({"candidate_id": payload["candidate_id"], "fits_file": str(fits_file)}))
        self.assertEqual(load_run(self.root, result["run_id"]), result)
        self.assertEqual(result["input_filename"], "observed.fits")

    def test_invalid_and_missing_run_ids(self):
        for run_id, status in (("../outside", 400), ("z" * 32, 400), (uuid4().hex, 404)):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.get(f"/api/runs?run_id={run_id}")
            self.assertEqual(error.exception.code, status)

    def test_incomplete_and_corrupt_saves_do_not_hide_good_runs(self):
        payload = self.payload()
        save_run(self.root, payload)
        broken = self.root / uuid4().hex
        broken.mkdir()
        (broken / "run_summary.json").write_text("invalid JSON")
        incomplete = self.root / uuid4().hex
        incomplete.mkdir()
        (incomplete / "run_summary.json").write_text(json.dumps({"run_id": incomplete.name}))
        self.assertEqual([run["run_id"] for run in list_runs(self.root)], [payload["run_id"]])

    def test_failed_vetting_does_not_publish_a_saved_run(self):
        with patch("astrovet.ui.server.store_uploaded_lightcurve", return_value=(self.root / "stored.fits", "test")), \
             patch("astrovet.ui.server.audit_lightcurve_fits", return_value={"metadata": {"tic_id": 390651552, "sector": 23}}), \
             patch.object(AstrovetDashboardHandler, "_execute_vetting", side_effect=RuntimeError("pipeline failed")):
            request = urllib.request.Request(self.base + "/api/upload_and_vet?filename=original.fits", data=b"test")
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request)
            self.assertEqual(error.exception.code, 500)
        self.assertEqual(list_runs(self.root), [])
