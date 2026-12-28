"""Windows desktop entry point for the existing ASTROVET local dashboard."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen


ASSET_DIRS = (
    ("artifacts/models", "artifacts/models"),
    ("data/catalogs", "data/catalogs"),
    ("data/pixel_cutouts", "data/pixel_cutouts"),
    ("artifacts/reports/research_figures", "artifacts/reports/research_figures"),
)


def prepare_data_root() -> Path:
    """Keep installed app data writable and persistent between updates."""
    if not getattr(sys, "frozen", False):
        root = Path(__file__).resolve().parent
    else:
        appdata = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        root = Path(appdata) / "ASTROVET"
        bundle = Path(sys._MEIPASS) / "astrovet_assets"
        # Evaluation results belong to this build. Keep them separate from
        # writable user history, which survives upgrades.
        os.environ["ASTROVET_EVALUATION_ROOT"] = str(bundle)
        os.environ["ASTROVET_BUNDLE_ROOT"] = str(bundle)
        for source_name, target_name in ASSET_DIRS:
            source = bundle / source_name
            if source.is_dir():
                target = root / target_name
                target.mkdir(parents=True, exist_ok=True)
                for item in source.iterdir():
                    if item.is_file() and not (target / item.name).exists():
                        shutil.copy2(item, target / item.name)
    (root / "artifacts" / "reports").mkdir(parents=True, exist_ok=True)
    (root / "data" / "uploads").mkdir(parents=True, exist_ok=True)
    os.environ["ASTROVET_PROJECT_ROOT"] = str(root)
    return root


def check_tls_profile() -> None:
    """Exercise the packaged search, including TLS's runtime tables and metadata."""
    import numpy as np
    from astrovet.views.periodogram import compute_tls_periodogram

    # Use the same large-curve code path as a two-minute TESS observation.
    t = np.arange(100.0, 112.0, 1.0 / 720.0)
    flux = 1.0 + np.random.default_rng(42).normal(0, 0.0003, size=t.size)
    phase_days = (t - 100.25 + 1.25) % 2.5 - 1.25
    flux[np.abs(phase_days) < 1 / 24] -= 0.003
    tls = compute_tls_periodogram(t, flux, min_period_days=1.5, max_period_days=3.5)
    if not tls["is_available"]:
        raise RuntimeError(tls["reason"])
    if abs(tls["best_period_days"] - 2.5) > 0.05:
        raise RuntimeError("TLS did not recover the injected 2.5-day period")
    for x, y in (("folded_phase", "folded_y"), ("model_folded_phase", "model_folded_flux")):
        if not tls[x] or len(tls[x]) != len(tls[y]) or min(tls[y]) >= 0.999:
            raise RuntimeError(f"Missing TLS transit in {y}")


def check_evaluation(url: str) -> None:
    """Verify the actual packaged endpoints without relying on an open candidate."""
    import json

    with urlopen(url + "api/evaluation", timeout=20) as response:
        data = json.load(response)
    runs = {r["id"]: r for model in data["models"] for r in model["runs"]}
    test = runs["frozen_host_bootstrap_v3"]
    if (len(test["metrics"]) != 9 or not test["sample_counts"]["hosts"]
            or not test["threshold_sweep"] or not data["ssl_ablation"]["groups"]
            or not runs["learning_curve_toi"]["learning_curve"]["summary"]
            or not runs["tce_split_eval"]["test_evaluation"]["ranking"]
            or not data["robustness"]["injection_recovery"]["by_duration"]):
        raise RuntimeError("Incomplete model test demo")
    for chart in ("frozen_metrics_ci", "threshold_tradeoff", "learning_curve",
                  "injection_depth", "injection_period_duration"):
        with urlopen(url + "api/live_eval_chart?type=" + chart, timeout=30) as response:
            if not response.read(8).startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError(f"Missing chart: {chart}")


def check_model_pair():
    """Exercise frozen CatBoost and SSL inference without uploading user data."""
    from types import SimpleNamespace
    import numpy as np
    from astrovet.models.dashboard_pair import lookup, primary
    from astrovet.models.raw_feedback import score_views
    root = Path(os.environ.get("ASTROVET_BUNDLE_ROOT", os.environ["ASTROVET_PROJECT_ROOT"])) / "artifacts/reports"
    raw = SimpleNamespace(tic_id=38846515, sector=1, cadence_seconds=120, pipeline_origin="TESS_SPOC")
    event, reason = lookup(root, "38846515-1-S1-2", raw, [])
    if event is None:
        raise RuntimeError(reason)
    if abs(primary(root, event[0])["score"] - .9526) > .001:
        raise RuntimeError("Unexpected V5 decision")
    profile = np.ones((1, 205))
    profile[:, 88:112] -= .002
    score = score_views(root / "raw_feedback_v7/round_2", event[0], profile)[0]
    if not 0 <= score <= 1:
        raise RuntimeError("Invalid V7 score")


def main() -> None:
    parser = argparse.ArgumentParser(description="ASTROVET Windows desktop app")
    parser.add_argument("--smoke-test", action="store_true", help="Check the dashboard and run a TLS transit search without opening a window")
    args = parser.parse_args()
    prepare_data_root()

    from astrovet.ui.server import AstrovetDashboardHandler

    server = ThreadingHTTPServer(("127.0.0.1", 0), AstrovetDashboardHandler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/"
    try:
        if args.smoke_test:
            with urlopen(url, timeout=15) as response:
                if response.status != 200 or b"ASTROVET" not in response.read():
                    raise RuntimeError("Dashboard did not return its home page")
            with urlopen(url + "favicon.ico", timeout=15) as response:
                if response.status != 200 or response.headers.get_content_type() != "image/x-icon":
                    raise RuntimeError("Dashboard did not return its favicon")
            check_model_pair()
            check_evaluation(url)
            check_tls_profile()
            print(f"Desktop server check passed: {url}")
            return
        import webview

        webview.create_window("ASTROVET", url, width=1280, height=800, min_size=(900, 600))
        webview.start(gui="edgechromium", storage_path=str(Path(os.environ["ASTROVET_PROJECT_ROOT"]) / "webview"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    if "--smoke-test" in sys.argv and getattr(sys, "frozen", False):
        # Windowed PyInstaller apps have no console. Avoid blocking the build
        # with a traceback dialog, and give the build script the real failure.
        import traceback
        try:
            main()
        except Exception:
            Path(sys.executable).with_name("smoke-error.log").write_text(traceback.format_exc(), encoding="utf-8")
            sys.exit(1)
    else:
        main()
