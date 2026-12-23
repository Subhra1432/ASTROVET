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


def main() -> None:
    parser = argparse.ArgumentParser(description="ASTROVET Windows desktop app")
    parser.add_argument("--smoke-test", action="store_true", help="Start the server and check its home page without opening a window")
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
            # TLS imports several backend modules dynamically. Import them in
            # the packaged smoke test so a Windows build cannot silently ship
            # without the phase-folding engine.
            from transitleastsquares import transitleastsquares as _tls
            from transitleastsquares.backends import fused as _tls_fused
            from transitleastsquares import core_fused as _tls_core
            if not (_tls and _tls_fused and _tls_core):
                raise RuntimeError("Transit Least Squares backend is unavailable")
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
    main()
