"""Printable candidate report assembled from a saved dashboard run."""

from __future__ import annotations

from pathlib import Path
from .review_exports import LOCK, prepare_exports
import re
from textwrap import wrap
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


FIGURES = (
    ("diag_full_series", "Full light curve", "This graph shows the star's measured brightness throughout the observing sector. Time runs left to right; normalized brightness runs bottom to top. Repeated downward dips may be transit signals. Gaps can come from breaks in observation. A dip alone does not identify its cause."),
    ("diag_folded_transit", "Folded transit and model", "Measurements from several possible orbits are lined up around the expected transit time. Blue points are the measurements and the red curve is a fitted transit shape. Compare the dip's depth, width and agreement with the model. A good match supports a repeatable pattern, not a confirmed planet."),
    ("diag_periodogram", "BLS and TLS period searches", "The horizontal axis tests possible periods; tall peaks mark periods that fit repeated dips well. Compare the strongest BLS and TLS peaks and the marked catalog period. Matching peaks support periodicity, but stellar binaries and instrumental effects can also repeat."),
    ("diag_tls_profile", "TLS transit profile", "The data are folded at the period selected by the TLS search. Look for a dip near the central phase and compare its shape with the red model. Scatter and mismatches indicate how uncertain the fit may be."),
    ("diag_odd_even", "Odd and even events", "Alternate dips are compared. Similar depths are consistent with a single repeating event; a clear alternating depth may suggest that two eclipses from a stellar binary have been combined into one period. This check is not decisive by itself."),
    ("diag_secondary", "Secondary eclipse search", "This graph inspects brightness about half an orbit away from the main dip. A second dip can point toward an eclipsing stellar companion. A missing second dip does not prove that the first was caused by a planet."),
)


def _paragraph(fig: Any, text: str, y: float, width: int = 100, size: float = 9.5) -> float:
    for line in wrap(str(text), width=width, break_long_words=True, break_on_hyphens=False):
        fig.text(0.09, y, line, ha="left", va="top", fontsize=size, color="#26364d")
        y -= 0.022
    return y - 0.018


def _page(pdf: PdfPages, title: str, paragraphs: list[str], image: Path | None = None, footer: str = "") -> None:
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    fig.text(0.09, 0.955, "ASTROVET  |  CANDIDATE REVIEW", fontsize=9, weight="bold", color="#007e9f")
    fig.text(0.09, 0.917, title, fontsize=17, weight="bold", color="#15243b")
    fig.add_artist(plt.Line2D([0.09, 0.91], [0.895, 0.895], transform=fig.transFigure, color="#a9c7d5", lw=1))
    y = 0.87
    for paragraph in paragraphs:
        y = _paragraph(fig, paragraph, y)
    if image and image.is_file():
        top = min(y - 0.01, 0.69)
        bottom = 0.18
        if top > bottom:
            ax = fig.add_axes([0.09, bottom, 0.82, top - bottom])
            ax.imshow(mpimg.imread(image))
            ax.axis("off")
    else:
        _paragraph(fig, "Diagram unavailable for this saved run.", min(y - 0.02, 0.55))
    fig.text(0.09, 0.085, footer or "Research triage aid. A model score or image does not confirm a planet.", fontsize=8, color="#536478")
    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def generate_saved_run_pdf(payload: dict[str, Any], report_root: Path, reference_image: Path) -> Path:
    """Generate a PDF next to an immutable saved run, using only its own artifacts."""
    from astrovet.ui.run_history import run_directory

    run_id = str(payload["run_id"])
    run_dir = run_directory(report_root, run_id)
    candidate_id = str(payload.get("candidate_id") or "Candidate")
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", candidate_id)
    output = run_dir / f"{safe_name}_illustrated_report.pdf"
    panels = payload.get("panel_urls") or {}

    def local_image(url: str | None) -> Path | None:
        prefix = f"/artifacts/reports/{run_id}/"
        if not isinstance(url, str) or not url.startswith(prefix):
            return None
        path = (run_dir / url[len(prefix):]).resolve()
        return path if run_dir.resolve() in path.parents and path.is_file() else None

    exports = prepare_exports(payload, report_root)
    s, files = exports["summary"], exports["files"]

    def score(key):
        return "unavailable" if s[key] is None else f"{100*s[key]:.2f}/100"

    def measurement(key, unit=""):
        return "unavailable" if s[key] is None else f"{s[key]:.5g}{unit}"

    label = str(s["decision"] or "Unknown").replace("_", " ").lower()
    overview = [f"{s['primary_model']} decision   /   {label}   /   {score('primary_score')}"]
    if s["primary_model"] == "V5":
        overview.append(f"V5 cutoff {score('primary_cutoff')}    |    V7 Feedback {score('v7_score')}    |    V7 cutoff {score('v7_cutoff')}")
    elif s["followup_score"] is not None:
        overview.append(f"Follow-up score {score('followup_score')} on the selected calibration sample.")
    overview += [
        s["interpretation"],
        f"ExoMiner++   /   {score('exominer_score')}   /   {s['exominer_source'] or 'Source unavailable'}. This independent reference does not determine the ASTROVET decision.",
        f"Period {measurement('period_days',' days')}   |   Fitted depth {measurement('depth_ppm',' ppm')}   |   Duration {measurement('duration_hours',' hours')}   |   Signal to noise {measurement('signal_to_noise')}",
        f"Input file {payload.get('input_filename') or 'unavailable'}. Run {run_id}.",
    ]
    with LOCK, PdfPages(output, metadata={"Title": f"ASTROVET review: {candidate_id}", "Author": "ASTROVET"}) as pdf:
        _page(pdf, f"Candidate {candidate_id}", overview, local_image(payload.get("plot_url")))
        if "tree_shap" in files:
            _page(pdf, "What influenced V5?", [
                f"{candidate_id}   /   V5 score {score('primary_score')}   /   Cutoff {score('primary_cutoff')}",
                "These bars show the strongest average TreeSHAP contributions across three CatBoost classifiers. Values are on the raw model scale. They cannot be added to a percentage or used to prove what caused a dip.",
                "Longer bars indicate larger effects. Features labelled Repeated summarize measurements across detections of the same event.",
            ], local_image(files["tree_shap"]))
        if "profile" in files:
            count = sum(x is not None for x in s["v7_normalized_flux"])
            _page(pdf, "V7 Feedback verification", [
                f"{candidate_id}   /   Verification score {score('v7_score')}   /   Cutoff {score('v7_cutoff')}",
                s["interpretation"],
                f"The earliest contributing sector supplied {count} of 200 brightness bins. Zero marks the expected centre of the transit. The shaded band spans one transit duration. Blank bins have no usable measurements.",
            ], local_image(files["profile"]))
        for key, title, description in FIGURES:
            _page(pdf, title, [description, "Interpretation for this candidate should be checked against the numerical results and warnings in the dashboard. Similar visual patterns can have different physical causes."], local_image(panels.get(key)))
        _page(pdf, "Observed TESS camera cutout", [
            "This image is the median brightness of pixels around the candidate's target star. Brighter pixels contain more light. A cyan outline, when present, marks the extraction aperture used for the source data.",
            "Look for other bright sources near or inside the aperture. Their light can blend with the target and create or dilute an apparent transit. This static image cannot show which star dimmed during the event, and cannot establish a planet's status.",
        ], local_image(payload.get("pixel_image_url")))
        _page(pdf, "Confirmed reference: TOI 700 d", [
            "Reference image: TESS Sector 3 median pixel cutout around TOI 700 (TIC 150428135), the host of confirmed planet TOI 700 d. Compare its field and extraction region with the candidate cutout on the preceding page. The images may use different brightness scales; compare field structure, not pixel colors or raw intensity.",
            "TOI 700 d is listed as confirmed by the NASA Exoplanet Archive. NASA reports independent Spitzer transit observations that strengthened the confirmation. The cutout itself did not confirm the planet. A crowded or uncrowded field is only one part of vetting.",
            "Image data: MAST TESSCut, Sector 3. Confirmation sources: NASA Exoplanet Archive (TOI 700) and NASA's TOI 700 d discovery account.",
            "https://mast.stsci.edu/tesscut/docs/ ; https://exoplanetarchive.ipac.caltech.edu/overview/TOI-700 ; https://www.nasa.gov/universe/nasa-planet-hunter-finds-its-1st-earth-size-habitable-zone-world/",
        ], reference_image if reference_image.is_file() else None, "Reference is for visual context only; it is not a classifier training example or a confirmation test.")
    return output


def generate_legacy_report_pdf(report_root: Path, candidate_id: str, reference_image: Path) -> Path:
    """Give older Markdown-only reports a documented PDF from their retained diagrams."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", candidate_id):
        raise ValueError("Invalid candidate ID.")
    report_root = Path(report_root).resolve()
    markdown = report_root / f"{candidate_id}_report.md"
    if not markdown.is_file():
        raise FileNotFoundError("Candidate report not found.")
    output = report_root / f"{candidate_id}_illustrated_report.pdf"
    if output.is_file() and output.stat().st_mtime >= markdown.stat().st_mtime:
        return output

    text = markdown.read_text(encoding="utf-8")
    summary = []
    in_summary = False
    for line in text.splitlines():
        if line.startswith("## Executive summary"):
            in_summary = True
            continue
        if in_summary and line.startswith("## "):
            break
        if in_summary and line.strip() and not line.startswith((">", "---")):
            summary.append(re.sub(r"[*`]+", "", line).strip())
    if not summary:
        summary = ["This older report predates saved dashboard snapshots. Its original measurements and classification remain in the accompanying Markdown file. The PDF below uses the diagrams retained with that report."]

    lightcurve = report_root / f"{candidate_id}_lightcurve.png"
    sheet = report_root / f"{candidate_id}_diagnostics.png"
    cutout = report_root / f"{candidate_id}_pixel_view.png"
    with PdfPages(output, metadata={"Title": f"ASTROVET review: {candidate_id}", "Author": "ASTROVET"}) as pdf:
        _page(pdf, f"Candidate {candidate_id}", [*summary[:3], "This is a legacy report. Individual graph files and a saved dashboard snapshot may be unavailable; no missing measurements have been reconstructed. The original Markdown file retains its full numerical tables."], sheet if sheet.is_file() else None)
        _page(pdf, "Full observed light curve", [FIGURES[0][2], "Read the horizontal time axis and vertical normalized brightness axis. Multiple repeated dips can support a candidate, while gaps and isolated points need separate review."], lightcurve if lightcurve.is_file() else None)
        _page(pdf, "Combined diagnostic diagrams", [
            "The combined sheet groups six checks. Read each panel's own axes and legend before comparing shapes. The panels may have different time or phase scales.",
            "Folded transit: a central dip is compared with a model. Period search: peaks show trial repeating times. TLS profile: folded points are compared with another transit model. Odd/even: alternate dips are compared. Secondary eclipse: a second dip is sought half an orbit away. None of these panels alone confirms a planet.",
        ], sheet if sheet.is_file() else None)
        if cutout.is_file():
            _page(pdf, "Observed TESS camera cutout", ["A cutout maps the brightness of pixels around the target. Look for nearby sources whose light may enter the measurement aperture. The cutout cannot show a planet or determine which star dimmed during a transit."], cutout)
        _page(pdf, "Confirmed reference: TOI 700 d", [
            "This TESS Sector 3 cutout shows the host field of TOI 700 d, a confirmed planet in the NASA Exoplanet Archive. Compare surrounding sources and aperture context, not raw pixel color. The confirmed status comes from independent transit and follow-up evidence, including Spitzer observations, not this static image.",
            "Sources: https://mast.stsci.edu/tesscut/docs/ ; https://exoplanetarchive.ipac.caltech.edu/overview/TOI-700 ; https://www.nasa.gov/universe/nasa-planet-hunter-finds-its-1st-earth-size-habitable-zone-world/",
        ], reference_image if reference_image.is_file() else None)
    return output
