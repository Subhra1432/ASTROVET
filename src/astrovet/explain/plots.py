"""
Diagnostic plot generator for candidate vetting evidence reports.
Includes time series, phase-folded profiles, periodogram spectra, and physical diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt

from astrovet.views.folding import FoldedView
from astrovet.physics.transit_model import ApproximateTransitFitResult


def generate_lightcurve_explainer_plot(
    time: np.ndarray,
    flux: np.ndarray,
    folded_view: Optional[FoldedView],
    fit_res: ApproximateTransitFitResult,
    output_path: str | Path,
) -> Path:
    """Create a compact, plain-language image from processed FITS measurements."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_time, ax_folded) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)

    time = np.asarray(time)
    flux = np.asarray(flux)
    valid_time = np.isfinite(time) & np.isfinite(flux)
    if np.any(valid_time):
        stride = max(1, int(valid_time.sum()) // 3000)
        ax_time.scatter(time[valid_time][::stride], flux[valid_time][::stride], s=5, alpha=0.55, color="#2563a6")
        ax_time.set_title("Star brightness during the observation")
        ax_time.set_xlabel("TESS time (days)")
        ax_time.set_ylabel("Relative brightness")
        ax_time.text(
            0.02, 0.04, "Lower points mean the star looked dimmer.",
            transform=ax_time.transAxes, fontsize=8, color="#334155",
        )
        ax_time.grid(True, alpha=0.2)
    else:
        ax_time.text(0.5, 0.5, "No usable brightness measurements", ha="center", va="center")
        ax_time.set_axis_off()

    if folded_view is None:
        ax_folded.text(0.5, 0.5, "No reliable repeating period was available, so these measurements could not be lined up around a transit.", ha="center", va="center", wrap=True)
        ax_folded.set_title("Repeating transit view unavailable")
        ax_folded.set_axis_off()
    else:
        folded_valid = np.asarray(folded_view.valid_mask, dtype=bool)
        phase = np.asarray(folded_view.phase_in_hours)
        folded_flux = np.asarray(folded_view.flux)
        folded_valid &= np.isfinite(phase) & np.isfinite(folded_flux)
        if np.any(folded_valid):
            ax_folded.scatter(phase[folded_valid], folded_flux[folded_valid], s=9, alpha=0.55, color="#2563a6", label="Measurements")
            if fit_res.is_converged:
                model = np.asarray(fit_res.model_flux)
                model_valid = np.isfinite(phase) & np.isfinite(model)
                order = np.argsort(phase[model_valid])
                ax_folded.plot(phase[model_valid][order], model[model_valid][order], color="#dc2626", linewidth=1.7, label="Approximate dip shape")
            ax_folded.set_title("Measurements lined up around the possible transit")
            ax_folded.set_xlabel("Hours from the possible transit")
            ax_folded.set_ylabel("Change from normal brightness")
            ax_folded.legend(fontsize=8)
            ax_folded.grid(True, alpha=0.2)
        else:
            ax_folded.text(0.5, 0.5, "A repeating transit pattern was not available to plot", ha="center", va="center", wrap=True)
            ax_folded.set_axis_off()

    fig.suptitle("A visual summary of the uploaded TESS light curve", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def generate_candidate_diagnostic_plot(
    candidate_id: str,
    time: np.ndarray,
    flux: np.ndarray,
    primary_zoom: FoldedView,
    fit_res: ApproximateTransitFitResult,
    odd_zoom: FoldedView,
    even_zoom: FoldedView,
    full_orbit: FoldedView,
    output_path: str | Path,
    periodogram_results: Optional[Dict[str, Any]] = None,
    candidate_period: Optional[float] = None,
) -> Path:
    """
    Render publication-quality vetting figure.
    Produces a 6-panel figure when periodogram results are available,
    or a 4-panel figure if periodograms are disabled.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_periodogram = bool(
        periodogram_results and (
            periodogram_results.get("bls", {}).get("is_available") or
            periodogram_results.get("tls", {}).get("is_available")
        )
    )

    if has_periodogram:
        fig, axs = plt.subplots(3, 2, figsize=(15, 13), dpi=150)
    else:
        fig, axs = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    fig.suptitle(f"ASTROVET Vetting Diagnostics — Candidate: {candidate_id}", fontsize=14, fontweight="bold")

    # Panel 1: Full / Segmented Continuous Light Curve
    ax1 = axs[0, 0]
    subsample = max(1, len(time) // 2000)
    ax1.plot(time[::subsample], flux[::subsample], "k.", alpha=0.3, markersize=2, label="Normalized Flux")
    ax1.set_title("Full Observed Time Series (BTJD)")
    ax1.set_xlabel("Time (BJD - 2457000)")
    ax1.set_ylabel("Normalized Flux")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Primary Folded Transit with Diagnostic Model Fit & Residuals
    ax2 = axs[0, 1]
    val = primary_zoom.valid_mask
    if np.any(val):
        ax2.errorbar(
            primary_zoom.phase_in_hours[val],
            primary_zoom.flux[val],
            yerr=primary_zoom.flux_err[val],
            fmt="o", color="royalblue", markersize=3, alpha=0.7, label="Phase Bins"
        )
        if fit_res.is_converged:
            s_idx = np.argsort(primary_zoom.phase_in_hours)
            ax2.plot(
                primary_zoom.phase_in_hours[s_idx],
                fit_res.model_flux[s_idx],
                "r-", linewidth=2, label=f"Fit (Depth={fit_res.fitted_depth_ppm:.0f} ppm)"
            )
    ax2.set_title(f"Folded Primary Transit (SNR={fit_res.transit_snr:.1f}, red. chi2={fit_res.reduced_chi2:.2f})")
    ax2.set_xlabel("Hours from Mid-Transit")
    ax2.set_ylabel("Normalized Flux")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.5)

    if has_periodogram:
        bls = (periodogram_results or {}).get("bls", {})
        tls = (periodogram_results or {}).get("tls", {})

        # Panel 3: BLS & TLS Periodogram Power Spectra
        ax3 = axs[1, 0]
        if bls.get("is_available") and bls.get("period_grid") and bls.get("power_grid"):
            p_grid = np.array(bls["period_grid"])
            p_pow = np.array(bls["power_grid"])
            # Normalize power to [0, 1] for visual overlay
            norm_pow = (p_pow - np.min(p_pow)) / max(1e-6, np.max(p_pow) - np.min(p_pow))
            ax3.plot(p_grid, norm_pow, "g-", alpha=0.6, label=f"BLS (Peak={bls['best_period_days']:.4f}d, SNR={bls.get('peak_snr', 0):.1f})")

        if tls.get("is_available") and tls.get("period_grid") and tls.get("power_grid"):
            p_grid_tls = np.array(tls["period_grid"])
            p_pow_tls = np.array(tls["power_grid"])
            norm_pow_tls = (p_pow_tls - np.min(p_pow_tls)) / max(1e-6, np.max(p_pow_tls) - np.min(p_pow_tls))
            ax3.plot(p_grid_tls, norm_pow_tls, "b-", alpha=0.8, linewidth=1.5, label=f"TLS (Peak={tls['best_period_days']:.4f}d, SDE={tls.get('sde', 0):.1f})")

        if candidate_period and candidate_period > 0:
            ax3.axvline(candidate_period, color="red", linestyle="--", linewidth=1.5, label=f"Catalog P = {candidate_period:.4f}d")

        ax3.set_title("Periodicity Search: BLS & TLS Power Spectra")
        ax3.set_xlabel("Trial Orbital Period (Days)")
        ax3.set_ylabel("Relative Power / SDE")
        ax3.legend(loc="upper right", fontsize=8)
        ax3.grid(True, linestyle="--", alpha=0.5)

        # Panel 4: TLS Phase-Folded Transit Profile & Model
        ax4 = axs[1, 1]
        if tls.get("is_available") and tls.get("folded_phase") and tls.get("folded_y"):
            f_phase = np.array(tls["folded_phase"])
            f_y = np.array(tls["folded_y"])
            # Center phase around 0 [-0.5, 0.5]
            f_phase_centered = f_phase - 0.5
            s_order = np.argsort(f_phase_centered)
            ax4.plot(f_phase_centered[s_order], f_y[s_order], "k.", alpha=0.25, markersize=2, label="Folded Flux")

            if tls.get("model_folded_phase") and tls.get("model_folded_flux"):
                m_phase = np.array(tls["model_folded_phase"])
                m_flux = np.array(tls["model_folded_flux"])
                m_phase_centered = m_phase - 0.5
                m_order = np.argsort(m_phase_centered)
                ax4.plot(m_phase_centered[m_order], m_flux[m_order], "r-", linewidth=2, label=f"TLS Model (Depth={tls.get('best_depth_ppm', 0):.0f} ppm)")

            # Zoom into transit window (-0.1 to 0.1 in phase)
            ax4.set_xlim(-0.1, 0.1)
            ax4.set_title(f"TLS Phase-Folded Transit (SDE={tls.get('sde', 0):.1f}, Odd/Even={tls.get('odd_even_mismatch', 'N/A')})")
            ax4.set_xlabel("Phase relative to T0")
            ax4.set_ylabel("Normalized Flux")
            ax4.legend(loc="lower right", fontsize=8)
            ax4.grid(True, linestyle="--", alpha=0.5)
        else:
            # Fallback if TLS folded curve not available
            ax4.text(0.5, 0.5, "TLS Phase Fold Unavailable", horizontalalignment='center', verticalalignment='center', transform=ax4.transAxes)
            ax4.set_title("TLS Phase-Folded Profile")

        row_offset = 2
    else:
        row_offset = 1

    # Panel (Next row, Col 0): Odd vs Even Transits
    ax_odd = axs[row_offset, 0]
    val_odd = odd_zoom.valid_mask
    val_even = even_zoom.valid_mask
    if np.any(val_odd):
        ax_odd.plot(odd_zoom.phase_in_hours[val_odd], odd_zoom.flux[val_odd], "b.-", label="Odd Transits", alpha=0.7)
    if np.any(val_even):
        ax_odd.plot(even_zoom.phase_in_hours[val_even], even_zoom.flux[val_even], "r.-", label="Even Transits", alpha=0.7)
    ax_odd.set_title("Odd vs Even Transit Comparison (Binary Screen)")
    ax_odd.set_xlabel("Hours from Mid-Transit")
    ax_odd.set_ylabel("Normalized Flux")
    ax_odd.legend(loc="lower right", fontsize=8)
    ax_odd.grid(True, linestyle="--", alpha=0.5)

    # Panel (Next row, Col 1): Secondary Eclipse Phase Window
    ax_sec = axs[row_offset, 1]
    val_orb = full_orbit.valid_mask
    if np.any(val_orb):
        sec_region = val_orb & ((np.abs(full_orbit.phase - 0.5) <= 0.15) | (np.abs(full_orbit.phase + 0.5) <= 0.15))
        if np.any(sec_region):
            # Scatter avoids implying measurements across the omitted central orbit.
            ax_sec.plot(full_orbit.phase[sec_region], full_orbit.flux[sec_region], "go", markersize=3, alpha=0.7, label="Measured phase bins")
            ax_sec.axvline(0.5, color="gray", linestyle=":", label="Phase 0.5")
            ax_sec.axvline(-0.5, color="gray", linestyle=":")
    ax_sec.set_title("Secondary Eclipse Window (Phase 0.5)")
    ax_sec.set_xlabel("Orbital Phase [-0.5, 0.5]")
    ax_sec.set_ylabel("Normalized Flux")
    ax_sec.legend(loc="lower right", fontsize=8)
    ax_sec.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_p, bbox_inches="tight")

    # Also export each panel as an individual PNG so the UI can display one graph per page.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_axes: list[tuple[str, Any]] = [
        (f"{candidate_id}_panel_1_timeseries.png", ax1),
        (f"{candidate_id}_panel_2_folded.png", ax2),
    ]
    if has_periodogram:
        panel_axes.extend([
            (f"{candidate_id}_panel_3_periodogram.png", ax3),
            (f"{candidate_id}_panel_4_tls.png", ax4),
        ])
    panel_axes.extend([
        (f"{candidate_id}_panel_5_odd_even.png", ax_odd),
        (f"{candidate_id}_panel_6_secondary.png", ax_sec),
    ])
    for fname, ax in panel_axes:
        try:
            bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.02, 1.03)
            fig.savefig(out_p.parent / fname, bbox_inches=bbox)
        except Exception:
            pass

    plt.close(fig)
    return out_p


def generate_tls_profile_plot(tls: Dict[str, Any], output_path: str | Path) -> Path:
    """Render the TLS phase profile independently for migrated saved runs."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    phase = np.asarray(tls.get("folded_phase") or [], dtype=float)
    flux = np.asarray(tls.get("folded_y") or [], dtype=float)
    valid = np.isfinite(phase) & np.isfinite(flux)
    if np.any(valid):
        centered = phase[valid] - 0.5
        order = np.argsort(centered)
        ax.plot(centered[order], flux[valid][order], "k.", alpha=0.28, markersize=2, label="Folded Flux")
        model_phase = np.asarray(tls.get("model_folded_phase") or [], dtype=float)
        model_flux = np.asarray(tls.get("model_folded_flux") or [], dtype=float)
        model_valid = np.isfinite(model_phase) & np.isfinite(model_flux)
        if np.any(model_valid):
            model_centered = model_phase[model_valid] - 0.5
            model_order = np.argsort(model_centered)
            ax.plot(model_centered[model_order], model_flux[model_valid][model_order], "r-", linewidth=2,
                    label=f"TLS Model (Depth={tls.get('best_depth_ppm', 0):.0f} ppm)")
        ax.set_xlim(-0.1, 0.1)
        ax.set_xlabel("Phase relative to T0")
        ax.set_ylabel("Normalized Flux")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_title(f"TLS Phase-Folded Transit (SDE={tls.get('sde', 0):.1f}, Odd/Even={tls.get('odd_even_mismatch', 'N/A')})")
    else:
        ax.text(0.5, 0.5, "TLS Phase Fold Unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("TLS Phase-Folded Profile")
    fig.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _finite_list(arr: np.ndarray, decimals: int = 6) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def _downsample_indices(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    return np.linspace(0, n - 1, num=max_points, dtype=int)


def build_diagnostic_chart_data(
    time: np.ndarray,
    flux_cleaned: np.ndarray,
    primary_zoom: FoldedView,
    fit_res: ApproximateTransitFitResult,
    odd_zoom: FoldedView,
    even_zoom: FoldedView,
    full_orbit: FoldedView,
    flux_raw: Optional[np.ndarray] = None,
    periodogram_results: Optional[Dict[str, Any]] = None,
    candidate_period: Optional[float] = None,
    odd_even_diff_ppm: Optional[float] = None,
    secondary_depth_ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """Build bounded, JSON-safe diagnostic chart series for the interactive UI explorer."""
    t_arr = np.asarray(time, dtype=float)
    f_arr = np.asarray(flux_cleaned, dtype=float)
    raw_arr = np.asarray(flux_raw, dtype=float) if flux_raw is not None else None
    valid_ts = np.isfinite(t_arr) & np.isfinite(f_arr)
    if raw_arr is not None and raw_arr.shape == t_arr.shape:
        med = float(np.nanmedian(raw_arr[valid_ts])) if np.any(valid_ts) else 1.0
        if not np.isfinite(med) or abs(med) < 1e-12:
            med = 1.0
        raw_norm = raw_arr / med
    else:
        raw_norm = None

    ts_idx_all = np.flatnonzero(valid_ts)
    ts_sel = ts_idx_all[_downsample_indices(len(ts_idx_all), 1400)] if len(ts_idx_all) > 0 else np.array([], dtype=int)
    ts_payload: Dict[str, Any] = {
        "available": len(ts_sel) > 0,
        "total_points": int(len(ts_idx_all)),
        "displayed_points": int(len(ts_sel)),
        "time_btjd": _finite_list(t_arr[ts_sel], 5) if len(ts_sel) > 0 else [],
        "flux_cleaned": _finite_list(f_arr[ts_sel], 6) if len(ts_sel) > 0 else [],
        "flux_raw": _finite_list(np.where(np.isfinite(raw_norm[ts_sel]), raw_norm[ts_sel], 1.0), 6) if (raw_norm is not None and len(ts_sel) > 0) else [],
    }

    # Primary folded transit + fit + residuals
    pz_mask = np.asarray(primary_zoom.valid_mask, dtype=bool) & np.isfinite(primary_zoom.phase_in_hours) & np.isfinite(primary_zoom.flux)
    pz_phase = np.asarray(primary_zoom.phase_in_hours, dtype=float)[pz_mask]
    pz_flux = np.asarray(primary_zoom.flux, dtype=float)[pz_mask]
    pz_err = np.asarray(primary_zoom.flux_err, dtype=float)[pz_mask] if primary_zoom.flux_err is not None else np.zeros_like(pz_flux)
    pz_order = np.argsort(pz_phase)
    pz_phase = pz_phase[pz_order]
    pz_flux = pz_flux[pz_order]
    pz_err = np.where(np.isfinite(pz_err[pz_order]), pz_err[pz_order], 0.0)
    pz_model: list[float] = []
    pz_resid: list[float] = []
    if fit_res.is_converged and fit_res.model_flux is not None:
        m_arr = np.asarray(fit_res.model_flux, dtype=float)[pz_mask][pz_order]
        if np.all(np.isfinite(m_arr)):
            pz_model = _finite_list(m_arr, 6)
            pz_resid = _finite_list(pz_flux - m_arr, 6)

    folded_payload: Dict[str, Any] = {
        "available": len(pz_phase) > 0,
        "phase_hours": _finite_list(pz_phase, 4),
        "flux": _finite_list(pz_flux, 6),
        "flux_err": _finite_list(pz_err, 6),
        "model_flux": pz_model,
        "residuals": pz_resid,
        "snr": round(float(fit_res.transit_snr), 3) if np.isfinite(fit_res.transit_snr) else None,
        "reduced_chi2": round(float(fit_res.reduced_chi2), 3) if np.isfinite(fit_res.reduced_chi2) else None,
        "fitted_depth_ppm": round(float(fit_res.fitted_depth_ppm), 2) if np.isfinite(fit_res.fitted_depth_ppm) else None,
        "fitted_duration_hours": round(float(fit_res.fitted_duration_hours), 3) if np.isfinite(fit_res.fitted_duration_hours) else None,
    }

    # Periodograms (BLS & TLS)
    bls = (periodogram_results or {}).get("bls", {}) or {}
    tls = (periodogram_results or {}).get("tls", {}) or {}

    def _pack_pgram(src: Dict[str, Any], stat_key: str) -> Dict[str, Any]:
        avail = bool(src.get("is_available") and src.get("period_grid") and src.get("power_grid"))
        if not avail:
            return {"available": False, "period_days": [], "power_raw": [], "power_norm": []}
        pg = np.asarray(src["period_grid"], dtype=float)
        pw = np.asarray(src["power_grid"], dtype=float)
        m = np.isfinite(pg) & np.isfinite(pw)
        pg, pw = pg[m], pw[m]
        idx = _downsample_indices(len(pg), 900)
        pg_s, pw_s = pg[idx], pw[idx]
        p_min, p_max = (float(np.min(pw_s)), float(np.max(pw_s))) if len(pw_s) else (0.0, 1.0)
        denom = max(1e-9, p_max - p_min)
        pw_norm = (pw_s - p_min) / denom
        return {
            "available": len(pg_s) > 0,
            "period_days": _finite_list(pg_s, 5),
            "power_raw": _finite_list(pw_s, 5),
            "power_norm": _finite_list(pw_norm, 5),
            "best_period_days": round(float(src["best_period_days"]), 5) if src.get("best_period_days") is not None else None,
            "stat_value": round(float(src[stat_key]), 3) if src.get(stat_key) is not None else None,
        }

    pgram_payload: Dict[str, Any] = {
        "bls": _pack_pgram(bls, "peak_snr"),
        "tls": _pack_pgram(tls, "sde"),
        "candidate_period_days": round(float(candidate_period), 5) if candidate_period else None,
    }

    # TLS phase-folded profile
    tls_prof_avail = bool(tls.get("is_available") and tls.get("folded_phase") and tls.get("folded_y"))
    tls_prof_payload: Dict[str, Any] = {"available": False}
    if tls_prof_avail:
        fp = np.asarray(tls["folded_phase"], dtype=float) - 0.5
        fy = np.asarray(tls["folded_y"], dtype=float)
        mask = np.isfinite(fp) & np.isfinite(fy) & (np.abs(fp) <= 0.12)
        fp, fy = fp[mask], fy[mask]
        order = np.argsort(fp)
        fp, fy = fp[order], fy[order]
        idx = _downsample_indices(len(fp), 1000)
        mp_list, mf_list = [], []
        if tls.get("model_folded_phase") and tls.get("model_folded_flux"):
            mp = np.asarray(tls["model_folded_phase"], dtype=float) - 0.5
            mf = np.asarray(tls["model_folded_flux"], dtype=float)
            mm = np.isfinite(mp) & np.isfinite(mf) & (np.abs(mp) <= 0.12)
            mp, mf = mp[mm], mf[mm]
            mord = np.argsort(mp)
            midx = _downsample_indices(len(mp), 400)
            mp_list = _finite_list(mp[mord][midx], 5)
            mf_list = _finite_list(mf[mord][midx], 6)
        tls_prof_payload = {
            "available": len(idx) > 0,
            "phase": _finite_list(fp[idx], 5),
            "flux": _finite_list(fy[idx], 6),
            "model_phase": mp_list,
            "model_flux": mf_list,
            "best_depth_ppm": round(float(tls["best_depth_ppm"]), 2) if tls.get("best_depth_ppm") is not None else None,
            "sde": round(float(tls["sde"]), 3) if tls.get("sde") is not None else None,
            "odd_even_mismatch": round(float(tls["odd_even_mismatch"]), 3) if tls.get("odd_even_mismatch") is not None else None,
        }

    # Odd vs Even
    vo = np.asarray(odd_zoom.valid_mask, dtype=bool) & np.isfinite(odd_zoom.phase_in_hours) & np.isfinite(odd_zoom.flux)
    ve = np.asarray(even_zoom.valid_mask, dtype=bool) & np.isfinite(even_zoom.phase_in_hours) & np.isfinite(even_zoom.flux)
    oo = np.argsort(odd_zoom.phase_in_hours[vo])
    eo = np.argsort(even_zoom.phase_in_hours[ve])
    odd_even_payload = {
        "available": bool(np.any(vo) or np.any(ve)),
        "odd_phase_hours": _finite_list(odd_zoom.phase_in_hours[vo][oo], 4) if np.any(vo) else [],
        "odd_flux": _finite_list(odd_zoom.flux[vo][oo], 6) if np.any(vo) else [],
        "even_phase_hours": _finite_list(even_zoom.phase_in_hours[ve][eo], 4) if np.any(ve) else [],
        "even_flux": _finite_list(even_zoom.flux[ve][eo], 6) if np.any(ve) else [],
        "odd_even_diff_ppm": round(float(odd_even_diff_ppm), 2) if odd_even_diff_ppm is not None and np.isfinite(odd_even_diff_ppm) else None,
    }

    # Secondary Eclipse Window
    vorb = np.asarray(full_orbit.valid_mask, dtype=bool) & np.isfinite(full_orbit.phase) & np.isfinite(full_orbit.flux)
    sec_mask = vorb & ((np.abs(full_orbit.phase - 0.5) <= 0.15) | (np.abs(full_orbit.phase + 0.5) <= 0.15))
    sec_order = np.argsort(full_orbit.phase[sec_mask]) if np.any(sec_mask) else np.array([], dtype=int)
    sec_payload = {
        "available": bool(np.any(sec_mask)),
        "phase": _finite_list(full_orbit.phase[sec_mask][sec_order], 5) if np.any(sec_mask) else [],
        "flux": _finite_list(full_orbit.flux[sec_mask][sec_order], 6) if np.any(sec_mask) else [],
        "secondary_depth_ppm": round(float(secondary_depth_ppm), 2) if secondary_depth_ppm is not None and np.isfinite(secondary_depth_ppm) else None,
    }

    return {
        "time_series": ts_payload,
        "folded_primary": folded_payload,
        "periodogram": pgram_payload,
        "tls_profile": tls_prof_payload,
        "odd_even": odd_even_payload,
        "secondary_window": sec_payload,
    }


def generate_fit_residuals_plot(
    candidate_id: str,
    folded_primary: Dict[str, Any],
    output_path: str | Path,
) -> Optional[Path]:
    """Render dynamic 2-panel Transit Fit & Residuals figure for the active input."""
    if not folded_primary.get("available"):
        return None
    phase = np.asarray(folded_primary.get("phase_hours") or [], dtype=float)
    flux = np.asarray(folded_primary.get("flux") or [], dtype=float)
    model = np.asarray(folded_primary.get("model_flux") or [], dtype=float)
    resid = np.asarray(folded_primary.get("residuals") or [], dtype=float)
    if len(phase) == 0 or len(flux) == 0:
        return None

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    has_model = len(model) == len(phase) and len(resid) == len(phase)
    fig, axs = plt.subplots(2 if has_model else 1, 1, figsize=(10, 6.2 if has_model else 4.0), dpi=150, sharex=has_model)
    ax0 = axs[0] if has_model else axs

    ax0.plot(phase, flux, "o", color="#2563eb", markersize=3.5, alpha=0.75, label="Observed Phase Bins")
    if has_model:
        ax0.plot(phase, model, "-", color="#dc2626", linewidth=2, label=f"Transit Fit (Depth={folded_primary.get('fitted_depth_ppm') or 0:.0f} ppm)")
    ax0.set_title(
        f"Transit Fit Diagnostics — {candidate_id} | SNR={folded_primary.get('snr') or 'N/A'}, red. chi2={folded_primary.get('reduced_chi2') or 'N/A'}",
        fontsize=11.5, fontweight="bold",
    )
    ax0.set_ylabel("Normalized Flux")
    ax0.legend(loc="lower right", fontsize=8.5)
    ax0.grid(True, alpha=0.25)

    if has_model:
        ax1 = axs[1]
        ax1.axhline(0.0, color="#64748b", linestyle="--", linewidth=1)
        ax1.plot(phase, resid, "o", color="#059669", markersize=3.2, alpha=0.8, label="Residuals (Observed - Model)")
        ax1.set_xlabel("Hours from Mid-Transit")
        ax1.set_ylabel("Residual Flux")
        ax1.legend(loc="upper right", fontsize=8.5)
        ax1.grid(True, alpha=0.25)
    else:
        ax0.set_xlabel("Hours from Mid-Transit")

    fig.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def generate_session_cohort_plot(
    current_candidate_id: str,
    records: list[Dict[str, Any]],
    output_path: str | Path,
) -> Optional[Path]:
    """Render dynamic comparison of all analyzed candidates in the workspace/session."""
    valid = [r for r in records if r.get("astrovet_raw_score") is not None]
    if not valid:
        return None

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    recent = valid[-12:]
    labels = [str(r["candidate_id"])[:16] for r in recent]
    scores = [float(r["astrovet_raw_score"]) * 100.0 for r in recent]
    snrs = [float(r.get("transit_snr") or 0.0) for r in recent]
    colors = ["#2563eb" if r["candidate_id"] == current_candidate_id else "#94a3b8" for r in recent]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    fig.suptitle(f"Live Analyzed Inputs Summary ({len(recent)} runs; highlighted: {current_candidate_id})", fontsize=12, fontweight="bold")

    x = np.arange(len(recent))
    ax1.bar(x, scores, color=colors)
    ax1.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1, label="Threshold 50%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("ASTROVET Score (/ 100)")
    ax1.set_title("ASTROVET Pattern Score by Input")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2.bar(x, snrs, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("Transit Fit SNR")
    ax2.set_title("Fitted Transit SNR by Input")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p
