"""Photometric checks for unresolved stellar eclipses in SPOC light curves."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter1d

from astrovet.models.pixel_vetting import _btjd, _check_identity


def _scatter(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _primary_checks(cycles, flux, width, noise):
    """Use a local baseline on both sides of each event, preserving eclipse parity."""
    result = dict.fromkeys((
        "eb_alternation_snr", "eb_alternation_fraction", "eb_even_odd_timing_fraction",
        "eb_wing_depth_fraction", "eb_bottom_curvature", "eb_depth_consistency",
    ), np.nan)
    phase = (cycles - np.rint(cycles)) / width
    event_numbers = np.rint(cycles).astype(int)
    events, depths, errors, centers, profiles = [], [], [], [], []
    for event in np.unique(event_numbers):
        lo, hi = np.searchsorted(event_numbers, [event, event + 1])
        x, f = phase[lo:hi], flux[lo:hi]
        left = (x > -1.6) & (x < -0.7)
        right = (x > 0.7) & (x < 1.6)
        middle = np.abs(x) <= 0.35
        if min(left.sum(), right.sum(), middle.sum()) < 4:
            continue
        level = np.interp(x, [np.median(x[left]), np.median(x[right])],
                          [np.median(f[left]), np.median(f[right])])
        deficit = level - f
        scale = max(noise, _scatter(deficit[left | right]))
        events.append(event)
        depths.append(np.median(deficit[middle]))
        errors.append(1.253 * scale * np.sqrt(1 / middle.sum() + 0.25 / left.sum() + 0.25 / right.sum()))
        central = np.abs(x) < 0.55
        centers.append(np.average(x[central], weights=np.maximum(0, deficit[central]) + 1e-12))
        profiles.append((np.abs(x[central]), deficit[central]))
    if len(events) < 2:
        return result
    depths, errors, centers = map(np.asarray, (depths, errors, centers))
    parity = np.asarray(events) % 2 == 0
    depth = np.median(depths)
    if depth > 0:
        result["eb_depth_consistency"] = _scatter(depths) / depth
        x, deficit = (np.concatenate(samples) for samples in zip(*profiles))
        core = x < 0.12
        wing = (x > 0.35) & (x < 0.46)
        shoulder = (x > 0.18) & (x < 0.31)
        if min(core.sum(), wing.sum(), shoulder.sum()) >= 3:
            result["eb_wing_depth_fraction"] = np.median(deficit[wing]) / depth
            result["eb_bottom_curvature"] = (np.median(deficit[core]) - np.median(deficit[shoulder])) / depth
    if min(parity.sum(), (~parity).sum()) >= 2:
        delta = abs(np.median(depths[parity]) - np.median(depths[~parity]))
        variance = sum(max(np.median(errors[m]), _scatter(depths[m]))**2 / m.sum()
                       for m in (parity, ~parity))
        if variance > 0:
            result["eb_alternation_snr"] = delta / np.sqrt(variance)
        if depth > 0:
            result["eb_alternation_fraction"] = delta / depth
        result["eb_even_odd_timing_fraction"] = abs(np.median(centers[parity]) - np.median(centers[~parity]))
    return result


def _orbital_modulation(cycles, flux, width, depth):
    """Fit orbital brightness harmonics outside the primary and half-phase eclipse windows."""
    result = dict.fromkeys((
        "eb_ellipsoidal_ppm", "eb_ellipsoidal_fraction", "eb_ellipsoidal_coherence",
        "eb_orbital_sine_ppm", "eb_orbital_cosine_ppm", "eb_quadrature_ratio",
        "eb_second_harmonic_repeat", "eb_first_harmonic_repeat",
    ), np.nan)
    bin_id = np.floor(cycles * 64).astype(int)
    phase = cycles % 1
    good = (np.minimum(phase, 1 - phase) > 0.75 * width) & (np.abs(phase - 0.5) > 0.65 * width)
    if good.sum() < 80:
        return result
    unique, inverse = np.unique(bin_id[good], return_inverse=True)
    counts = np.bincount(inverse)
    populated = counts >= 2
    x = (unique[populated] + 0.5) / 64
    y = (np.bincount(inverse, weights=flux[good]) / counts)[populated]
    amplitudes = []
    for orbit in np.unique(np.floor(x)):
        mask = np.floor(x) == orbit
        if mask.sum() < 26:
            continue
        angle = 2 * np.pi * (x[mask] - orbit)
        design = np.column_stack((np.ones_like(angle), angle - np.pi, np.sin(angle), np.cos(angle),
                                  -np.cos(2 * angle), np.sin(2 * angle)))
        if np.linalg.cond(design) > 50:
            continue
        coefficients = np.linalg.lstsq(design, y[mask], rcond=None)[0]
        amplitudes.append(coefficients[2:])
    if len(amplitudes) < 2:
        return result
    sine, cosine, ellip, quadrature = np.array(amplitudes).T
    amp = np.median(ellip)
    result["eb_ellipsoidal_ppm"] = amp * 1e6
    if depth > 0:
        result["eb_ellipsoidal_fraction"] = amp / depth
    result["eb_orbital_sine_ppm"] = np.median(sine) * 1e6
    result["eb_orbital_cosine_ppm"] = np.median(cosine) * 1e6
    result["eb_quadrature_ratio"] = amp / (np.median(abs(quadrature)) + 1e-9)
    result["eb_ellipsoidal_coherence"] = np.mean(ellip > np.abs(quadrature))
    for name, real, imag in (("second", ellip, quadrature), ("first", cosine, sine)):
        lengths = np.hypot(real, imag)
        if lengths.sum() > 0:
            result[f"eb_{name}_harmonic_repeat"] = np.hypot(real.sum(), imag.sum()) / lengths.sum()
    return result


def _secondary_search(cycles, flux, width, depth, noise):
    """Search across orbital phase with equal sidebands and compare dips with brightenings."""
    result = dict.fromkeys((
        "eb_secondary_contrast", "eb_secondary_fraction", "eb_secondary_phase_distance",
        "eb_half_phase_contrast", "eb_dip_over_brightening", "eb_secondary_repeat",
    ), np.nan)
    # Use independent cycle rows so a single deviant orbit can be recognized.
    bins = min(2048, max(96, int(np.ceil(10 / width))))
    orbits = np.floor(cycles).astype(int)
    phase = cycles - orbits
    usable = np.minimum(phase, 1 - phase) > 0.68 * width
    if usable.sum() < 50:
        return result
    unique, inverse = np.unique(orbits[usable], return_inverse=True)
    if len(unique) < 2:
        return result
    index = inverse * bins + np.minimum(bins - 1, (phase[usable] * bins).astype(int))
    n = len(unique) * bins
    sums = np.bincount(index, weights=flux[usable], minlength=n).reshape(-1, bins)
    counts = np.bincount(index, minlength=n).reshape(-1, bins).astype(float)
    size = max(3, int(round(0.7 * width * bins)) | 1)
    delta = int(round(width * bins))
    box = uniform_filter1d(sums, size, axis=1, mode="constant") * size
    count = np.rint(uniform_filter1d(counts, size, axis=1, mode="constant") * size)
    avg = np.divide(box, count, out=np.zeros_like(box), where=count > 0)
    valid = count >= 3
    for shift in (-delta, delta):
        valid &= np.roll(count, shift, axis=1) >= 3
    valid[:, :delta + size // 2] = False
    valid[:, -delta - size // 2:] = False
    contrast = (np.roll(avg, delta, axis=1) + np.roll(avg, -delta, axis=1)) / 2 - avg
    coverage = valid.sum(axis=0)
    ok = coverage >= 2
    if ok.sum() < 12:
        return result
    folded = np.sum(contrast * valid, axis=0) / np.maximum(coverage, 1)
    center = np.median(folded[ok])
    peak = np.argmax(np.where(ok, folded, -np.inf))
    value = folded[peak] - center
    floor = noise / np.sqrt(np.maximum(1, np.sum(count * valid, axis=0)))
    scatter = np.maximum(_scatter(folded[ok]), floor)
    result["eb_secondary_phase_distance"] = abs((peak + 0.5) / bins - 0.5)
    if scatter[peak] > 0:
        result["eb_secondary_contrast"] = value / scatter[peak]
        result["eb_dip_over_brightening"] = value / max(scatter[peak], center - folded[ok].min())
    if ok[bins // 2] and scatter[bins // 2] > 0:
        result["eb_half_phase_contrast"] = (folded[bins // 2] - center) / scatter[bins // 2]
    if depth > 0:
        result["eb_secondary_fraction"] = value / depth
    result["eb_secondary_repeat"] = np.mean(contrast[valid[:, peak], peak] > 0.5 * value)
    return result


def eclipse_features(time, flux, period, epoch, duration_hours, depth_ppm):
    """Return dimensionless screening features and amplitudes in parts per million."""
    if (not np.isfinite([period, epoch, duration_hours, depth_ppm]).all()
            or not 0 < duration_hours < 12 * period or depth_ppm < 0):
        raise ValueError("Invalid SPOC ephemeris for eclipse screening")
    time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    if time.shape != flux.shape or time.ndim != 1:
        raise ValueError("Flux and time must be matching one-dimensional arrays")
    valid = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    if valid.sum() < 100:
        raise ValueError("Fewer than 100 valid flux samples for eclipse screening")
    order = np.argsort(time[valid])
    cycles = (time[valid][order] - epoch) / period
    width = duration_hours / (24 * period)
    values = flux[valid][order]
    values = values / np.median(values) - 1
    noise = _scatter(np.diff(values)) / np.sqrt(2)
    depth = depth_ppm / 1e6
    # Clip isolated gross outliers while keeping possible secondary events.
    limit = max(0.001, 3 * depth, 12 * noise, 8 * _scatter(values))
    values = np.clip(values, -limit, limit)
    return {
        **_primary_checks(cycles, values, width, noise),
        **_orbital_modulation(cycles, values, width, depth),
        **_secondary_search(cycles, values, width, depth, noise),
    }


def read_eclipse_features(path: Path, tic: int, sector: int, row):
    if "sectors" in row:
        sectors = {int(value.lower().removeprefix("s")) for value in row["sectors"].split("-")}
        if sectors != {sector} or int(row["ticid"]) != tic:
            raise ValueError("Eclipse screening requires matching single-sector SPOC statistics")
    with fits.open(path, memmap=False) as hdus:
        _check_identity(hdus[0].header, tic, sector)
        table = hdus[1].data
        usable = table["QUALITY"] == 0
        time = _btjd(hdus[1].header, table["TIME"][usable].astype(float))
        flux = table["PDCSAP_FLUX"][usable].astype(float)
    return eclipse_features(time, flux, row["tce_period"], row["tce_time0bt"],
                            row["tce_duration"], row["tce_depth"])


def binary_evidence(measurements, gaia=None):
    """Screen for stellar companions. No TOI classifications or external scores are used.

    The thresholds are conservative engineering choices. These are neither statistical
    confidence levels nor a guarantee that a companion produces the measured transit.
    """
    def value(row, name):
        try:
            number = float(row.get(name, np.nan))
            return number if np.isfinite(number) else np.nan
        except (TypeError, ValueError):
            return np.nan

    def m(name):
        return value(measurements, name)

    def g(name):
        return value(gaia if gaia is not None else {}, name)

    # Seek agreement between the SPOC fit and locally normalized event depths.
    alternating = (m("dv_odd_even_depth_stat") >= 9 and m("eb_alternation_snr") >= 2
                   and m("eb_alternation_fraction") >= 0.10)
    # Large, repeatable twice-per-orbit signal, phased as expected for tidal distortion.
    tidal = (m("eb_ellipsoidal_coherence") >= 0.8 and m("eb_second_harmonic_repeat") >= 0.8
             and m("eb_ellipsoidal_ppm") >= 150 and m("eb_ellipsoidal_fraction") >= 0.1)
    # Demand evidence from multiple cycles and stronger dips than brightenings.
    secondary = (m("eb_secondary_contrast") >= 6 and m("eb_secondary_repeat") >= 0.66
                 and m("eb_secondary_fraction") >= 0.1 and m("eb_dip_over_brightening") >= 1.2)
    # Gaia DR3 multi-epoch velocity variation can identify a stellar companion
    # even if both eclipsing stars are inside the same TESS pixel.
    velocity = (0 <= g("separation_arcsec") <= 1.5 and g("o_RV") >= 10
                and g("RVgof") > 4 and 0 <= g("RVchi2") <= 0.01 and g("RVamp") >= 10)
    return {"alternating_depths": alternating, "tidal_modulation": tidal,
            "repeated_secondary": secondary, "variable_velocity": velocity}


def eclipse_adjusted_score(pixel_score, flags):
    """Apply a single odds discount for the strongest supported check, without stacking."""
    if not 0 <= pixel_score <= 1:
        raise ValueError("Expected a finite pixel-vetted score in [0, 1]")
    if flags["variable_velocity"]:
        factor = 30.0
    elif flags["tidal_modulation"] or flags["repeated_secondary"]:
        factor = 10.0
    elif flags["alternating_depths"]:
        factor = 2.0
    else:
        return float(pixel_score)
    return float(pixel_score / (pixel_score + factor * (1 - pixel_score)))
