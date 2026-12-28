"""Additional evidence from measured transit geometry and individual SPOC events."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrovet.models.dv_vetting import _measurement


EXTRA_DV_COLUMNS = (
    "tce_period", "tce_dor", "tce_sdensity", "tce_impact", "tce_ror", "tce_depth",
    "tce_prad", "tce_prad_err", "tce_depth_err", "tce_duration", "tce_ingress",
    "tcet_depth", "tcet_duration", "tcet_ingress", "tcet_model_chisq", "tcet_model_dof",
    "tce_max_mult_ev", "tce_ws_maxmes", "wst_depth", "wst_robstat", "tce_model_snr",
    "tce_chisq2", "tce_dof2", "boot_mesthresh", "boot_messtd", "tce_ptemp", "tce_eqt",
)


def additional_dv_features(row: Mapping[str, object]) -> dict[str, float]:
    """Compute size, geometry and detection cross-checks from the verified SPOC row."""
    d = {key: _measurement(row, key) for key in EXTRA_DV_COLUMNS}
    def ratio(numerator, denominator):
        return numerator / denominator if denominator > 0 else np.nan

    period = d["tce_period"]
    scaled_distance = d["tce_dor"]
    transit_density = ratio(3 * np.pi * scaled_distance**3, 6.67430e-8 * (period * 86400)**2)
    return {
        "check_circular_to_catalog_density": ratio(transit_density, d["tce_sdensity"]),
        "check_grazing_margin": 1 - d["tce_ror"] - d["tce_impact"],
        "check_fitted_to_area_depth": ratio(d["tce_depth"] / 1e6, d["tce_ror"]**2),
        "check_radius_relative_error": ratio(d["tce_prad_err"], d["tce_prad"]),
        "check_depth_relative_error": ratio(d["tce_depth_err"], d["tce_depth"]),
        "check_trapezoid_to_primary_depth": ratio(d["tcet_depth"], d["tce_depth"]),
        "check_trapezoid_to_primary_duration": ratio(d["tcet_duration"], d["tce_duration"]),
        "check_trapezoid_ingress_fraction": ratio(d["tcet_ingress"], d["tcet_duration"]),
        "check_trapezoid_reduced_chi2": ratio(d["tcet_model_chisq"], d["tcet_model_dof"]),
        "check_secondary_depth_fraction": ratio(d["wst_depth"], d["tce_depth"]),
        "check_secondary_robust_to_mes": ratio(d["wst_robstat"], d["tce_ws_maxmes"]),
        "check_secondary_to_equilibrium_temperature": ratio(d["tce_ptemp"], d["tce_eqt"]),
        "check_detection_over_bootstrap": ratio(d["tce_max_mult_ev"], d["boot_mesthresh"]),
        "check_bootstrap_noise_scale": d["boot_messtd"],
        "check_transit_vs_detection_snr": ratio(d["tce_model_snr"], d["tce_max_mult_ev"]),
        "check_detection_reduced_chi2": ratio(d["tce_chisq2"], d["tce_dof2"]),
    }


APERTURE_KEYS = ("CROWDSAP", "FLFRCSAP", "TESSMAG")
LIGHT_CURVE_NAMES = (
    *(f"check_fits_{key.lower()}" for key in APERTURE_KEYS),
    "check_event_count", "check_event_positive_fraction", "check_event_depth_scatter",
    "check_event_strongest_fraction", "check_event_sap_pdc_depth_ratio",
    "check_event_half_phase_depth_ratio", "check_event_odd_even_depth_difference",
    "check_event_depth_to_local_noise",
)


def light_curve_checks(path: str | Path, row: Mapping[str, object]) -> dict[str, float]:
    """Measure eclipse repeatability and crowding from the original two-minute FITS."""
    result = dict.fromkeys(LIGHT_CURVE_NAMES, np.nan)
    period, epoch, duration = (float(row[key]) for key in ("tce_period", "tce_time0bt", "tce_duration"))
    duration /= 24
    with fits.open(path, memmap=False) as hdus:
        header, table = hdus[1].header, hdus[1].data
        for key in APERTURE_KEYS:
            value = header.get(key, hdus[0].header.get(key))
            if isinstance(value, (int, float)) and np.isfinite(value):
                result[f"check_fits_{key.lower()}"] = value
        if header.get("TIMEUNIT") != "d" or "BJDREFI" not in header:
            raise ValueError("SPOC transit checks require FITS times referenced to BJD in days")
        offset = float(header["BJDREFI"]) - 2457000.0 + float(header.get("BJDREFF", 0.0))
        valid = (table["QUALITY"] == 0) & np.isfinite(table["TIME"]) & np.isfinite(table["PDCSAP_FLUX"])
        time, corrected, aperture = (np.asarray(table[key][valid], dtype=float)
                                      for key in ("TIME", "PDCSAP_FLUX", "SAP_FLUX"))
    if len(time) == 0 or not np.isfinite([period, epoch, duration]).all() or not 0 < duration < period / 4:
        return result
    return event_checks(time + offset, corrected, aperture, row, result)


def event_checks(time, corrected, aperture, row, metadata=None):
    """Evaluate repeatability on aligned BTJD, PDCSAP and SAP arrays."""
    result = dict.fromkeys(LIGHT_CURVE_NAMES, np.nan)
    if metadata:
        result.update(metadata)
    period, epoch, duration = (float(row[key]) for key in ("tce_period", "tce_time0bt", "tce_duration"))
    duration /= 24
    if len(time) == 0 or not np.isfinite([period, epoch, duration]).all() or not 0 < duration < period / 4:
        return result
    order = np.argsort(time)
    time, corrected, aperture = time[order], corrected[order], aperture[order]

    def event_depths(phase, include_aperture=False):
        first = int(np.ceil((time[0] - epoch) / period - phase))
        last = int(np.floor((time[-1] - epoch) / period - phase))
        depths, sap_depths, noise, parity = [], [], [], []
        outer = min(2 * duration, period * 0.24)
        for event in range(first, last + 1):
            center = epoch + (event + phase) * period
            lo, hi = np.searchsorted(time, (center - outer, center + outer))
            offsets = time[lo:hi] - center
            core = np.abs(offsets) <= duration * 0.4
            before = offsets <= -duration * 0.75
            after = offsets >= duration * 0.75
            if min(core.sum(), before.sum(), after.sum()) < 3:
                continue
            segment = corrected[lo:hi]
            baseline = (np.median(segment[before]) + np.median(segment[after])) / 2
            if baseline <= 0:
                continue
            depths.append(1 - np.median(segment[core]) / baseline)
            scatter = sum(np.median(np.abs(side - np.median(side))) for side in (segment[before], segment[after]))
            noise.append(1.4826 * scatter / (2 * baseline))
            parity.append(event % 2)
            if include_aperture:
                sap = aperture[lo:hi]
                if np.isfinite(sap[core | before | after]).all():
                    sap_baseline = (np.median(sap[before]) + np.median(sap[after])) / 2
                    if sap_baseline > 0:
                        sap_depths.append(1 - np.median(sap[core]) / sap_baseline)
        return np.asarray(depths), sap_depths, noise, np.asarray(parity)

    depths, sap_depths, noise, parity = event_depths(0, include_aperture=True)
    result["check_event_count"] = len(depths)
    if not len(depths):
        return result
    median = np.median(depths)
    amplitude = abs(median)
    total = np.sum(np.abs(depths))
    result["check_event_positive_fraction"] = np.mean(depths > 0)
    if total > 0:
        result["check_event_strongest_fraction"] = np.max(np.abs(depths)) / total
    local_noise = np.median(noise)
    if local_noise > 0:
        result["check_event_depth_to_local_noise"] = median / local_noise
    if amplitude > 0:
        result["check_event_depth_scatter"] = np.median(np.abs(depths - median)) / amplitude
        if sap_depths:
            result["check_event_sap_pdc_depth_ratio"] = np.median(sap_depths) / median
        secondary, _, _, _ = event_depths(0.5)
        if len(secondary):
            result["check_event_half_phase_depth_ratio"] = np.median(secondary) / amplitude
        if np.any(parity == 0) and np.any(parity == 1):
            result["check_event_odd_even_depth_difference"] = abs(
                np.median(depths[parity == 0]) - np.median(depths[parity == 1])
            ) / amplitude
    return result

