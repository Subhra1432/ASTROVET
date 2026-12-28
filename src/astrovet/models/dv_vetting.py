"""Allowlisted SPOC diagnostics for physics-informed candidate vetting."""

from collections.abc import Mapping
from math import isfinite, nan

import numpy as np


# Only pipeline measurements computed before TOI disposition. IDs, catalog
# dispositions, catalog scores, and human vetting fields must stay out.
DV_FIELDS = {
    "eclipse": {
        "dv_odd_even_depth_stat": "tce_bin_oedp_stat",
        "dv_short_period_binary_stat": "tce_bin_spc_stat",
        "dv_long_period_binary_stat": "tce_bin_lpc_stat",
        "dv_secondary_mes": "tce_ws_maxmes",
        "dv_secondary_mes_scatter": "tce_ws_mesmad",
        "dv_secondary_mes_separation": "tce_ws_maxmesd",
        "dv_brightening_mes": "tce_ws_minmes",
        "dv_brightening_mes_separation": "tce_ws_minmesd",
        "dv_secondary_albedo_stat": "tce_albedo_stat",
        "dv_secondary_temperature_stat": "tce_ptemp_stat",
    },
    "shape": {
        "dv_period_days": "tce_period",
        "dv_duration_hours": "tce_duration",
        "dv_depth_ppm": "tce_depth",
        "dv_radius_earth": "tce_prad",
        "dv_radius_ratio": "tce_ror",
        "dv_scaled_separation": "tce_dor",
        "dv_impact_parameter": "tce_impact",
        "dv_ingress_hours": "tce_ingress",
        "dv_stellar_radius_solar": "tce_sradius",
        "dv_stellar_density": "tce_sdensity",
        "dv_stellar_temperature": "tce_steff",
        "dv_stellar_surface_gravity": "tce_slogg",
    },
    "robustness": {
        "dv_observed_transits": "tce_num_transits",
        "dv_model_snr": "tce_model_snr",
        "dv_detection_mes": "tce_max_mult_ev",
        "dv_strongest_transit_stat": "tce_max_sngle_ev",
        "dv_robust_detection_stat": "tce_robstat",
        "dv_core_aperture_stat": "tce_cap_stat",
        "dv_halo_aperture_stat": "tce_hap_stat",
    },
}
DV_RATIOS = {
    "eclipse": {
        "dv_secondary_to_detection_mes": ("tce_ws_maxmes", "tce_max_mult_ev"),
        "dv_secondary_to_mes_scatter": ("tce_ws_maxmes", "tce_ws_mesmad"),
    },
    "shape": {
        "dv_ingress_fraction": ("tce_ingress", "tce_duration"),
        "dv_fraction_of_orbit_in_transit": ("tce_duration", "tce_period"),
    },
    "robustness": {
        "dv_reduced_model_chi_square": ("tce_model_chisq", "tce_model_dof"),
        "dv_reduced_gof_chi_square": ("tce_chisqgof", "tce_chisqgofdof"),
        "dv_strongest_to_detection_stat": ("tce_max_sngle_ev", "tce_max_mult_ev"),
        "dv_robust_to_detection_stat": ("tce_robstat", "tce_max_mult_ev"),
        "dv_halo_to_core_aperture_stat": ("tce_hap_stat", "tce_cap_stat"),
    },
}
SIGNED = {
    "tce_ws_maxmes", "tce_ws_maxmesd", "tce_ws_minmes", "tce_ws_minmesd",
    "tce_albedo_stat", "tce_ptemp_stat", "tce_cap_stat", "tce_hap_stat",
    "tce_robstat", "tce_slogg",
}
DV_COLUMNS = tuple(sorted({
    column for fields in DV_FIELDS.values() for column in fields.values()
} | {
    column for ratios in DV_RATIOS.values() for pair in ratios.values() for column in pair
}))


def _measurement(row: Mapping[str, object], column: str) -> float:
    try:
        value = float(row.get(column, nan))
    except (TypeError, ValueError, OverflowError):
        return nan
    if not isfinite(value) or abs(value) > np.finfo(np.float32).max:
        return nan
    if value < 0 and column not in SIGNED:
        return nan
    return value


def vetting_features(row: Mapping[str, object], groups: tuple[str, ...]) -> dict[str, float]:
    """Build the same registered DV features for training and candidate inference."""
    features = {}
    for group in groups:
        for name, column in DV_FIELDS[group].items():
            features[name] = _measurement(row, column)
        for name, (numerator, denominator) in DV_RATIOS[group].items():
            top = _measurement(row, numerator)
            bottom = _measurement(row, denominator)
            if name == "dv_fraction_of_orbit_in_transit":
                bottom *= 24.0
            ratio = top / bottom if bottom > 0 else nan
            features[name] = ratio if abs(ratio) <= np.finfo(np.float32).max else nan
    return features
