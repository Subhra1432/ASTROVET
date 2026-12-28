"""Regression coverage for the SPOC measurements added to CatBoost."""

import math

from astrovet.models.dv_vetting import vetting_features


def test_vetting_features_use_physical_units_and_keep_signed_statistics():
    row = {
        "tce_bin_oedp_stat": -1.0,
        "tce_ws_minmes": -2.2,
        "tce_ws_mesmad": 0.0,
        "tce_ws_maxmes": 7.0,
        "tce_duration": 3.0,
        "tce_period": 2.0,
        "tce_max_mult_ev": 14.0,
        "tce_cap_stat": 5.0,
        "tce_hap_stat": -1.0,
    }
    features = vetting_features(row, ("eclipse", "shape", "robustness"))
    assert math.isnan(features["dv_odd_even_depth_stat"])
    assert math.isnan(features["dv_secondary_to_mes_scatter"])
    assert features["dv_brightening_mes"] == -2.2
    assert features["dv_secondary_to_detection_mes"] == 0.5
    assert features["dv_fraction_of_orbit_in_transit"] == 0.0625
    assert features["dv_halo_to_core_aperture_stat"] == -0.2


def test_vetting_features_exclude_catalog_scores_and_dispositions():
    row = {"tce_prad": 4.0, "toi": 999, "score": 0.999, "disposition": "CP"}
    features = vetting_features(row, ("shape",))
    observed = {name: value for name, value in features.items() if math.isfinite(value)}
    assert observed == {"dv_radius_earth": 4.0}
