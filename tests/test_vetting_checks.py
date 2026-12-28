"""Check the physical and timing conventions of the additional vetting features."""

import numpy as np
from astropy.io import fits

from astrovet.models.vetting_checks import additional_dv_features, light_curve_checks


def test_vetting_checks_keep_missing_geometry_distinct():
    features = additional_dv_features({
        "tce_depth": 10000, "tce_ror": 0.1, "tce_impact": 0.95,
        "tce_prad": 5, "tce_prad_err": -1,
    })
    assert np.isclose(features["check_fitted_to_area_depth"], 1)
    assert np.isclose(features["check_grazing_margin"], -0.05)
    assert np.isnan(features["check_radius_relative_error"])
    assert np.isnan(features["check_circular_to_catalog_density"])


def test_light_curve_checks_find_repeated_transits_and_secondary(tmp_path):
    time = np.arange(100, 110, 1 / 720)
    epoch, period, duration_days = 101.0, 2.0, 0.10
    phase_days = (time - epoch + period / 2) % period - period / 2
    primary = np.abs(phase_days) < duration_days / 2
    secondary = np.abs(np.abs(phase_days) - period / 2) < duration_days / 2
    corrected = 1000.0 - 20.0 * primary - 5.0 * secondary
    aperture = 2000.0 - 20.0 * primary - 5.0 * secondary
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=time - 1),
        fits.Column(name="PDCSAP_FLUX", format="D", array=corrected),
        fits.Column(name="SAP_FLUX", format="D", array=aperture),
        fits.Column(name="QUALITY", format="J", array=np.zeros(time.size, dtype=int)),
    ])
    table.header["TIMEUNIT"] = "d"
    table.header["BJDREFI"] = 2457001
    table.header["CROWDSAP"] = 0.75
    path = tmp_path / "example.fits"
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    features = light_curve_checks(path, {
        "tce_period": period, "tce_time0bt": epoch, "tce_duration": duration_days * 24,
    })
    assert features["check_fits_crowdsap"] == 0.75
    assert features["check_event_count"] == 5
    assert features["check_event_positive_fraction"] == 1
    assert np.isclose(features["check_event_sap_pdc_depth_ratio"], 0.5)
    assert np.isclose(features["check_event_half_phase_depth_ratio"], 0.25)
    assert np.isclose(features["check_event_odd_even_depth_difference"], 0)
