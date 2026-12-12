import numpy as np
from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve
from scripts.evaluate_injection_recovery import matches_injection, transit_shape
from astrovet.views.periodogram import sample_tls_folded_curve


def test_zero_epoch_is_masked_and_preserves_depth():
    time = np.arange(-2, 2, 2 / 1440)
    flux = 1 - .01 * transit_shape(time, 1, 0, 2)
    result = segment_and_normalize_lightcurve(time, flux, np.full(len(time), .0001),
        ephemeris_period_days=1, ephemeris_epoch_btjd=0, ephemeris_duration_hours=2)
    assert np.allclose(result.trend, 1, atol=1e-10)
    assert np.isclose(np.min(result.flux_detrended), .99, atol=1e-8)


def test_recovery_rejects_similar_period_at_wrong_phase():
    time = np.arange(0, 27, 10 / 1440)
    result = {"is_available": True, "best_period_days": 3.5, "best_t0_btjd": .7, "best_duration_hours": 2}
    assert matches_injection(result, time, 3.5, .7, 2)
    assert not matches_injection(result, time, 3.5, 1.7, 2)
    result["best_period_days"] = 7
    assert not matches_injection(result, time, 3.5, .7, 2)


def test_tls_plot_samples_keep_transit_and_full_orbit():
    phase = np.linspace(0, 1, 12000)
    flux = 1 - .01 * np.exp(-((phase - .5) / .002) ** 2)
    selected_phase, selected_flux = sample_tls_folded_curve(phase, flux, .01)
    assert min(selected_phase) == 0 and max(selected_phase) == 1
    assert min(selected_flux) == min(flux)
    assert abs(selected_phase[np.argmin(selected_flux)] - .5) < .001
    assert sum(abs(np.array(selected_phase) - .5) < .01) > 100
