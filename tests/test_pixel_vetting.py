import numpy as np

from astrovet.models.pixel_vetting import TargetPixels, difference_image_checks, pixel_adjusted_score


def test_pixel_check_localizes_offset_injected_transits():
    time = np.arange(100.0, 108.0, 1 / 720)
    period, epoch, duration = 2.0, 101.0, 0.10
    phase = (time - epoch + period / 2) % period - period / 2
    y, x = np.indices((7, 7))
    baseline = 500.0 + 1000.0 * np.exp(-((x - 3)**2 + (y - 3)**2))
    dip = 30.0 * np.exp(-((x - 5)**2 + (y - 3)**2) / (2 * 0.65**2))
    flux = baseline[None] - (np.abs(phase) < duration * 0.5)[:, None, None] * dip[None]
    observed = TargetPixels(time, np.zeros(len(time)), flux, np.ones_like(flux), (3.0, 3.0))
    evidence = difference_image_checks(observed, period, epoch, duration)
    assert evidence["pixel_event_count"] == 4
    assert evidence["pixel_peak_x"] == 5
    assert evidence["pixel_peak_y"] == 3
    assert evidence["pixel_offset_pixels"] == 2
    assert evidence["pixel_off_target_significance"] > 10
    assert evidence["pixel_repeat_fraction"] == 1


def test_pixel_policy_retains_unavailable_and_penalizes_off_target():
    policy = {"min_events": 2, "min_offset_pixels": 1,
              "min_off_target_significance": 3, "off_target_penalty": 2,
              "on_target_bonus": 0.0, "weak_signal_penalty": 0.0}
    assert pixel_adjusted_score(.82, {"status": "unavailable"}, policy) == .82
    assert pixel_adjusted_score(.82, {"pixel_event_count": 3, "pixel_snr": 12, "pixel_offset_pixels": 2,
                                     "pixel_off_target_significance": 8, "pixel_repeat_fraction": 1}, policy) < .82
