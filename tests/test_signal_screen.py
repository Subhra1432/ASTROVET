import numpy as np
import pytest

from astrovet.models.signal_screen import combine, signal_features


def test_screen_uses_only_measurements():
    row = {"tce_period": 2, "tce_duration": 3, "tce_period_err": -1}
    a = signal_features(row)
    b = signal_features(dict(row, label="CP", score=.9, ticid=123, selection="abc"))
    assert a.keys() == b.keys()
    np.testing.assert_equal(list(a.values()), list(b.values()))
    assert np.isnan(a["tce_period_err"])
    assert a["dv_fraction_of_orbit_in_transit"] == .0625


def test_screen_blend():
    assert combine(.8, .2, .5) == pytest.approx(.5)
    assert combine(.8, .1, .5) < combine(.8, .3, .5)
    for bad in [np.nan, -.01, 1.01]:
        with pytest.raises(ValueError):
            combine(.5, bad, .5)
        with pytest.raises(ValueError):
            combine(.5, .5, bad)

