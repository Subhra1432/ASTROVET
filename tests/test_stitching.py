"""Regression checks for cross-sector TESS photometry."""
import numpy as np
import pytest
from astropy.io import fits

from astrovet.lightcurves.stitching import stitch_spoc
from astrovet.models.vetting_checks import light_curve_checks

DV = {"ticid": 432, "tce_period": 2., "tce_time0bt": 1500., "tce_duration": 2.4}


def make_sector(tmp_path, sector, center, scale, shift=0):
    t = np.arange(-240, 241) / 720
    flux = scale * (1 - .01 * (np.abs(t) <= .05))
    flags = np.zeros(len(t), int)
    flags[0] = 1
    h = fits.PrimaryHDU()
    h.header.update(TICID=432, SECTOR=sector, TESSMAG=10.)
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", array=t+center-shift, format="D"),
        fits.Column(name="QUALITY", array=flags, format="J"),
        fits.Column(name="PDCSAP_FLUX", array=flux, format="D"),
        fits.Column(name="PDCSAP_FLUX_ERR", array=np.full_like(t, scale*.001), format="D"),
        fits.Column(name="SAP_FLUX", array=.95*flux, format="D")])
    table.header.update(TIMEUNIT="d", BJDREFI=2457000+shift, CROWDSAP=.9)
    path = tmp_path/f"s{sector}.fits"
    fits.HDUList([h, table]).writeto(path)
    return path


def test_scale_gap_epoch_and_depth(tmp_path):
    a = make_sector(tmp_path, 1, 1500, 500)
    b = make_sector(tmp_path, 9, 1702, 5000, shift=200)
    curve = stitch_spoc([b, a], 432, DV)
    assert len(curve.time) == 960 and np.all(np.diff(curve.time)>0)
    assert np.max(np.diff(curve.time)) > 201
    assert [s["transit_numbers"] for s in curve.sectors] == [[0], [101]]
    assert np.allclose(curve.error, .001)
    assert np.median(curve.flux) == pytest.approx(1.)
    assert np.min(curve.flux) == pytest.approx(.99)
    checks = curve.checks(DV)
    assert checks["check_event_count"] == 2
    assert checks["check_event_odd_even_depth_difference"] == pytest.approx(0)
    assert checks["check_event_strongest_fraction"] == pytest.approx(.5)


def test_sector_identity_and_single_sector_parity(tmp_path):
    path = make_sector(tmp_path, 1, 1500, 100)
    with pytest.raises(ValueError, match="duplicate"):
        stitch_spoc([path, path], 432, DV)
    with pytest.raises(ValueError, match="TIC"):
        stitch_spoc([path], 77, dict(DV, ticid=77))
    with pytest.raises(ValueError, match="ephemeris"):
        stitch_spoc([path], 432, dict(DV, tce_period=0))
    first = stitch_spoc([path],432,DV).checks(DV)
    old = light_curve_checks(path,DV)
    for key in old:
        np.testing.assert_allclose(first[key],old[key], atol=1e-10,equal_nan=True)

