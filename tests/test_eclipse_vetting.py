"""Deterministic injections and checks of the follow-up score contract."""

import numpy as np
import pytest

from astrovet.models.eclipse import binary_evidence, eclipse_adjusted_score, eclipse_features


def inject(alternating=False, secondary=None, tidal=0, skip=False):
    t = np.arange(0, 26, 1 / 720)
    cycles = (t - 1) / 2
    number = np.rint(cycles)
    flux = 1 + np.random.default_rng(938).normal(scale=0.00025, size=len(t))
    primary = np.abs(cycles - number) < .025
    flux -= primary * (.01 + .005 * (number % 2) * alternating)
    flux -= tidal * np.cos(4*np.pi*cycles)
    if secondary is not None:
        flux -= .004 * (abs(cycles % 1 - secondary) < .02)
    if skip:
        flux[(t > 2) & (t < 4)] = np.nan
    return eclipse_features(t, flux, 2, 1, 2.4, 10000)


def test_alternation_survives_missing_event():
    evidence = inject(alternating=True, skip=True)
    assert evidence["eb_alternation_snr"] > 10
    # Seven shallow and five deep eclipses remain. The median depth is 0.01.
    assert evidence["eb_alternation_fraction"] == pytest.approx(.005 / .01, abs=.04)
    assert binary_evidence(dict(evidence, dv_odd_even_depth_stat=20))["alternating_depths"]
    assert not binary_evidence(evidence)["alternating_depths"]


@pytest.mark.parametrize("phase", [.5, .34])
def test_secondary_search_across_phases(phase):
    evidence = inject(secondary=phase)
    assert evidence["eb_secondary_phase_distance"] == pytest.approx(abs(phase - .5), abs=.02)
    assert evidence["eb_secondary_fraction"] == pytest.approx(.4, abs=.04)
    assert binary_evidence(evidence)["repeated_secondary"]


def test_modulation_vs_planet_with_noise():
    evidence = inject(tidal=.002)
    assert evidence["eb_ellipsoidal_ppm"] == pytest.approx(2000, abs=60)
    assert binary_evidence(evidence)["tidal_modulation"]
    control = binary_evidence(inject())
    assert not any(control.values())
    assert eclipse_adjusted_score(.8, control) == .8


def test_rv_requires_good_crossmatch_and_evidence():
    source = {"o_RV": 20, "RVamp": 25, "RVgof": 7, "RVchi2": .0001, "separation_arcsec": .15}
    assert binary_evidence({}, source)["variable_velocity"]
    for key, bad in (("RVgof", np.nan), ("o_RV", 3), ("RVchi2", .5), ("RVamp", 2), ("separation_arcsec", 2)):
        assert not binary_evidence({}, {**source, key: bad})["variable_velocity"]
    flags = binary_evidence({}, source)
    single = eclipse_adjusted_score(.8, flags)
    flags["repeated_secondary"] = True
    assert single == eclipse_adjusted_score(.8, flags) < .8
    with pytest.raises(ValueError):
        eclipse_adjusted_score(np.nan, flags)


def test_missing_and_invalid_ephemerides():
    time = np.arange(0., 1., .001)
    with pytest.raises(ValueError):
        eclipse_features(time, time, 0, 0, 1, 1000)
    with pytest.raises(ValueError):
        eclipse_features(time, time*np.nan, 1, 0, 1, 1000)
    checks = eclipse_features(time, 1 + time*0, 4, .5, 1, 1000)
    assert np.isnan(checks["eb_alternation_snr"])
    assert not any(binary_evidence(checks).values())


def test_eclipse_fits_identity_and_quality(tmp_path):
    from astropy.io import fits

    from astrovet.models.eclipse import read_eclipse_features

    t = np.arange(0., 20., 1 / 720)
    flux = np.ones_like(t)
    flux[(t % 2 > .95) & (t % 2 < 1.05)] -= .01
    bad = (t % 2 < .05) | (t % 2 > 1.95)
    flux[bad] -= .005
    primary = fits.PrimaryHDU()
    primary.header.update(TICID=123, SECTOR=2)
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", array=t, format="D"),
        fits.Column(name="PDCSAP_FLUX", array=flux, format="D"),
        fits.Column(name="QUALITY", array=bad.astype(int), format="J"),
    ])
    table.header.update(BJDREFI=2457000, TIMEUNIT="d")
    path = tmp_path / "spoc.fits"
    fits.HDUList([primary, table]).writeto(path)
    row = dict(tce_period=2., tce_time0bt=1., tce_depth=10000, tce_duration=2.4)
    result = read_eclipse_features(path, 123, 2, row)
    assert len(result) == 20
    assert not binary_evidence(result)["repeated_secondary"]
    with pytest.raises(ValueError, match="TIC or sector"):
        read_eclipse_features(path, 456, 2, row)
    with pytest.raises(ValueError, match="single-sector"):
        read_eclipse_features(path, 123, 2, dict(row, sectors="s0002-s0003", ticid=123))


def test_ambiguous_and_missing_gaia_sources_cannot_trigger_warnings():
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astrovet.models.eclipse_gaia import match_gaia

    positions = SkyCoord([1, 2, 3, 4], [0, 0, 0, 0], unit="deg")
    stars = pd.DataFrame({"_q": [1, 2, 2, 3], "RAJ2000": [1., 2., 2.0001, 3.003],
                          "DEJ2000": [0., 0., 0., 0.], "Source": ["a", "b", "c", "d"]})
    matched = match_gaia(positions, stars)
    assert matched.loc[1, "Source"] == "a"
    assert matched.loc[2:, "Source"].isna().all()


def test_eclipse_command_only_uses_matching_gaia_row(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner
    import pandas as pd

    from astrovet.cli import cli
    from astrovet.models import eclipse

    lc = tmp_path / "lc.fits"
    lc.touch()
    dv = tmp_path / "dv.csv"
    pd.DataFrame([dict(ticid=101, tce_plnt_num=1, sectors="s0002", tce_period=2.,
                       tce_duration=2., tce_time0bt=1., tce_depth=1000.)]).to_csv(dv, index=False)
    monkeypatch.setattr(eclipse, "read_eclipse_features", lambda *args: {"eb_alternation_snr": np.nan})
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"tess": {"threshold": .5},
                                  "tess_gaia": {"threshold": .5, "buffered_threshold": .1}}))
    cmd = ["eclipse-vet", "--candidate-id", "101-1-S2", "--light-curve", str(lc),
           "--spoc-dv-table", str(dv), "--pixel-score", ".81", "--policy-file", str(policy)]
    table = tmp_path / "rv.csv"
    row = dict(event="101-1-S2", Source="1234", o_RV=20, RVamp=40., RVgof=20., RVchi2=0., separation_arcsec=.1)
    pd.DataFrame([row]).to_csv(table, index=False)
    runner = CliRunner()
    plain = runner.invoke(cli, cmd)
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["passes_threshold"]
    with_gaia = runner.invoke(cli, cmd + ["--gaia-table", str(table)])
    assert with_gaia.exit_code == 0, with_gaia.output
    assert not json.loads(with_gaia.output)["passes_threshold"]
    buffered = runner.invoke(cli, cmd + ["--gaia-table", str(table), "--recall-buffer"])
    assert json.loads(buffered.output)["passes_threshold"]
    pd.DataFrame([{**row, "event": "101-2-S2"}]).to_csv(table, index=False)
    assert runner.invoke(cli, cmd + ["--gaia-table", str(table)]).exit_code != 0
