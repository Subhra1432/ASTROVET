import pytest
from astrovet.models.sector_verification import verify_shortlist


def event(s, target=5., distance=.2, contrast=1.):
    return dict(sector=s,status="measured",pixel_target_snr=target,
                pixel_offset_pixels=distance,pixel_off_target_significance=contrast)


def route(events, count=5, robust=8, star=None, **checks):
    return verify_shortlist(events, dict(check_event_count=count, **checks), robust, star)["verification"]


def test_displaced_peaks_and_missing():
    assert route([event(1),event(2)])=="selected"
    assert route([event(1,2,3,4),event(2,1,2,4)])=="review"
    assert route([dict(sector=1,status="unavailable")])=="review"
    assert route([event(1,-3),event(2,2)])=="review"
    with pytest.raises(ValueError):
        route([event(1),event(1)])


def test_event_quality_and_velocity():
    assert route([event(1)],count=2,robust=8)=="review"
    assert route([event(1)],count=2,robust=12)=="selected"
    assert route([event(1)],count=1,robust=12)=="review"
    assert route([event(1)],check_event_depth_scatter=3,check_event_positive_fraction=.5)=="review"
    assert route([event(1)],star=dict(o_RV=20,RVamp=18,RVgof=8,RVchi2=.001,separation_arcsec=.2))=="review"


def test_two_dip_corroboration():
    from astrovet.models.sector_verification import corroborated_screen
    checks=dict(check_event_count=2,check_event_depth_scatter=.05,check_event_positive_fraction=1)
    dv=dict(tce_bin_oedp_stat=.1,tce_robstat=8,tce_model_snr=12,tce_max_sngle_ev=7,tce_max_mult_ev=9)
    for distance, verdict in [(.5,"selected"),(4,"review")]:
        summary=verify_shortlist([event(1),event(2,distance=distance)],checks,8,None)
        assert corroborated_screen(summary,checks,dv,None)["corroborated"]==verdict
