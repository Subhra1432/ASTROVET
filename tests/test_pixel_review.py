from astrovet.models.pixel_review import route_candidate


def test_lone_displaced_event_goes_to_review():
    p=dict(status="measured",pixel_event_count=1,pixel_offset_pixels=2.0,
           pixel_off_target_significance=3.0)
    assert route_candidate(True,p)=="review"
    assert route_candidate(False,p)=="not_selected"
    for update in (dict(status="unavailable"),dict(pixel_event_count=2),
                   dict(pixel_offset_pixels=1.99),dict(pixel_off_target_significance=2.99),
                   dict(pixel_offset_pixels=float("nan"))):
        assert route_candidate(True,{**p,**update})=="selected"
    assert route_candidate(True,None)=="selected"

