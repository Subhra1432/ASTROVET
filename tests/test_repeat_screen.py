import numpy as np
import pytest
from astrovet.models.repeat_screen import repeat_screen


def test_repeat_screen():
    good = {"check_event_"+k:v for k,v in dict(count=4, positive_fraction=.75,
            depth_to_local_noise=.5, sap_pdc_depth_ratio=1., depth_scatter=.1,
            odd_even_depth_difference=.2).items()}
    assert repeat_screen(.8,.2,.6,{})[0]
    assert not repeat_screen(.2,.59,.6,good)[0]
    assert repeat_screen(.2,.6,.6,good)[0]
    for k in good:
        assert not repeat_screen(.2,.7,.6,{**good,k:np.nan})[0]
    for k,v in dict(count=1,positive_fraction=.5, depth_scatter=1,
                    odd_even_depth_difference=1.2,sap_pdc_depth_ratio=-.1).items():
        assert not repeat_screen(.2,.7,.6,{**good,"check_event_"+k:v})[0]
    with pytest.raises(ValueError):
        repeat_screen(np.nan,.7,.6,good)

