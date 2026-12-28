from types import SimpleNamespace
import pytest
from astrovet.models import dashboard_pair as pair
from astrovet.schemas.prediction import PhysicsDiagnostics, TriageState


@pytest.mark.parametrize('selected', [True,False])
def test_secondary_never_changes_primary(selected):
    primary=dict(score=.8 if selected else .2,threshold=.48,selected=selected)
    check=dict(score=.2 if selected else .8,threshold=.64,selected=not selected,
               status='disagrees',message='Review this signal.')
    result=pair.prediction('1-1-S1',1,primary,check,None,PhysicsDiagnostics(),'run')
    assert result.triage_state==(TriageState.PLANET_LIKE if selected else TriageState.FALSE_POSITIVE_LIKE)
    assert result.astrovet_raw_score==primary['score']
    assert result.explanation['verification']==check
    assert 'V7_DISAGREEMENT' in result.reason_codes
    assert not result.is_calibrated and result.predictive_uncertainty is None


def test_unmatched_inputs(tmp_path):
    raw=SimpleNamespace(pipeline_origin='TESS_SPOC',cadence_seconds=120,tic_id=1)
    for uid,manual,reason in [('1-1-S1',[1.2],'Custom'),('2-1-S1',[],'star ID'),('1-1-S1',[],'index')]:
        match,message=pair.lookup(tmp_path,uid,raw,manual)
        assert match is None and reason in message
    raw.pipeline_origin='QLP'
    assert pair.lookup(tmp_path,'1-1-S1',raw,[])[0] is None


def test_v7_policy_and_missing_files(tmp_path):
    raw=SimpleNamespace(sector=3)
    event=(None,[],[1,3])
    assert pair.verify(tmp_path,event,dict(score=.9),None,raw)['status']=='unavailable'
    folder=tmp_path/'raw_feedback_v7/round_2'
    folder.mkdir(parents=True)
    (folder/'policy.json').write_text('{"gate":0.01}')
    assert pair.verify(tmp_path,event,dict(score=.001),None,raw)['status']=='skipped'
    assert 'S1' in pair.verify(tmp_path,event,dict(score=.9),None,raw)['message']



def test_cached_lookup(tmp_path):
    import json
    folder=tmp_path/'artifacts/reports/raw_feedback_v7'
    folder.mkdir(parents=True)
    path=folder/'test-s_lc.fits'
    path.touch()
    (folder/'paths.json').write_text(json.dumps({'1-1-S1':{'path':str(path)}}))
    assert pair.cached_lightcurve(tmp_path,'1-1-S1')==str(path)
    assert pair.cached_lightcurve(tmp_path,'2-1-S1') is None
