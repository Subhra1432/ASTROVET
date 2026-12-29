"""Primary archive decision and optional, non-overriding light curve verification."""
import json
import logging
import sqlite3
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd
from astrovet.schemas.prediction import AstrovetPrediction, TriageState

log=logging.getLogger(__name__)


def fresh_event(root,uid,raw):
    """For a new event use its exact DV run, without archived repeat medians."""
    from .archive_v5 import matrix
    identity,run=uid.split('-S')
    tic,number=identity.split('-')
    a,b=int(run.split('-')[0]),int(run.split('-')[-1])
    folders=[root.parents[2]/'ASTROVET_data/raw/mast_tce_single_sector'] if a==b else [
        root/'unseen_multisector/dv',root/'external_v3/dv']
    paths=[f for folder in folders for f in folder.glob(f'*-s{a:04d}-s{b:04d}_dvr-tcestats.csv')]
    if len(paths)!=1:
        return None,'No unique local SPOC table for this run. Check the candidate ID.'
    t=pd.read_csv(paths[0],comment='#',dtype={'tce_sectors':str},low_memory=False)
    t=t[(t.ticid==int(tic))&(t.tce_plnt_num==int(number))].copy()
    if len(t)!=1:
        return None,'No unique SPOC event. Check the candidate ID.'
    sectors=[a] if a==b else [i for i,c in enumerate(str(t.tce_sectors.iloc[0])) if c=='1' and a<=i<=b]
    if raw.sector not in sectors:
        return None,'The uploaded sector does not belong to this event.'
    timing=t[['tce_period','tce_time0bt','tce_duration','tce_depth']].iloc[0].astype(float).tolist()
    if not np.isfinite(timing).all() or min(timing[0],timing[2],timing[3])<=0:
        return None,'Incomplete SPOC event timing.'
    t.index=[uid]
    t['ruwe']=np.nan
    catalog=root/'centroid_comparison/nasa_unlabeled.csv'
    if catalog.exists():
        c=pd.read_csv(catalog,usecols=['TCE ID','Gaia RUWE'])
        match=c.loc[c['TCE ID']==uid,'Gaia RUWE']
        if len(match)==1:t['ruwe']=float(match.iloc[0])
    return (matrix(t),timing,sectors),None


def lookup(root,uid,raw,manual):
    if raw.pipeline_origin!='TESS_SPOC' or abs((raw.cadence_seconds or 0)-120)>5:
        return None,'V5 requires a two-minute SPOC light curve.'
    if any(v is not None for v in manual):
        return None,'Custom transit measurements use the light-curve model.'
    if str(raw.tic_id)!=uid.split('-')[0]:
        return None,'The star ID differs from the requested event.'
    source=root/'archive_screen_v5/events.sqlite'
    if not source.is_file():
        return None,'The V5 event index is unavailable.'
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as db:
        record=db.execute('SELECT sectors,timing,features FROM events WHERE uid=?',(uid,)).fetchone()
        if not record:
            return fresh_event(root,uid,raw)
        names=json.loads(db.execute('SELECT names FROM schema_names').fetchone()[0])
    sectors,timing=map(json.loads,record[:2])
    if raw.sector not in sectors:
        return None,'The uploaded sector does not belong to this event.'
    if not np.isfinite(timing).all() or min(timing[0],timing[2],timing[3])<=0:
        return None,'The archive transit measurements are incomplete.'
    x=pd.DataFrame([np.frombuffer(record[2],dtype='<f8')],columns=names,index=[uid])
    return (x,timing,sectors),None


def primary(root,x):
    from catboost import CatBoostClassifier
    folder=root/'archive_screen_v5'
    config=json.loads((folder/'policy.json').read_text())
    scores=[]
    contributions=[]
    for name in config['models']:
        model=CatBoostClassifier().load_model(str(folder/name))
        if model.feature_names_!=list(x):
            raise ValueError('V5 feature schema mismatch')
        scores.append(model.predict_proba(x)[0,1])
        try:
            from catboost import Pool
            values = model.get_feature_importance(Pool(x), type="ShapValues")[0]
            if np.isfinite(values).all():
                contributions.append(values[:-1])
        except Exception as exc:
            log.warning("V5 attribution unavailable: %s", exc)
    score=float(np.mean(scores))
    if not 0<=score<=1:raise ValueError('Invalid V5 score')
    decision = dict(score=score,threshold=config['threshold'],selected=score>=config['threshold'])
    if len(contributions) == len(scores):
        effects = np.mean(contributions, axis=0)
        decision["effects"] = [
            {"feature": x.columns[i], "contribution": float(effects[i])}
            for i in np.argsort(-np.abs(effects))[:8]
        ]
    return decision


def verify(root,event,decision,path,raw):
    x,timing,sectors=event
    folder=root/'raw_feedback_v7/round_2'
    try:
        from .raw_feedback import view, score_views
        policy=json.loads((folder/'policy.json').read_text())
        if decision['score']<policy['gate']:
            return dict(status='skipped',message='V5 score is below the V7 screening cutoff.')
        if raw.sector!=min(sectors):
            return dict(status='unavailable',message=f'Verification requires the first contributing sector, S{min(sectors)}.')
        profile=view(path,raw.tic_id,raw.sector,*timing[:3],retry=policy['retry'])
        score=float(score_views(folder,x,profile[None,:])[0])
        if not 0<=score<=1:raise ValueError('Invalid V7 score')
        selected=score>=policy['threshold']
        agree=selected==decision['selected']
        return dict(status='agrees' if agree else 'disagrees',score=score,selected=selected,
                    threshold=policy['threshold'],
                    profile=[float(v) if np.isfinite(v) else None for v in profile[:200]],
                    message='Agrees with V5.' if agree else 'Disagrees with V5. Review the transit before acting.')
    except Exception as exc:
        log.warning('V7 verification unavailable: %s',exc)
        msg='Too few usable transit measurements.' if 'Insufficient in-transit' in str(exc) else 'V7 could not verify this light curve.'
        return dict(status='unavailable',message=msg)


def prediction(uid,tic,decision,check,baseline,diagnostics,run_id):
    selected=decision['selected']
    verdict='Planet-like' if selected else 'False-positive-like'
    summary=f"{verdict} according to V5. {check['message']}"
    note=(f"V5 ranks the archived SPOC event {uid} at {decision['score']*100:.2f}/100 "
          f"with a cutoff of {decision['threshold']*100:.2f}. ")
    if 'score' in check:
        note+=f"V7 Feedback scored the light curve {check['score']*100:.2f}/100 with a cutoff of {check['threshold']*100:.2f}. "
    note+=check['message']+' V7 is advisory. Neither score confirms a planet.'
    return AstrovetPrediction(candidate_id=uid,tic_id=tic,baseline_prediction=baseline,
        baseline_score=baseline.score if baseline else None,
        astrovet_raw_score=decision['score'],score_type='archive_v5',model_version='V5',
        triage_state=TriageState.PLANET_LIKE if selected else TriageState.FALSE_POSITIVE_LIKE,
        predictive_uncertainty=None,physics_diagnostics=diagnostics,run_id=run_id,
        reason_codes=['V7_DISAGREEMENT'] if check['status']=='disagrees' else [],
        explanation=dict(basis='V5 archive diagnostics',summary=summary,note=note,
                         primary=decision,verification=check,key_clues=[note]))



def cached_lightcurve(project, uid):
    """Look up real cached observations only inside local project data directories."""
    root = project / 'artifacts/reports'
    manifest = root / 'raw_feedback_v7/paths.json'
    if not manifest.is_file():
        return None
    try:
        entry = json.loads(manifest.read_text()).get(uid)
        if not entry:
            return None
        path = Path(entry['path']).resolve()
        allowed = (root.resolve(), (project.parent/'ASTROVET_data/raw').resolve())
        if (path.name.endswith('-s_lc.fits') and path.is_file()
                and any(path.is_relative_to(base) for base in allowed)):
            return str(path)
    except (OSError, ValueError, TypeError, KeyError):
        log.warning('Unable to read local FITS manifest')
    return None

