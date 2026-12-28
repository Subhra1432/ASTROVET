"""Batch inference for matched SPOC DV events with Gaia RUWE."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .archive_screen import features


def matrix(d):
    if not d.index.is_unique or d.ticid.isna().any() or not d.tce_period.gt(0).all():
        raise ValueError("Need unique event indices, host identifiers and valid periods")
    x = features(d)
    added = {}
    def ratio(a,b):
        return a / b.where(b>0)
    added['gaia_ruwe'] = d.ruwe.where(d.ruwe>0)
    for a,b in [('tce_model_chisq','tce_model_dof'),('tcet_model_chisq','tcet_model_dof'),
                ('tce_chisq2','tce_dof2'),('tce_chisqgof','tce_chisqgofdof')]:
        added[a+'_reduced'] = ratio(d[a],d[b])
    for a in ('duration','depth','period','time0bt'):
        u,v = 'tce_'+a,'tcet_'+a
        err=d[u+'_err'].where(d[u+'_err']>=0)
        err2=d[v+'_err'].where(d[v+'_err']>=0)
        added[a+'_disagreement'] = ratio((d[u]-d[v]).abs(),np.hypot(err,err2))
    for prefix in ('tce_ditco','tce_dicco'):
        for axis in ('mra','mdec'):
            col=prefix+'_'+axis
            added[col+'_sigma']=ratio(d[col],d[col+'_err'])
    added['offset_alignment']=ratio(d.tce_ditco_mra*d.tce_dicco_mra+d.tce_ditco_mdec*d.tce_dicco_mdec,
                                      d.tce_ditco_msky*d.tce_dicco_msky)
    added['grazing_margin']=1-d.tce_impact-d.tce_ror
    added['radius_from_depth']=109.1*d.tce_sradius*np.sqrt(d.tce_depth.clip(lower=0)*1e-6)
    added['density_ratio']=ratio(d.tce_dor**3,4.2083**3*d.tce_period**2*d.tce_sdensity)
    added['snr_per_transit']=ratio(d.tce_model_snr,np.sqrt(d.tce_num_transits.clip(lower=0)))
    added['odd_even_relative']=ratio(d.tce_bin_oedp_stat,d.tce_model_snr)
    added['secondary_relative']=ratio(d.tce_ws_maxmes,d.tce_max_mult_ev)
    x=x.join(pd.DataFrame(added,index=d.index)).replace([np.inf,-np.inf],np.nan)
    # Compare aligned signals only. Do not feed IDs or catalogue labels to CatBoost.
    cols=['tce_bin_oedp_stat','tce_ditco_msky_significance','tce_dicco_msky_significance',
          'tce_prad','tce_depth','tce_duration','tce_robstat','dominance','density_ratio',
          'ingress_fraction','secondary_relative','tce_model_snr','tce_impact','tce_ror']
    values=x[cols].to_numpy()
    med=np.full_like(values,np.nan,dtype=float)
    for ix in d.groupby('ticid').indices.values():
        p=d.tce_period.values[ix,None]
        e=d.tce_time0bt.values[ix,None]
        same=(np.abs(p.T/p-1)<.005)&(np.abs((e.T-e+p/2)%p-p/2)<.08)
        for j,i in enumerate(ix):
            med[i]=np.ma.median(np.ma.masked_invalid(values[ix[same[j]]]),axis=0).filled(np.nan) if same[j].sum()>1 else values[i]
    return x.join(pd.DataFrame(med,index=d.index,columns=['repeat_'+k for k in cols]))


def predict(directory,events):
    from catboost import CatBoostClassifier
    folder=Path(directory)
    config=json.loads((folder/'policy.json').read_text())
    x=matrix(events)
    probs=[]
    for name in config['models']:
        model=CatBoostClassifier().load_model(str(folder/name))
        if model.feature_names_!=list(x):
            raise ValueError('Feature mismatch')
        probs.append(model.predict_proba(x)[:,1])
    scores=np.mean(probs,axis=0)
    return pd.DataFrame(dict(score=scores,selected=scores>=config['threshold']),index=x.index)

