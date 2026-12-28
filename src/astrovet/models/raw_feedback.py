"""Transit-preserving raw FITS feedback for the archive shortlist."""
from pathlib import Path
import numpy as np
import pandas as pd
from astrovet.lightcurves.reader import read_tess_fits_lightcurve
from astrovet.lightcurves.quality import filter_quality_cadences
from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder


def view(path,tic,sector,period,epoch,hours,retry=False):
    raw=read_tess_fits_lightcurve(Path(path))
    if (int(raw.tic_id),int(raw.sector))!=(tic,sector):
        raise ValueError('TIC or sector mismatch')
    if not (0<hours<12*period and np.isfinite(epoch)):
        raise ValueError('Invalid transit timing')
    options={'bitmask':0x7fffffff} if retry else {}
    time,flux,err,_=filter_quality_cadences(raw.time,raw.flux,raw.flux_err,raw.quality,**options)
    # Second pass splits shorter gaps and protects wider transit shoulders.
    curve=segment_and_normalize_lightcurve(time,flux,err,gap_threshold_days=.2 if retry else .5,
        ephemeris_period_days=period,ephemeris_epoch_btjd=epoch,
        ephemeris_duration_hours=hours*(1.25 if retry else 1))
    return fold(curve.time,curve.flux_detrended,period,epoch,hours)


def fold(t,f,p,e,h):
    from scipy.stats import binned_statistic
    phase=((t-e+.5*p)%p-.5*p)*24/h
    ok=np.isfinite(f)&(np.abs(phase)<2.5)
    mid=ok&(np.abs(phase)<.4)
    side=ok&(np.abs(phase)>1)
    if mid.sum()<4 or side.sum()<10:
        raise ValueError('Insufficient in-transit or comparison samples')
    profile=binned_statistic(phase[ok],f[ok],statistic='median',bins=200,range=(-2.5,2.5))[0]
    ref=np.median(f[side])
    noise=1.4826*np.median(np.abs(f[side]-ref))
    depth=ref-np.median(f[mid])
    inner=ok&(np.abs(phase)<.2)
    wing=ok&(np.abs(phase)>.3)&(np.abs(phase)<.5)
    def median(m):
        return np.median(f[m]) if m.any() else np.nan
    aux=[depth*1e6,noise*1e6,depth*np.sqrt(mid.sum())/max(noise,1e-10),
         (median(wing)-median(inner))/max(abs(depth),1e-9),np.isfinite(profile).mean()]
    return np.r_[profile,aux]


def embed(encoder,views):
    flux=views[:,:200]
    z=encoder.encode(flux)
    residual=np.abs(encoder._clean_input(flux)-encoder.decode(z))
    return np.column_stack([z,views[:,200:],residual.mean(1),residual[:,84:116].mean(1)])



def fused_features(encoder,diagnostics,views):
    encoded=embed(encoder,views)
    raw=pd.DataFrame(encoded,index=diagnostics.index,
                     columns=[f'flux_ssl_{i}' for i in range(encoder.embedding_dim)]+
                     ['flux_depth','flux_noise','flux_strength','flux_shape','flux_coverage',
                      'flux_reconstruction','central_reconstruction'])
    raw['flux_depth_ratio']=raw.flux_depth/diagnostics.tce_depth.where(diagnostics.tce_depth>0)
    return diagnostics.join(raw)


def score_views(directory,diagnostics,views):
    """Score preprocessed light curves in the same order as their V5 diagnostics."""
    import json
    from catboost import CatBoostClassifier
    folder=Path(directory)
    policy=json.loads((folder/'policy.json').read_text())
    encoder=SelfSupervisedTransitEncoder.load_checkpoint(folder/'encoder.npz')
    x=fused_features(encoder,diagnostics,views)
    scores=[]
    for name in policy['models']:
        model=CatBoostClassifier().load_model(str(folder/name))
        if model.feature_names_!=list(x):
            raise ValueError('Incompatible feature order')
        scores.append(model.predict_proba(x)[:,1])
    return np.mean(scores,axis=0)
