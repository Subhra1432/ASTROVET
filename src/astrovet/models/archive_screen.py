"""Experimental stand-alone archive vetter for SPOC DV events."""
import numpy as np
import pandas as pd

FIELDS = """tce_period tce_period_err tce_time0bt_err tce_ror tce_ror_err tce_dor tce_dor_err
tce_impact tce_impact_err tce_duration tce_duration_err tce_ingress tce_depth tce_depth_err
tce_num_transits tce_model_snr tce_robstat tce_prad tce_prad_err tce_eqt tce_steff tce_slogg
tce_sradius tce_sdensity tcet_duration tcet_ingress tcet_depth tcet_depth_err wst_robstat
wst_depth tce_ws_mesmedian tce_ws_mesmad tce_ws_maxmes tce_ws_minmes tce_max_sngle_ev
tce_max_mult_ev tce_bin_oedp_stat tce_bin_spc_stat tce_bin_lpc_stat tce_albedo_stat
tce_ptemp_stat boot_fap boot_mesthresh boot_messtd tce_cap_stat tce_hap_stat
tce_dicco_msky tce_dicco_msky_err tce_ditco_msky tce_ditco_msky_err""".split()

def features(data):
    x=data[FIELDS].apply(pd.to_numeric,errors='coerce').copy()
    def ratio(key,a,b):
        x[key]=x[a]/x[b].where(x[b]>0)
    ratio('duty_hours','tce_duration','tce_period')
    ratio('ingress_fraction','tcet_ingress','tcet_duration')
    ratio('secondary_fraction','wst_depth','tce_depth')
    ratio('dominance','tce_max_sngle_ev','tce_max_mult_ev')
    ratio('robust_fraction','tce_robstat','tce_max_mult_ev')
    ratio('shape_depth','tcet_depth','tce_depth')
    ratio('shape_duration','tcet_duration','tce_duration')
    ratio('fit_strength','tce_depth','tce_depth_err')
    for stem in ('tce_dicco_msky','tce_ditco_msky'):
        ratio(stem+'_significance',stem,stem+'_err')
    x['duration_scale']=x.tce_duration*np.cbrt(x.tce_sdensity.where(x.tce_sdensity>0)/x.tce_period)
    x['period_drift_hours']=24*(data.tcet_period-x.tce_period).abs()*x.tce_num_transits
    return x.replace([np.inf,-np.inf],np.nan)

def score_archive(directory, events):
    """Score a DataFrame of DV records with the stored archive model."""
    import json
    from pathlib import Path
    from catboost import CatBoostClassifier
    directory=Path(directory)
    model=CatBoostClassifier().load_model(str(directory/'archive.cbm'))
    matrix=features(events)
    if model.feature_names_!=list(matrix) or not matrix.tce_period.gt(0).all():
        raise ValueError('Incompatible archive features or invalid period')
    threshold=json.loads((directory/'policy.json').read_text())['threshold']
    scores=model.predict_proba(matrix)[:,1]
    return pd.DataFrame({'archive':scores,'archive_selected':scores>=threshold},index=events.index)
