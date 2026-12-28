"""Independent membership, score alignment and classification audit."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from hashlib import sha256
from sklearn.metrics import confusion_matrix
from scipy.stats import binomtest

out=Path(__file__).resolve().parents[1]/'artifacts/reports/external_v3'
read=lambda name:json.loads((out/name).read_text())
plan=read('freeze.json')
for f,h in plan['inputs'].items():assert sha256((out/f).read_bytes()).hexdigest()==h
selected=pd.read_csv(out/'selection.csv')
x=pd.read_csv(out/'predictions.csv')
missing=pd.read_csv(out/'unavailable.csv')
assert selected.target_id.is_unique and set(selected.target_id).isdisjoint(plan['excluded_hosts'])
assert len(selected)==len(x)+len(missing) and set(selected.uid)==set(x.uid)|set(missing.uid)
pd.testing.assert_frame_equal(selected[selected.uid.isin(x.uid)].reset_index(drop=True),x[selected.columns])
assert (x.automatic==(x.route=='selected')).all()
for name,col in [('unseen_eclipse_pilot/selection','target_id'),('unseen_expanded/selection','target_id'),
                 ('expanded_vetting_v2/training','event'),('expanded_vetting_v2/validation','event'),
                 ('blind_signal_screen/selection','target_id'),('eclipse_vetting/predictions','host'),
                 ('independent_500/selection','target_id')]:
    hosts=pd.read_csv(out.parent/(name+'.csv'))[col].astype(str).str.split('-').str[0].astype(int)
    assert set(hosts).isdisjoint(selected.target_id)
folder=out.parent/'centroid_comparison'
cat=pd.concat([pd.read_csv(folder/'nasa_labeled.csv',usecols=['uid','target_id','score']),
    pd.read_csv(folder/'nasa_unlabeled.csv',usecols=['TCE ID','TIC ID','ExoMiner Score']).rename(
        columns={'TCE ID':'uid','TIC ID':'target_id','ExoMiner Score':'score'})]).set_index('uid',verify_integrity=True)
paired=x[x.paired]
np.testing.assert_array_equal(cat.loc[paired.uid].target_id,paired.target_id)
np.testing.assert_allclose(cat.loc[paired.uid].score,paired.score,atol=1e-12,rtol=0)
hashes=set()
for r in x.itertuples():
    a=read('paired/'+r.uid+'.json')
    assert [v['sector'] for v in a['sectors']]==plan['sectors'][r.uid]
    hashes.update(a['hashes'].values())
assert len(hashes)==sum(x.observations)
stats=read('results.json')
for key,t in [('combined',x),('multi',x[x.multi]),('multi_untruncated',x[x.multi&~x.partial_mask]),('single',x[~x.multi]),('matched',paired),('matched_multi',paired[paired.multi]),('matched_single',paired[~paired.multi])]:
    if t.positive.nunique()!=2:continue
    for model in ['astrovet']+(['exominer'] if t.paired.all() else []):
        pred=t.automatic if model=='astrovet' else t.score>=.5
        tn,fp,fn,tp=confusion_matrix(t.positive,pred,labels=[False,True]).ravel()
        info=stats[key][model]
        assert [tn,fp,fn,tp]==[info[k] for k in ('tn','fp','fn','tp')]
        print(key,model,'TP FP TN FN',tp,fp,tn,fn,'precision/recall',info['precision'],info['recall'])
better=sum((paired.automatic==paired.positive)&((paired.score>=.5)!=paired.positive))
worse=sum((paired.automatic!=paired.positive)&((paired.score>=.5)==paired.positive))
print('only ASTROVET correct',better,'only NASA correct',worse,'p',binomtest(better,better+worse).pvalue if better+worse else 1)
print('hashes',len(hashes),'reviews',sum(x.route=='review'),'Gaia',x.gaia_match.sum(),'first pixels',sum(x.pixel_status=='measured'))
print('confirmed outcomes',x[x.positive].route.value_counts().to_dict())
print(paired[paired.positive][['uid','reference','route','score']])
x[(x.positive!=x.automatic)|(x.route=='review')].to_csv(out/'errors_and_reviews.csv',index=False)
paired.assign(exominer_selected=paired.score>=.5).to_csv(out/'matched.csv',index=False)
