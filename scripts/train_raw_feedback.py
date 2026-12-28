"""Two offline rounds, with fresh FITS reprocessing for training mistakes only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from astrovet.models.archive_v5 import matrix
from astrovet.models.raw_feedback import SelfSupervisedTransitEncoder,view,fused_features,score_views
from astrovet.models.feedback import error_weights
from train_feedback import metrics,OUT,R

DEST=R/'raw_feedback_v7'
V5=R/'archive_screen_v5'


def classifier(depth=6,seed=413,iterations=320):
    return CatBoostClassifier(depth=depth,random_seed=seed,iterations=iterations,
        learning_rate=.08,l2_leaf_reg=5,allow_writing_files=False,verbose=False,thread_count=5)


def load_views(index,retry):
    values={}
    for k in index:
        path=DEST/'views'/(k+('_retry' if retry else '')+'.npy')
        if path.exists():
            values[k]=np.load(path)
    return pd.DataFrame.from_dict(values,orient='index')


def cutoff(y,scores):
    prec,rec,t=precision_recall_curve(y,scores)
    choices=np.flatnonzero((rec[:-1]>=.94)&(t>=.01))
    if not len(choices):raise RuntimeError('Shortlist cannot support validation recall')
    return float(t[choices[np.argmax(prec[choices])]])


def run():
    gate=pd.read_csv(DEST/'gate.csv',index_col=0,float_precision='round_trip')
    d=pd.read_pickle(OUT/'training.pkl')
    assert gate.index.equals(d.index) and gate.gate.between(0,1).all()
    assert gate.groupby(d.ticid).split.nunique().max()==1
    y=d.pop('positive').astype(int)
    c=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[d.index]
    assert c.target_id.eq(d.ticid).all()
    d['ruwe']=c.ruwe
    paths=json.loads((DEST/'paths.json').read_text())
    short=gate.index[gate.gate>=.01]
    if set(paths)!=set(short):raise ValueError('Incomplete FITS retrieval')
    diagnostics=matrix(d)
    train,val,test=[gate.index[gate.split==k] for k in ('train','val','test')]
    baseline=json.loads((V5/'policy.json').read_text())['threshold']
    previous=pd.read_csv(V5/'comparison.csv',index_col=0)
    assert previous.index.equals(test)
    np.testing.assert_array_equal(gate.loc[test,'gate']>=baseline,previous.v5_selected)
    report={'baseline_validation':metrics(y[val],gate.loc[val,'gate']>=baseline),
            'baseline_development':metrics(y[test],previous.v5_selected),'rounds':[]}
    best=report['baseline_validation']
    selected=None
    errors=[]
    weights=pd.Series(1.,index=train)
    predictions=gate[['gate','split']].copy()
    for step in (1,2):
        folder=DEST/f'round_{step}'
        folder.mkdir(exist_ok=True)
        if step==2:
            # Reread raw inputs after feedback. Apply the same alternate recipe
            # to all inference rows, never choosing it from their true labels.
            failures={}
            for k in errors:
                r=d.loc[k];info=paths[k]
                try:
                    retry=view(info['path'],int(r.ticid),info['sector'],r.tce_period,r.tce_time0bt,r.tce_duration,True)
                    np.save(DEST/'views'/(k+'_retry.npy'),retry)
                except ValueError as exc:
                    failures[k]=str(exc)
            report['retry_failures']=failures
        views=load_views(short,step==2)
        fit=train.intersection(views.index)
        check=val.intersection(views.index)
        inference=test.intersection(views.index)
        encoder=SelfSupervisedTransitEncoder(input_dim=200,hidden_dim=64,embedding_dim=16,seed=413)
        samples=fit.append(fit.intersection(errors))
        hist=encoder.fit(views.loc[samples].values[:,:200],epochs=6,lr=.001,batch_size=64)
        encoder.save_checkpoint(folder/'encoder.npz',provenance=dict(data_source='REAL_TESS_FITS',
            train_hosts=sorted(map(int,d.loc[fit].ticid.unique())),round=step))
        x=fused_features(encoder,diagnostics.loc[fit],views.loc[fit].values)
        v=fused_features(encoder,diagnostics.loc[check],views.loc[check].values)
        models=[]; scores=[]
        for depth,seed in [(6,413),(7,172),(5,919)]:
            model=classifier(depth,seed)
            model.fit(x,y[fit],sample_weight=weights[fit])
            name=f'{seed}.cbm'
            model.save_model(str(folder/name))
            models.append(name)
            scores.append(model.predict_proba(v)[:,1])
        # Keep V5 decisions unchanged outside the raw branch.
        def fallback(ids):
            return (gate.loc[ids,'gate']>=baseline).astype(float)
        s=fallback(val)
        s.loc[check]=np.mean(scores,axis=0)
        cut=cutoff(y[val],s)
        result=metrics(y[val],s>=cut)
        policy=dict(models=models,threshold=cut,retry=step==2,gate=.01,
                    validation=result,ssl_loss=hist['loss'][-1],training_rows=len(fit),
                    validation_rows=len(check),development_rows=len(inference))
        (folder/'policy.json').write_text(json.dumps(policy,indent=2))
        report['rounds'].append(policy)
        print(step,policy,flush=True)
        if result['precision']>best['precision'] and result['recall']>=.9387:
            selected=step
            best=result
        if step==2 or (result['precision']>.99 and result['recall']>=.9387):break
        probs=np.full(len(x),np.nan)
        hosts=d.loc[fit].ticid.to_numpy()
        for a,b in GroupKFold(4).split(x,groups=hosts):
            assert set(hosts[a]).isdisjoint(hosts[b])
            model=classifier(iterations=230)
            model.fit(x.iloc[a],y[fit].iloc[a])
            probs[b]=model.predict_proba(x.iloc[b])[:,1]
        assert np.isfinite(probs).all()
        weights.loc[fit]=error_weights(y[fit],probs,hosts,.5)
        errors=list(fit[weights[fit]>1])
        pd.DataFrame(dict(oof=probs,weight=weights[fit]),index=fit).to_csv(DEST/'feedback.csv')
        print('Training errors to reprocess',len(errors),flush=True)
    report['validation_choice']=selected
    report['feedback_count']=len(errors)
    report['deployment']='keep V5'
    # Replay locked candidates only after all choices are finalized.
    for step,policy in enumerate(report['rounds'],1):
        folder=DEST/f'round_{step}'
        views=load_views(test.intersection(short),policy['retry'])
        s=fallback(test)
        s.loc[views.index]=score_views(folder,diagnostics.loc[views.index],views.values)
        previous[f'raw_{step}']=test.isin(views.index)
        previous[f'selected_{step}']=s>=policy['threshold']
        policy['development']=metrics(y[test],previous[f'selected_{step}'])
        policy['raw_subset']=metrics(y[views.index],previous.loc[views.index,f'selected_{step}'])
        policy['v5_subset']=metrics(y[views.index],previous.loc[views.index,'v5_selected'])
        print(step,policy['development'],flush=True)
    previous.to_csv(DEST/'comparison.csv')
    (DEST/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
