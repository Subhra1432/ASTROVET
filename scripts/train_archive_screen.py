"""Host-disjoint SPOC archive model. No catalog scores or dispositions in features."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,sys
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'artifacts/reports'
D=R/'external_v3'
OUT=R/'archive_screen_v4'
OUT.mkdir(exist_ok=True)
def build():
    labels=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv')
    labels=labels[labels.label.isin(['CP','KP','EB','NEB','BD','FP','NTP'])&~labels.target_id.isin(pd.read_csv(D/'selection.csv').target_id)].set_index('uid')
    frames=[]
    for folder in [R/'unseen_multisector/dv',ROOT.parent/'ASTROVET_data/raw/mast_tce_single_sector']:
        for path in sorted(folder.glob('*_dvr-tcestats.csv')):
            a,b=[int(n[1:]) for n in path.name.split('_')[0].split('-')[1:]]
            if b>67:continue
            t=pd.read_csv(path,comment='#',low_memory=False)
            t.index=t.ticid.astype(str)+'-'+t.tce_plnt_num.astype(str)+f'-S{a}'+(f'-{b}' if a!=b else '')
            t=t.loc[t.index.isin(labels.index)].copy()
            l=labels.loc[t.index]
            p=t.tce_period
            ok=(p>0)&((p/l.tce_period-1).abs()<=.005)&(((t.tce_time0bt-l.tce_time0bk+p/2)%p-p/2).abs()<=.08)
            t['positive']=l.label.isin(['CP','KP'])
            frames.append(t[ok])
    data=pd.concat(frames,verify_integrity=True)
    data.to_pickle(OUT/'training.pkl')
    print(data.positive.value_counts(),flush=True)
    return data
if __name__=='__main__' and '--build' in sys.argv:build()
from astrovet.models.archive_screen import features

def run():
    data=pd.read_pickle(OUT/'training.pkl')
    test=pd.read_csv(D/'predictions.csv',index_col='uid')
    assert set(data.ticid).isdisjoint(test.target_id)
    train,val=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=413).split(data,groups=data.ticid))
    x=features(data)
    y=data.positive.astype(int)
    print('hosts',data.ticid.nunique(),'train',len(train),'val',len(val),flush=True)
    model=CatBoostClassifier(iterations=440,depth=7,learning_rate=.08,l2_leaf_reg=5,random_seed=413,verbose=False,allow_writing_files=False,thread_count=6)
    model.fit(x.iloc[train],y.iloc[train])
    model.save_model(str(OUT/'archive.cbm'))
    v=model.predict_proba(x.iloc[val])[:,1]
    p,r,t=precision_recall_curve(y.iloc[val],v)
    i=np.argmax(np.where(r[:-1]>=.93,p[:-1],-1))
    cut=float(t[i])
    print('validation',p[i],r[i],cut)
    (OUT/'policy.json').write_text(json.dumps(dict(threshold=cut,validation_precision=p[i],validation_recall=r[i])))
    data[['ticid','positive']].assign(split=np.where(np.isin(np.arange(len(data)),train),'train','validation')).to_csv(OUT/'split.csv')
    events=pd.DataFrame.from_dict(json.loads((D/'events.json').read_text()),orient='index').loc[test.index]
    test['archive']=model.predict_proba(features(events))[:,1]
    test['archive_selected']=test.archive>=cut
    test.to_csv(OUT/'development.csv')
    for q in [test,test[test.multi],test[test.paired]]:
        print(confusion_matrix(q.positive,q.archive_selected).ravel())
if __name__=='__main__' and '--build' not in sys.argv:run()
