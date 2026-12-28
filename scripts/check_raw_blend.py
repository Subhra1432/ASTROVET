"""Exploratory recall-buffered fusion, tuned on validation only."""
from train_raw_feedback import *
from sklearn.metrics import precision_recall_curve


def main():
    gate=pd.read_csv(DEST/'gate.csv',index_col=0,float_precision='round_trip')
    d=pd.read_pickle(OUT/'training.pkl')
    d['ruwe']=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[d.index].ruwe
    y=d.pop('positive').astype(int)
    diagnostics=matrix(d)
    result={}
    for split in ['val','test']:
        ids=gate.index[gate.split==split]
        old=gate.loc[ids,'gate']
        views=load_views(ids[old>=.01],True)
        raw=old.copy()
        raw.loc[views.index]=score_views(DEST/'round_2',diagnostics.loc[views.index],views.values)
        if split=='val':
            opts=[]
            for alpha in np.arange(.1,1.01,.1):
                s=alpha*raw+(1-alpha)*old
                p,r,t=precision_recall_curve(y[ids],s)
                i=np.argmax(np.where((r[:-1]>=.96)&(t>=.01),p[:-1],-1))
                if r[i]>=.96 and t[i]>=.01:opts.append((p[i],r[i],alpha,t[i]))
            _,_,weight,cut=max(opts)
            result.update(raw_weight=weight,threshold=cut)
        blend=weight*raw+(1-weight)*old
        result[split]=metrics(y[ids],blend>=cut)
        if split=='test':
            frame=pd.DataFrame(dict(positive=y[ids],v5=old,raw=raw.where(raw.index.isin(views.index)),
                                    blended=blend,selected=blend>=cut))
            frame.to_csv(DEST/'blend.csv')
            result['diagnostic_fp_at_674_tp']={}
            for name,s in [('raw_with_fallback',raw),('blend',blend)]:
                threshold=s[y[ids]==1].nlargest(674).min()
                result['diagnostic_fp_at_674_tp'][name]=int(((s>=threshold)&(y[ids]==0)).sum())
    (DEST/'blend.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
