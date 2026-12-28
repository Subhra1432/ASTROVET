"""Run bounded offline feedback. Never write to the active model."""
from train_archive_screen import OUT,R,pd,np,json,GroupShuffleSplit,CatBoostClassifier,precision_recall_curve,confusion_matrix
from astrovet.models.archive_v5 import matrix,predict as baseline
from astrovet.models.feedback import fit_encoder,fuse,error_weights,passes,predict
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def metrics(y,selected):
    tn,fp,fn,tp=map(int,confusion_matrix(y,selected,labels=[0,1]).ravel())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn))


def run():
    dest=R/'feedback_v6'
    dest.mkdir(exist_ok=True)
    d=pd.read_pickle(OUT/'training.pkl')
    c=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[d.index]
    assert c.target_id.eq(d.ticid).all()
    d['ruwe']=c.ruwe
    y=d.pop('positive').astype(int)
    tv,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=8901).split(d,groups=d.ticid))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=413).split(d.iloc[tv],groups=d.ticid.iloc[tv]))
    train,val=tv[a],tv[b]
    for i,j in [(train,val),(train,test),(val,test)]:
        assert set(d.ticid.iloc[i]).isdisjoint(d.ticid.iloc[j])
    previous=R/'archive_screen_v5'
    best=metrics(y.iloc[val],baseline(previous,d.iloc[val]).selected)
    report={'v5_validation':best,'rounds':[]}
    print(best,flush=True)
    hosts=d.ticid.iloc[train].to_numpy()
    w=np.ones(len(train))
    chosen=None
    for step in range(2):
        folder=dest/f'round_{step+1}'
        folder.mkdir(exist_ok=True)
        # Rebuild features from source DV rows, including cross-observation medians.
        raw=matrix(d.iloc[train])
        loss=fit_encoder(raw,w,folder/'encoder.npz')
        x=fuse(raw,folder/'encoder.npz')
        v=fuse(matrix(d.iloc[val]),folder/'encoder.npz')
        scores=[]; names=[]
        for depth,seed in [(7,413),(6,172)]:
            model=CatBoostClassifier(iterations=400,depth=depth,learning_rate=.08,l2_leaf_reg=5,
                random_seed=seed,verbose=False,allow_writing_files=False,thread_count=6)
            model.fit(x,y.iloc[train],sample_weight=w)
            names.append(f'model_{seed}.cbm')
            model.save_model(str(folder/names[-1]))
            scores.append(model.predict_proba(v)[:,1])
        s=np.mean(scores,axis=0)
        p,r,t=precision_recall_curve(y.iloc[val],s)
        cut=float(t[np.argmax(np.where(r[:-1]>=max(.94,best['recall']),p[:-1],-1))])
        result=metrics(y.iloc[val],s>=cut)
        policy=dict(models=names,threshold=cut,validation=result,loss=loss,accepted=passes(best,result))
        (folder/'policy.json').write_text(json.dumps(policy,indent=2))
        report['rounds'].append(policy)
        print(step+1,policy,flush=True)
        if policy['accepted']:chosen=folder;best=result
        if step or (best['precision']>.99 and best['recall']>=.9387):break
        # Generate feedback only from training hosts withheld from each supervised fit.
        oof=np.full(len(train),np.nan)
        for fit,check in GroupKFold(3).split(x,groups=hosts):
            assert set(hosts[fit]).isdisjoint(hosts[check])
            m=CatBoostClassifier(iterations=220,depth=6,learning_rate=.1,verbose=False,
                                 random_seed=413,allow_writing_files=False,thread_count=6)
            m.fit(x.iloc[fit],y.iloc[train[fit]])
            oof[check]=m.predict_proba(x.iloc[check])[:,1]
        assert np.isfinite(oof).all()
        w=error_weights(y.iloc[train],oof,hosts,.5)
        pd.DataFrame(dict(tic=hosts,prob=oof,weight=w),index=x.index).to_csv(dest/'training_feedback.csv')
        print('Reprocessing',sum(w>1),'training errors',flush=True)
    report['validation_choice']=chosen.name if chosen else 'keep_v5'
    compare=pd.read_csv(previous/'comparison.csv',index_col=0)
    assert compare.index.equals(d.index[test])
    for i in range(len(report['rounds'])):
        pred=predict(dest/f'round_{i+1}',d.iloc[test])
        report['rounds'][i]['development']=metrics(y.iloc[test],pred.selected)
        compare[f'round_{i+1}']=pred.selected
    # A reused development cohort can veto a regression but cannot certify release.
    report['recommended']='keep_v5'
    report['release_status']='Independent evaluation required'
    if chosen and not passes(metrics(compare.positive,compare.v5_selected),
                             metrics(compare.positive,compare[chosen.name])):
        report['release_status']='Blocked by development regression'
    compare.to_csv(dest/'comparison.csv')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
