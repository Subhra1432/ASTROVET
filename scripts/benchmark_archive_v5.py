"""Replay V4 development cohort with disjoint validation-only cutoffs."""
from train_archive_screen import OUT,R,pd,np,json,GroupShuffleSplit,CatBoostClassifier,precision_recall_curve,confusion_matrix
from astrovet.models.archive_v5 import matrix

dest=R/'archive_screen_v5'
dest.mkdir(exist_ok=True)
d=pd.read_pickle(OUT/'training.pkl')
cat=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[d.index]
assert cat.target_id.eq(d.ticid).all()
d['ruwe']=cat.ruwe
base=pd.read_csv(OUT/'archive_holdout.csv',index_col=0)
tv,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=8901).split(d,groups=d.ticid))
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=413).split(d.iloc[tv],groups=d.ticid.iloc[tv]))
train,val=tv[a],tv[b]
assert base.index.equals(d.index[test]) and base.positive.equals(d.positive.iloc[test])
for i,j in [(train,val),(train,test),(val,test)]:
    assert set(d.ticid.iloc[i]).isdisjoint(d.ticid.iloc[j])
x=matrix(d.drop(columns='positive'))
y=d.positive.astype(int)
print(x.shape,flush=True)
probs=[]; names=[]
for depth,seed in [(7,413),(6,172),(8,919)]:
    model=CatBoostClassifier(iterations=480,depth=depth,learning_rate=.08,l2_leaf_reg=5,random_seed=seed,verbose=False,allow_writing_files=False,thread_count=6)
    model.fit(x.iloc[train],y.iloc[train])
    names.append(f'screen_{seed}.cbm')
    model.save_model(str(dest/names[-1]))
    probs.append(model.predict_proba(x)[:,1])
    print('trained',seed,flush=True)
s=np.mean(probs,axis=0)
p,r,t=precision_recall_curve(y.iloc[val],s[val])
idx=np.argmax(np.where(r[:-1]>=.94,p[:-1],-1))
cut=t[idx]
policy=dict(models=names,threshold=cut,validation_precision=p[idx],validation_recall=r[idx])
(dest/'policy.json').write_text(json.dumps(policy,indent=2))
base['v5_score']=s[test]
base['v5_selected']=s[test]>=cut
base['label']=cat.loc[base.index].label
base.to_csv(dest/'comparison.csv')
fp=base[base.archive_selected&~base.positive]
fp.join(x[['gaia_ruwe','tce_prad','tce_bin_oedp_stat','density_ratio','tce_ditco_msky_significance','repeat_tce_depth']]).to_csv(dest/'original_43.csv')
print(policy,'remaining',fp.v5_selected.sum())
for k in ['archive_selected','nasa_selected','v5_selected']:
    tn,f,m,h=confusion_matrix(base.positive,base[k]).ravel()
    print(k,tn,f,m,h,h/(h+f),h/(h+m))
print('FP at 674th positive (diagnostic only)',sum(base.loc[~base.positive,'v5_score']>=base.loc[base.positive,'v5_score'].nlargest(674).min()))
