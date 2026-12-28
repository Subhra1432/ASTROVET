"""Refit from scratch on separate hosts, with an internal validation cutoff."""
from train_archive_screen import *
data=pd.read_pickle(OUT/'training.pkl')
x=features(data)
trainval,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=8901).split(data,groups=data.ticid))
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=413).split(data.iloc[trainval],groups=data.ticid.iloc[trainval]))
train,val=trainval[a],trainval[b]
for j,k in [(train,val),(train,test),(val,test)]:
    assert set(data.ticid.iloc[j]).isdisjoint(data.ticid.iloc[k])
model=CatBoostClassifier(iterations=440,depth=7,learning_rate=.08,l2_leaf_reg=5,random_seed=413,verbose=False,allow_writing_files=False,thread_count=6)
model.fit(x.iloc[train],data.positive.iloc[train].astype(int))
p,r,t=precision_recall_curve(data.positive.iloc[val],model.predict_proba(x.iloc[val])[:,1])
cut=t[np.argmax(np.where(r[:-1]>=.93,p[:-1],-1))]
q=data.iloc[test][['ticid','positive']].copy()
q['archive_score']=model.predict_proba(x.iloc[test])[:,1]
q['archive_selected']=q.archive_score>=cut
catalog=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[q.index]
assert (catalog.target_id==q.ticid).all() and catalog.score.between(0,1).all()
q['nasa_score']=catalog.score
q['nasa_selected']=q.nasa_score>=.5
q.to_csv(OUT/'archive_holdout.csv')
print(len(q),q.ticid.nunique(),cut)
for key in ('archive_selected','nasa_selected'):
    tn,fp,fn,tp=confusion_matrix(q.positive,q[key]).ravel()
    print(key,tn,fp,fn,tp,tp/(tp+fp),tp/(tp+fn))

