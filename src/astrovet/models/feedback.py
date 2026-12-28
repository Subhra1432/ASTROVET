"""Self-supervised denoising and supervised error feedback for SPOC DV batches."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from .archive_v5 import matrix


def fit_encoder(x, weights, path):
    """Predict clean measurements from masked copies, without class targets."""
    center=x.median().fillna(0)
    scale=(x.quantile(.75)-x.quantile(.25)).replace(0,1).fillna(1)
    clean=((x-center)/scale).clip(-6,6).fillna(0).to_numpy()
    rng=np.random.default_rng(413)
    net=MLPRegressor(hidden_layer_sizes=(32,12,32),activation='tanh',
                     batch_size=256,learning_rate_init=.003,random_state=413)
    for _ in range(10):
        idx=rng.choice(len(x),len(x),p=weights/weights.sum())
        target=clean[idx]
        masked=np.where(rng.random(target.shape)<.2,0,target)
        net.partial_fit(masked,target)
    np.savez_compressed(path,columns=np.asarray(x.columns,dtype=str),center=center.values,
                        scale=scale.values,**{f'w{i}':w for i,w in enumerate(net.coefs_)},
                        **{f'b{i}':b for i,b in enumerate(net.intercepts_)})
    return float(net.loss_)


def fuse(x,path):
    with np.load(path) as state:
        if list(x.columns)!=state['columns'].tolist():
            raise ValueError('Diagnostic schema changed')
        clean=np.clip((x.to_numpy()-state['center'])/state['scale'],-6,6)
        a=np.nan_to_num(clean)
        for i in range(4):
            a=a@state[f'w{i}']+state[f'b{i}']
            if i<3:a=np.tanh(a)
            if i==1:embedding=a.copy()
        extra=pd.DataFrame(embedding,index=x.index,columns=[f'ssl_{i}' for i in range(embedding.shape[1])])
        extra['reconstruction_error']=pd.DataFrame((clean-a)**2,index=x.index).mean(axis=1)
        extra['missing_fraction']=x.isna().mean(axis=1)
        return x.join(extra)


def error_weights(y,prob,hosts,cut):
    """Bound feedback so repeated mistakes on one star cannot dominate retraining."""
    wrong=(prob>=cut)!=np.asarray(y,dtype=bool)
    groups=pd.Series(hosts).reset_index(drop=True)
    counts=groups.map(groups[wrong].value_counts()).fillna(1).to_numpy()
    return 1+wrong*2*np.abs(np.asarray(y,dtype=float)-prob)/counts


def passes(previous,current):
    return (current['recall']>=max(.9387,previous['recall']) and
            current['precision']>previous['precision'])


def predict(folder,events):
    from catboost import CatBoostClassifier
    folder=Path(folder)
    policy=json.loads((folder/'policy.json').read_text())
    x=fuse(matrix(events),folder/'encoder.npz')
    scores=np.mean([CatBoostClassifier().load_model(str(folder/n)).predict_proba(x)[:,1]
                    for n in policy['models']],axis=0)
    return pd.DataFrame(dict(score=scores,selected=scores>=policy['threshold']),index=x.index)
