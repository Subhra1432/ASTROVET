import numpy as np
import pandas as pd
import pytest
from astrovet.models.feedback import fit_encoder, fuse, error_weights, passes


def test_bound_by_star():
    w=error_weights([0,0,1,1],np.array([.99,.99,.1,.8]),[1,1,2,3],.5)
    assert (w[:2]-1).sum()<=2
    assert w[2]>w[0]>1 and w[3]==1


def test_no_regression():
    old=dict(precision=.95,recall=.94)
    assert not passes(old,dict(precision=.999,recall=.939))
    assert not passes(old,old)
    assert passes(old,dict(precision=.96,recall=.94))


def test_masked_inference(tmp_path):
    x=pd.DataFrame(np.random.default_rng(2).normal(size=(256,6)),columns=list("abcdef"))
    x.iloc[0,0]=np.nan
    path=tmp_path/'encoder.npz'
    fit_encoder(x,np.ones(len(x)),path)
    z=fuse(x,path)
    assert z.shape==(256,20)
    assert np.isfinite(z.iloc[:,6:]).all().all()
    np.testing.assert_allclose(z.iloc[:4],fuse(x.iloc[:4],path),equal_nan=True)
    with pytest.raises(ValueError):
        fuse(x[x.columns[::-1]],path)
