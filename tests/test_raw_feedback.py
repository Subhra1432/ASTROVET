import numpy as np
import pandas as pd
import pytest
from astrovet.models.raw_feedback import fold, fused_features, SelfSupervisedTransitEncoder


def test_transit_fold():
    t=np.arange(-.4,.4,.001)
    flux=np.where(abs(t)<.05,.99,1.)
    v=fold(t,flux,3,0,2.4)
    assert len(v)==205 and v[200]==pytest.approx(10000)
    assert v[100]==pytest.approx(.99)
    with pytest.raises(ValueError,match='Insufficient'):
        fold(t,flux,3,1,2.4)


def test_encoder_reload(tmp_path):
    x=np.random.default_rng(17).normal(size=(16,205))
    x[:,:5]=np.nan
    d=pd.DataFrame({'tce_depth':np.ones(16)})
    enc=SelfSupervisedTransitEncoder()
    enc.fit(x[:,:200],epochs=1,batch_size=8)
    path=tmp_path/'encoder.npz'
    enc.save_checkpoint(path)
    replay=SelfSupervisedTransitEncoder.load_checkpoint(path)
    a=fused_features(enc,d,x)
    assert np.isfinite(a.values).all()
    np.testing.assert_allclose(a,fused_features(replay,d,x))

