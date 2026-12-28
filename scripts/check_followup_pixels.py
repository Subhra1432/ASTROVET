"""Inspect additional sector images for review cases, outside the classifier."""
from pathlib import Path
import json
import pandas as pd
import requests
from astrovet.models.pixel_vetting import read_sparse_target_pixels, tpf_url, difference_image_checks

root=Path('artifacts/reports')
out=root/'precision_review'
out.mkdir(exist_ok=True)
cases=pd.read_csv(root/'stitched_310/comparison.csv',index_col='uid')
for uid,r in cases[cases.combined & ~cases.positive].iterrows():
    run=tuple(map(int,uid.split('S')[1].split('-')))
    table=pd.read_csv(next((root/'unseen_multisector/dv').glob('*-s%04d-s%04d_*'%run)),comment='#',low_memory=False)
    dv=table[(table.ticid==r.target_id)&(table.tce_plnt_num==int(uid.split('-')[1]))]
    assert len(dv)==1
    d=dv.iloc[0]
    args=(d.tce_period,d.tce_time0bt,d.tce_duration/24)
    for sector in json.loads((root/'stitched_310/scores'/(uid+'.json')).read_text())['sectors']:
        s=sector['sector']
        if s==r.sector or not sector['transit_points']:continue
        path=next((root/'stitched_310/fits').glob(f"*-s{s:04d}-{r.target_id:016d}-*_lc.fits"))
        with requests.Session() as session:
            try:
                pix=read_sparse_target_pixels(session,tpf_url(path.name),path,r.target_id,s,*args)
                result=difference_image_checks(pix,*args)
            except Exception as exc:result=dict(error=str(exc))
        print(uid,s,result)
        (out/f'{uid}_sector{s}.json').write_text(json.dumps(result,indent=2))

