"""Build a local measurement-only index from trusted archive preparation outputs."""
import sqlite3
import json
from pathlib import Path
import pandas as pd
from astrovet.models.archive_v5 import matrix

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'artifacts/reports'


def build():
    d=pd.read_pickle(R/'archive_screen_v4/training.pkl').drop(columns='positive')
    gaia=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',usecols=['uid','target_id','ruwe']).set_index('uid').loc[d.index]
    assert gaia.target_id.eq(d.ticid).all()
    d['ruwe']=gaia.ruwe
    x=matrix(d)
    # Restore leading zeros lost by the original CSV type inference.
    sectors={}
    for path in (R/'unseen_multisector/dv').glob('*_dvr-tcestats.csv'):
        a,b=[int(n[1:]) for n in path.name.split('_')[0].split('-')[1:]]
        t=pd.read_csv(path,comment='#',usecols=['ticid','tce_plnt_num','tce_sectors'],dtype={'tce_sectors':str})
        for row in t.itertuples():
            sectors[f'{row.ticid}-{row.tce_plnt_num}-S{a}-{b}']=[i for i,c in enumerate(str(row.tce_sectors)) if c=='1' and a<=i<=b]
    out=R/'archive_screen_v5/events.sqlite'
    tmp=out.with_suffix('.tmp')
    with sqlite3.connect(tmp) as db:
        db.execute('DROP TABLE IF EXISTS events')
        db.execute('CREATE TABLE events(uid TEXT PRIMARY KEY, sectors TEXT, timing TEXT, features BLOB)')
        db.execute('DROP TABLE IF EXISTS schema_names')
        db.execute('CREATE TABLE schema_names(names TEXT)')
        db.execute('INSERT INTO schema_names VALUES (?)',(json.dumps(list(x.columns)),))
        values=x.to_numpy(dtype='<f8')
        times=d[['tce_period','tce_time0bt','tce_duration','tce_depth']].to_numpy()
        for i,k in enumerate(d.index):
            run=k.split('-S')[1]
            ss=sectors.get(k,[]) if '-' in run else [int(run)]
            db.execute('INSERT INTO events VALUES (?,?,?,?)',(k,json.dumps(ss),json.dumps(times[i].tolist()),values[i].tobytes()))
    db.close()
    tmp.replace(out)
    print(len(x),'indexed')


if __name__=='__main__':
    build()
