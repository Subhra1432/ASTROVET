"""Cache both independently processed passes. Re-read original FITS for each pass."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import json,time
from astrovet.models.raw_feedback import view

def process(job):
    key,path,args,dest=job
    failures=[]
    info=Path(path).stat()
    signature=json.dumps([str(path),info.st_size,info.st_mtime_ns,*args],default=float)
    stamp=dest/(key+'.json')
    cached=stamp.exists() and stamp.read_text()==signature
    for retry in [False,True]:
        file=dest/(key+('_retry' if retry else '')+'.npy')
        if cached and file.exists():continue
        file.unlink(missing_ok=True)
        try:np.save(file,view(path,*args,retry=retry))
        except Exception as exc:failures.append((key,retry,str(exc)[:140]))
    stamp.write_text(signature)
    return failures

if __name__=='__main__':
    import pandas as pd
    root=Path(__file__).resolve().parents[1]/'artifacts/reports'
    out=root/'raw_feedback_v7'
    dest=out/'views'
    dest.mkdir(exist_ok=True)
    data=pd.read_pickle(root/'archive_screen_v4/training.pkl')
    done=set()
    errors=[]
    with ProcessPoolExecutor(5) as pool:
        while True:
            paths=json.loads((out/'paths.json').read_text())
            jobs=[]
            for k in paths.keys()-done:
                row=data.loc[k]
                jobs.append((k,paths[k]['path'],(int(row.ticid),paths[k]['sector'],row.tce_period,row.tce_time0bt,row.tce_duration),dest))
            for result in pool.map(process,jobs,chunksize=6):errors.extend(result)
            done.update(paths)
            (out/'errors.json').write_text(json.dumps(errors))
            if jobs:print(len(done),len(errors),errors[:1],flush=True)
            if len(done)>=int((pd.read_csv(out/'gate.csv').gate>=.01).sum()) or (out/'downloads.done').exists():break
            time.sleep(5)

