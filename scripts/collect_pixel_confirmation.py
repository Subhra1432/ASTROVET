"""Measure all transit-bearing sectors for automatic shortlist entries."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import requests
import pandas as pd
from astrovet.models.pixel_vetting import read_sparse_target_pixels, difference_image_checks, tpf_url
from independent_500 import OUT, prepare, runner

DEST=OUT.parent/"pixel_confirmation"
CACHE=DEST/"evidence"

def measure(job):
    uid,tic,s,d,digest,path=job
    target=CACHE/f"{uid}_{s}.json"
    if runner.digest(path)!=digest:raise ValueError("Unexpected light curve")
    if target.exists() and json.loads(target.read_text())["status"]=="measured":return
    args=d["tce_period"],d["tce_time0bt"],d["tce_duration"]/24
    for attempt in range(3):
        try:
            with requests.Session() as session:
                pix=read_sparse_target_pixels(session,tpf_url(path.name),path,tic,s,*args)
            evidence=dict(status="measured",**difference_image_checks(pix,*args))
            break
        except Exception as exc:
            evidence=dict(status="unavailable",reason=str(exc))
            if isinstance(exc,ValueError):break
    target.write_text(json.dumps(dict(uid=uid,tic=tic,sector=s,sha256=digest,**evidence)))


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    selected,dv,_=prepare()
    x=pd.read_csv(OUT/"predictions.csv",index_col="uid")
    jobs=[]
    for uid,r in x[x.automatic].iterrows():
        record=json.loads((OUT/"paired"/(uid+".json")).read_text())
        for sec in record["sectors"]:
            s=sec["sector"]
            if not sec["transit_points"]:continue
            name,=[n for n in record["hashes"] if f"-s{s:04d}-{r.target_id:016d}-" in n]
            jobs.append((uid,r.target_id,s,dv[uid],record["hashes"][name],OUT/"fits"/name))
    print(len(jobs),flush=True)
    with ThreadPoolExecutor(12) as pool:
        for i,f in enumerate(as_completed([pool.submit(measure,j) for j in jobs]),1):
            f.result()
            if i%10==0:print(i,flush=True)


if __name__=="__main__":main()

