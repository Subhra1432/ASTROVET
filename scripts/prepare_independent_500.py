"""Compute first-sector photometry and corroborating data without changing any cutoffs."""
import json
from concurrent.futures import ThreadPoolExecutor
import time
import pandas as pd
from astropy.io import fits
import evaluate_multisector_holdout as old
from independent_500 import OUT,prepare

def wait_path(r):
    for _ in range(3):
        files=list((OUT/"fits").glob(f"*-s{r.sector:04d}-{r.target_id:016d}-*_lc.fits"))
        if len(files)==1:
            p=files[0]
            h=fits.getheader(p)
            assert h["TICID"]==r.target_id and h["SECTOR"]==r.sector
            return p
        time.sleep(3)
    return None


def measure(r,d):
    p=wait_path(r)
    if p is None:return "missing"
    for _ in range(3):
        ev=old.measure(r,p,d)
        reason=ev.get("reason","").lower()
        if not any(k in reason for k in ("connection","timed out","timeout","https","server error")):break
    return ev["status"]


def gaia(i,batch):
    cache=OUT/f"gaia_{i}.csv"
    if cache.exists():return pd.read_csv(cache,index_col=0,dtype={"Source":"string"})
    positions={}
    for r in batch.itertuples():
        path=wait_path(r)
        if path is None:continue
        h=fits.getheader(path)
        positions[r.uid]={k:h[k] for k in ("RA_OBJ","DEC_OBJ")}
    g=old.query_gaia(pd.DataFrame.from_dict(positions,orient="index"))
    g=g.reindex(batch.uid)
    g.to_csv(cache)
    return g


def main():
    old.OUT=OUT
    selected,dv,files=prepare()
    with ThreadPoolExecutor(12) as pixels, ThreadPoolExecutor(3) as stars:
        tasks=[pixels.submit(measure,r,dv[r.uid]) for r in selected.itertuples()]
        groups=[stars.submit(gaia,i,selected.iloc[i:i+10]) for i in range(0,len(selected),10)]
        for i in range(0,len(selected),50):
            batch=selected.iloc[i:i+50]
            paths={r.uid:wait_path(r) for r in batch.itertuples()}
            old.compute(batch,dv,files,{k:v for k,v in paths.items() if v})
            print("First-sector scores",len(list((OUT/"scores").glob("*.json"))),flush=True)
        g=pd.concat([j.result() for j in groups]).loc[selected.uid]
        g.to_csv(OUT/"gaia.csv")
        print("Gaia",g.Source.count(),flush=True)
        print("Pixel measurements",sum(t.result()=="measured" for t in tasks),flush=True)


if __name__=="__main__":main()

