"""Cache every contributing 2-minute sector for the frozen cohort."""
import json, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree
import requests
from astropy.io import fits
import evaluate_multisector_holdout as old

OUT=old.OUT.parent/"stitched_310"
local=threading.local()
templates={}


def get_file(pair):
    tic, sector=pair
    if not hasattr(local,"session"):
        local.session=requests.Session()
    session=local.session
    prefix=f"tess/public/tid/s{sector:04d}/"+"/".join(f"{tic:016d}"[i:i+4] for i in range(0,16,4))+"/"
    for attempt in range(4):
        try:
            if sector in templates and attempt==0:
                key=prefix+templates[sector].format(tic)
            else:
                r=session.get(old.runner.S3,params={"list-type":"2","prefix":prefix},timeout=25)
                r.raise_for_status()
                key,=[v.text for v in ElementTree.fromstring(r.content).iter() if v.tag.endswith("}Key") and v.text.endswith("-s_lc.fits")]
                templates[sector]=Path(key).name.replace(f"{tic:016d}","{:016d}")
            path=OUT/"fits"/Path(key).name
            if path.exists():return path
            r=session.get(old.runner.S3+"/"+key,timeout=60)
            r.raise_for_status()
            tmp=path.with_suffix(".part")
            tmp.write_bytes(r.content)
            h=fits.getheader(tmp)
            if h["TICID"]!=tic or h["SECTOR"]!=sector or len(r.content)%2880:raise ValueError("Identity or size mismatch")
            tmp.replace(path)
            return path
        except Exception:
            if attempt==3:raise
            time.sleep(attempt+0.1)


def main():
    (OUT/"fits").mkdir(exist_ok=True,parents=True)
    for path in (old.OUT/"fits").glob("*-s_lc.fits"):
        t,s,host,v=path.name.split("-",3)
        templates[int(s[1:])]=path.name.replace(host,"{:016d}")
    selected,dv,_=old.prepare()
    plan={r.uid:[i for i,b in enumerate(dv[r.uid]["tce_sectors"]) if b=="1"] for r in selected.itertuples()}
    (OUT/"sectors.json").write_text(json.dumps(plan))
    jobs=[(int(k.split("-")[0]),s) for k,sectors in plan.items() for s in sectors[1:]]
    errors={}
    with ThreadPoolExecutor(16) as pool:
        futures={pool.submit(get_file,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            try:f.result()
            except Exception as exc:errors[str(futures[f])]=str(exc)
            if i%50==0:print(i,len(errors),flush=True)
    (OUT/"download_errors.json").write_text(json.dumps(errors))
    print("Done",len(jobs),len(errors))

if __name__=="__main__":main()

