"""Cross-check the same pixel measurements on the older 310-event benchmark."""
import json
import pandas as pd
from concurrent.futures import ThreadPoolExecutor,as_completed
import evaluate_multisector_holdout as old
from collect_pixel_confirmation import measure,CACHE

def main():
    selected,dv,_=old.prepare()
    root=old.OUT.parent/"stitched_310"
    table=pd.read_csv(root/"comparison.csv",index_col="uid")
    jobs=[]
    for uid,r in table[table.combined].iterrows():
        entry=json.loads((root/"scores"/(uid+".json")).read_text())
        for sec in entry["sectors"]:
            s=sec["sector"]
            if not sec["transit_points"]:continue
            name,=[n for n in entry["hashes"] if f"-s{s:04d}-{r.target_id:016d}-" in n]
            path=(old.OUT if s==r.sector else root)/"fits"/name
            digest=entry["hashes"][name]
            assert old.runner.digest(path)==digest
            if s==r.sector:
                ev=json.loads((old.OUT/(uid+"_pixels.json")).read_text())
                (CACHE/f"{uid}_{s}.json").write_text(json.dumps(dict(uid=uid,tic=r.target_id,sector=s,sha256=digest,**ev)))
            else:
                jobs.append((uid,r.target_id,s,dv[uid],digest,path))
    print("Jobs",len(jobs),flush=True)
    with ThreadPoolExecutor(16) as pool:
        for i,f in enumerate(as_completed([pool.submit(measure,j) for j in jobs]),1):
            f.result()
            if i%50==0:print(i,flush=True)

if __name__=="__main__":main()

