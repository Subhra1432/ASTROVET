"""Retrieve and verify the frozen observations, first sectors first."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import fetch_stitched_sectors as fetch
from independent_500 import OUT, PREVIOUS


def main():
    fetch.OUT=OUT
    (OUT/"fits").mkdir(exist_ok=True)
    for folder in (PREVIOUS, PREVIOUS.parent/"stitched_310"):
        for p in (folder/"fits").glob("*-s_lc.fits"):
            t,s,host,v=p.name.split("-",3)
            fetch.templates[int(s[1:])]=p.name.replace(host,"{:016d}")
    plan=json.loads((OUT/"freeze.json").read_text())["sectors"]
    jobs=[(int(k.split("-")[0]),v[0]) for k,v in plan.items()]
    jobs.extend((int(k.split("-")[0]),s) for k,v in plan.items() for s in v[1:])
    errors={}
    with ThreadPoolExecutor(24) as pool:
        futures={pool.submit(fetch.get_file,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            try:f.result()
            except Exception as exc:errors[str(futures[f])]=str(exc)
            if i%100==0:print(i,len(errors),flush=True)
    (OUT/"download_errors.json").write_text(json.dumps(errors))
    print("Done",len(jobs),len(errors))

if __name__=="__main__":main()

