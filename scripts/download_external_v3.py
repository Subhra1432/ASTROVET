from external_v3 import OUT,BASE,json
import fetch_stitched_sectors as fetch
from concurrent.futures import ThreadPoolExecutor,as_completed
fetch.OUT=OUT
(OUT/'fits').mkdir(exist_ok=True)
for folder in (BASE,BASE.parent/'stitched_310',OUT):
    for p in (folder/'fits').glob('*-s_lc.fits'):
        t,s,host,v=p.name.split('-',3)
        fetch.templates[int(s[1:])]=p.name.replace(host,"{:016d}")
plan=json.loads((OUT/'freeze.json').read_text())
jobs=[(int(k.split('-')[0]),s) for k,v in plan['sectors'].items() for s in v]
errors={}
with ThreadPoolExecutor(20) as pool:
    fs={pool.submit(fetch.get_file,j):j for j in jobs}
    for i,f in enumerate(as_completed(fs)):
        try:f.result()
        except Exception as exc:errors[str(fs[f])]=str(exc)
        if i%50==0:print(i,len(errors),flush=True)
(OUT/'download_errors.json').write_text(json.dumps(errors))
print('finished',len(errors))
