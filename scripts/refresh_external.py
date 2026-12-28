import requests,concurrent.futures as cf,json,datetime
from pathlib import Path
p=Path("artifacts/reports/external_v3")
cfg=json.loads((p.parent/'unseen_expansion_sources/retrieval.json').read_text())
cfg["queries"]["individual.csv"]="select pl_name,tic_id,pl_orbper,pl_tranmid,pl_trandur,disc_year from ps where tic_id is not null and tran_flag=1 and pl_tranmid is not null"
def fetch(pair):
 name,query=pair
 r=requests.get(cfg["endpoint"],params={"query":query,"format":"csv"},timeout=70)
 r.raise_for_status()
 assert b'pl_orbper' in r.content[:200]
 (p/name).write_bytes(r.content)
 print(name,len(r.content),flush=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,cfg["queries"].items()))
cfg['retrieved_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(p/'retrieval.json').write_text(json.dumps(cfg,indent=2))
