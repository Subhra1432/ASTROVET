from pathlib import Path
import requests,re,concurrent.futures as cf
base="https://archive.stsci.edu"
s=requests.get(base+'/tess/bulk_downloads/bulk_downloads_tce.html',timeout=30).text
def one(url):
 p=Path(__file__).resolve().parents[1]/'artifacts/reports/unseen_multisector/dv'/Path(url).name
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists(): return
 try:
  r=requests.get(base+url,timeout=80);r.raise_for_status()
  assert b'tce_period' in r.content[:50000]
  p.write_bytes(r.content);print(p.name,len(r.content),flush=True)
 except Exception as e:print(str(e))
with cf.ThreadPoolExecutor(6) as pool:
 list(pool.map(one,[url for url,a,b in re.findall(r'href="([^"]+?-s(\d+)-s(\d+)_dvr-tcestats.csv)"',s) if a!=b and int(b)<=65]))


