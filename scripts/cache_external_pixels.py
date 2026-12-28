"""Reuse measured first-sector TPF evidence during the second pass."""
from pathlib import Path
import time,json,hashlib
p=Path(__file__).resolve().parents[1]/'artifacts/reports/external_v3'
plan=json.loads((p/'freeze.json').read_text())
for _ in range(90):
    for uid,sectors in plan['sectors'].items():
        s=sectors[0]
        dst=p/'evidence'/f'{uid}_{s}.json'
        src=p/f'{uid}_pixels.json'
        first=p/'scores'/f'{uid}.json'
        if dst.exists() or not src.exists() or not first.exists() or time.time()-src.stat().st_mtime<1:continue
        ev=json.loads(src.read_text())
        if ev['status']!='measured':continue
        tic=int(uid.split('-')[0])
        path,=(p/'fits').glob(f'*-s{s:04d}-{tic:016d}-*_lc.fits')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==json.loads(first.read_text())['sha256']
        dst.write_text(json.dumps(dict(uid=uid,tic=tic,sector=s,sha256=digest,**ev)))
    if (p/'gaia.csv').exists():break
    time.sleep(4)
