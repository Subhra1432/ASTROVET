"""Replay frozen policy. No label, baseline score or ID enters the classifier."""
from external_v3 import OUT,ROOT,runner,json,pd,np,Path
import score_independent_500 as pipe
import prepare_independent_500 as prep
import evaluate_multisector_holdout as old
import collect_pixel_confirmation as cp
from astrovet.models.sector_verification import verify_shortlist,corroborated_screen
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import time
old.OUT=prep.OUT=pipe.OUT=OUT
cp.CACHE=OUT/'evidence'
cp.CACHE.mkdir(exist_ok=True)
cache=OUT/'paired'
cache.mkdir(exist_ok=True)
plan=json.loads((OUT/'freeze.json').read_text())
files={k:Path(v) for k,v in plan['files'].items()}
for k,p in files.items():assert runner.digest(p)==plan['hashes'][k]
for k,h in plan['inputs'].items():assert runner.digest(OUT/k)==h
assert runner.digest(ROOT/'src/astrovet/models/sector_verification.py')==plan['verification']
frame=pd.read_csv(OUT/'selection.csv',float_precision='round_trip')
assert frame.target_id.is_unique and set(frame.target_id).isdisjoint(plan['excluded_hosts'])
dv=json.loads((OUT/'events.json').read_text())
for r in frame.itertuples():
    if not r.multi:
        assert dv[r.uid]['sectors']==f's{r.sector:04d}'
        dv[r.uid]['tce_sectors']='0'*r.sector+'1'
frame['partial_mask']=[r.multi and int(r.uid.split('-')[-1])>=len(dv[r.uid]['tce_sectors']) and len(dv[r.uid]['tce_sectors'])==80 for r in frame.itertuples()]
def paths(r):
    return [next((OUT/'fits').glob(f'*-s{s:04d}-{r.target_id:016d}-*_lc.fits'),None) for s in plan['sectors'][r.uid]]
def batch_ready(batch):
    while not (OUT/'download_errors.json').exists() and not all(paths(r)[0] for r in batch.itertuples()):time.sleep(3)
def prepare():
    with ThreadPoolExecutor(14) as px,ThreadPoolExecutor(4) as stars:
        tasks=[];groups=[]
        for i in range(0,len(frame),10):
            batch=frame.iloc[i:i+10]
            batch_ready(batch)
            tasks.extend(px.submit(prep.measure,r,dv[r.uid]) for r in batch.itertuples())
            groups.append(stars.submit(prep.gaia,i,batch))
            first={r.uid:paths(r)[0] for r in batch.itertuples()}
            old.compute(batch,dv,files,{k:v for k,v in first.items() if v})
            print('prepared',i+len(batch),flush=True)
        g=pd.concat([j.result() for j in groups]).loc[frame.uid]
        g.to_csv(OUT/'gaia.csv')
        print('Gaia',g.Source.count(),'pixels',sum(j.result()=='measured' for j in tasks),flush=True)
def score():
    model=old.AstrovetFusionModel.load(files['model'])
    encoder=old.SelfSupervisedTransitEncoder.load_checkpoint(files['encoder'])
    policy=json.loads(files['pixel_policy'].read_text())
    g=pd.read_csv(OUT/'gaia.csv',index_col=0,dtype={'Source':'string'})
    errors={}; rows=[]
    with ThreadPoolExecutor(14) as pool,threadpool_limits(limits=1):
        tasks=[]
        for r in frame.itertuples():
            uid=r.uid; ps=paths(r); d=dv[uid]; star=g.loc[uid].to_dict()
            if not all(ps) or not (OUT/'scores'/f'{uid}.json').exists():
                errors[uid]='Missing sector or first score';continue
            fp=cache/f'{uid}.json'
            if not fp.exists():
                entry=pipe.score_one(r,ps,d,star,policy,model,encoder,plan['threshold'])
                fp.write_text(json.dumps(entry,default=float))
            entry=json.loads(fp.read_text())
            assert [s['sector'] for s in entry['sectors']]==plan['sectors'][uid]
            for p in ps:assert runner.digest(p)==entry['hashes'][p.name]
            if entry['route']=='selected':
                for s,p in zip(entry['sectors'],ps):
                    if s['transit_points']:
                        tasks.append(pool.submit(cp.measure,(uid,r.target_id,s['sector'],d,entry['hashes'][p.name],p)))
            if r.Index%20==0:print('scored',r.Index,len(tasks),flush=True)
        for t in tasks:t.result()
    for r in frame.itertuples():
        uid=r.uid
        if uid in errors:continue
        entry=json.loads((cache/f'{uid}.json').read_text())
        route=entry['route']; detail={}
        if route=='selected':
            evidence=[]
            for sec,p in zip(entry['sectors'],paths(r)):
                if not sec['transit_points']:continue
                s=sec['sector']
                ev=json.loads((cp.CACHE/f'{uid}_{s}.json').read_text())
                assert (ev['tic'],ev['sector'],ev['sha256'],ev['uid'])==(r.target_id,s,entry['hashes'][p.name],uid)
                evidence.append(ev)
            star=g.loc[uid].to_dict(); d=dv[uid]
            detail=verify_shortlist(evidence,entry['checks'],d['tce_robstat'],star)
            detail.update(corroborated_screen(detail,entry['checks'],d,star))
            route=detail['corroborated']
        rows.append(dict(uid=uid,route=route,automatic=route=='selected',**{k:entry[k] for k in ('first','stitched','gaia_match','pixel_status','reason')},**detail))
    x=frame.merge(pd.DataFrame(rows),on='uid',validate='1:1')
    x.to_csv(OUT/'predictions.csv',index=False)
    frame[frame.uid.isin(errors)].to_csv(OUT/'unavailable.csv',index=False)
    stats={'unavailable':errors}
    for name,t in [('multi',x[x.multi]),('multi_untruncated',x[x.multi&~x.partial_mask]),('single',x[~x.multi]),('combined',x),('matched',x[x.paired]),('matched_multi',x[x.paired&x.multi]),('matched_single',x[x.paired&~x.multi])]:
        info=dict(n=len(t),reviews=int((t.route=='review').sum()),labels=t.label.value_counts().to_dict())
        if t.positive.nunique()==2:
            info['astrovet']=pipe.classification(t.positive,t.automatic)
            if t.paired.all():info['exominer']=pipe.classification(t.positive,t.score>=.5)
        stats[name]=info
        print(name,len(t),[(k,v['tp'],v['fp'],v['tn'],v['fn']) for k,v in info.items() if k in ('astrovet','exominer')])
    (OUT/'results.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    if not (OUT/'gaia.csv').exists():prepare()
    while not (OUT/'download_errors.json').exists():time.sleep(3)
    score()
