"""Fresh archive evaluation, disjoint by TIC. Run once before scoring."""
from independent_500 import *
OUT=ROOT/'artifacts/reports/external_v3'
BASE=OUT.parent/'independent_500'
def prepare():
    prior=json.loads((BASE/'freeze.json').read_text())
    excluded=set(prior['excluded_hosts'])|set(pd.read_csv(BASE/'selection.csv').target_id)
    for ids in json.loads((runner.DATA/'labels/planet_cohort/planet_ssl_host_split_manifest.json').read_text())['metadata']['host_ids_by_split'].values():
        excluded.update(map(int,ids))
    planets=pd.concat([pd.read_csv(OUT/n) for n in ('confirmed_planets.csv','individual.csv')])
    planets['tid']=pd.to_numeric(planets.tic_id.str.replace('TIC ','',regex=False),errors='coerce')
    planets['tfopwg_disp']='CP'
    planets['toi']=planets.pl_name
    planets['pl_trandurh']=planets.pl_trandur
    toi=pd.read_csv(OUT/'archive_toi.csv')
    refs=pd.concat([planets,toi[toi.tfopwg_disp.isin(['CP','KP','FP','FA'])]]).dropna(subset=['tid','pl_orbper','pl_tranmid'])
    refs=refs[~refs.tid.isin(excluded)&(refs.pl_orbper>0)]
    by={int(k):list(v.itertuples()) for k,v in refs.groupby('tid')}
    catdir=OUT.parent/'centroid_comparison'
    labeled=pd.read_csv(catdir/'nasa_labeled.csv')
    other=pd.read_csv(catdir/'nasa_unlabeled.csv',low_memory=False).rename(columns={'TCE ID':'uid','TIC ID':'target_id','ExoMiner Score':'score','Orbital Period [day]':'tce_period','Transit Epoch [BTJD]':'tce_time0bk'})
    cols=['uid','target_id','score','tce_period','tce_time0bk']
    cat=pd.concat([labeled[cols],other[cols]]).set_index('uid',verify_integrity=True).to_dict('index')
    neg=labeled[labeled.label.isin(['EB','NEB','FP','NTP','BD'])&~labeled.target_id.isin(excluded)].set_index('uid').label.to_dict()
    paths=sorted(p for folder in (RAW/'dv',OUT/'dv',runner.DATA/'raw/mast_tce_single_sector') for p in folder.glob('*_dvr-tcestats.csv'))
    rows=[]; dv={}; sectors={}
    for path in paths:
        a,b=[int(n[1:]) for n in path.name.split('_')[0].split('-')[1:]]
        t=pd.read_csv(path,comment='#',low_memory=False,dtype={'tce_sectors':str})
        for idx,r in t[~t.ticid.isin(excluded)].iterrows():
            tic=int(r.ticid)
            uid=f'{tic}-{int(r.tce_plnt_num)}-S{a}'+(f'-{b}' if a!=b else '')
            if tic not in by and (uid not in neg or a==b):continue
            ss=[i for i,c in enumerate(str(r.tce_sectors)) if c=='1'] if a!=b else [a]
            if a!=b and (len(ss)<2 or min(ss)<a or max(ss)>b):continue
            p,e=r.tce_period,r.tce_time0bt
            if not (np.isfinite([p,e,r.tce_depth]).all() and 0<r.tce_duration<12*p and r.tce_depth>0):continue
            def match(period,epoch,width):
                return period>0 and abs(p/period-1)<=.005 and abs((e-epoch+period/2)%period-period/2)<=width
            ref=cat.get(uid)
            paired=bool(ref and ref['target_id']==tic and match(ref['tce_period'],ref['tce_time0bk'],.08) and 0<=ref['score']<=1)
            hits=[x for x in by.get(tic,[]) if match(x.pl_orbper,x.pl_tranmid-2457000,max(.08,x.pl_trandurh/24))]
            pos=[x for x in hits if x.tfopwg_disp in ('CP','KP')]
            if pos and (uid in neg or len(pos)!=len(hits) or len({x.pl_name for x in pos if pd.notna(x.pl_name)})>1):continue
            if hits:label,name=hits[0].tfopwg_disp,hits[0].toi
            elif paired and uid in neg:label,name=neg[uid],'catalog'
            else:continue
            key=hashlib.sha256(('external-v3-'+uid).encode()).hexdigest()
            if not hits and int(key[:4],16)>2500:continue
            rows.append(dict(uid=uid,target_id=tic,label=label,positive=bool(pos),reference=name,paired=paired,score=ref['score'] if paired else None,sector=ss[0],observations=len(ss),multi=a!=b,key=key))
            dv[uid]=r.to_dict();sectors[uid]=ss
    t=pd.DataFrame(rows).sort_values(['positive','multi','paired','key'],ascending=[False,False,False,True]).drop_duplicates('target_id')
    print(t.groupby(['multi','paired','label']).size(),flush=True)
    selected=pd.concat([t[t.positive],t[~t.positive].groupby(['multi','paired']).head(40)]).sort_values('key')
    print(selected[selected.positive&selected.paired][['uid','reference']].head(),len(selected),selected.observations.sum(),flush=True)
    old=json.loads((OUT.parent/'unseen_expanded/freeze.json').read_text())
    files={k:Path(v['path']) for k,v in old['files'].items() if k!='selection'}
    files.update(screen_v2=V2/'screen.cbm',policy_v2=V2/'policy.json',source=ROOT/'src/astrovet/models/signal_screen.py')
    for k,p in files.items():assert runner.digest(p)==prior['files'][k],k
    verifier=ROOT/'src/astrovet/models/sector_verification.py'
    assert runner.digest(verifier)=='fe8c6e1b5f236c102a582b38bfeeda9f8692a8d4957c78b5736e38f3f6991d51'
    payload={'selection.csv':selected.to_csv(index=False),'events.json':json.dumps({k:dv[k] for k in selected.uid},default=str)}
    plan=dict(excluded_hosts=sorted(excluded),threshold=prior['threshold'],reference_threshold=.5,sectors={k:sectors[k] for k in selected.uid},files={k:str(v) for k,v in files.items()},hashes={k:runner.digest(v) for k,v in files.items()},verification=runner.digest(verifier),inputs={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()},design='All eligible new positives, up to 40 hash-selected negatives per sector and pairing group. Report separately. Review counts as nonselection.')
    payload['freeze.json']=json.dumps(plan,indent=2)
    for k,v in payload.items():
        if (OUT/k).exists():assert (OUT/k).read_bytes()==v.encode()
        else:(OUT/k).write_bytes(v.encode())
if __name__=='__main__':prepare()
