"""Fetch earliest contributing SPOC sector for shortlisted events, independent of file availability."""
from train_feedback import OUT,R,pd,np,json,GroupShuffleSplit,baseline
from train_archive_screen import ROOT
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import re
import fetch_stitched_sectors as fetch

DEST=R/'raw_feedback_v7'
def prepare():
    DEST.mkdir(exist_ok=True)
    d=pd.read_pickle(OUT/'training.pkl')
    cat=pd.read_csv(R/'centroid_comparison/nasa_labeled.csv',index_col='uid').loc[d.index]
    assert cat.target_id.eq(d.ticid).all()
    d['ruwe']=cat.ruwe
    tv,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=8901).split(d,groups=d.ticid))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=413).split(d.iloc[tv],groups=d.ticid.iloc[tv]))
    d['split']='train'
    d.loc[d.index[tv[b]],'split']='val'
    d.loc[d.index[test],'split']='test'
    assert d.groupby('ticid').split.nunique().max()==1
    oof=pd.read_csv(R/'feedback_v6/training_feedback.csv',index_col=0)
    assert oof.index.equals(d.index[tv[a]])
    d['gate']=oof.prob
    for split in ['val','test']:
        part=d[d.split==split]
        pred=baseline(R/'archive_screen_v5',part.drop(columns=['positive','gate','split']))
        d.loc[part.index,'gate']=pred.score
    assert d.gate.between(0,1).all()
    d[['split','gate']].to_csv(DEST/'gate.csv')
    target=d[d.gate>=.01]
    sectors={}
    for folder in [R/'unseen_multisector/dv',ROOT.parent/'ASTROVET_data/raw/mast_tce_single_sector']:
        for path in folder.glob('*_dvr-tcestats.csv'):
            a,b=[int(n[1:]) for n in path.name.split('_')[0].split('-')[1:]]
            if b>67:continue
            t=pd.read_csv(path,comment='#',usecols=['ticid','tce_plnt_num','tce_sectors'],dtype={'tce_sectors':str})
            for row in t.itertuples():
                uid=f'{row.ticid}-{row.tce_plnt_num}-S{a}'+(f'-{b}' if a!=b else '')
                if uid not in target.index:continue
                s=a if a==b else str(row.tce_sectors).find('1')
                if a<=s<=b:sectors[uid]=s
    jobs={(int(target.at[k,'ticid']),s) for k,s in sectors.items()}
    fetch.OUT=DEST
    (DEST/'fits').mkdir(exist_ok=True)
    paths={}
    for root in [ROOT.parent/'ASTROVET_data/raw',R]:
        for f in root.rglob('*-s_lc.fits'):
            match=re.search(r'(tess\d+-s(\d+)-(\d+)-\d+-s_lc.fits)$',f.name)
            if not match:continue
            s=int(match[2])
            fetch.templates[s]=match[1].replace(match[3],'{:016d}')
            paths[int(match[3]),s]=f
    print('Selected',len(target),'mapped',len(sectors),'download',len(jobs-paths.keys()),flush=True)
    def save():
        records={k:dict(sector=s,path=str(paths[int(target.at[k,'ticid']),s])) for k,s in sectors.items() if (int(target.at[k,'ticid']),s) in paths}
        tmp=DEST/'paths.tmp'
        tmp.write_text(json.dumps(records))
        tmp.replace(DEST/'paths.json')
    save()
    with ThreadPoolExecutor(18) as pool:
        tasks={pool.submit(fetch.get_file,j):j for j in sorted(jobs-paths.keys())}
        for i,t in enumerate(as_completed(tasks),1):
            try:paths[tasks[t]]=t.result()
            except Exception as ex:print(tasks[t],str(ex)[:100])
            if i%100==0:save();print(i,flush=True)
    save()
    print('missing',len(jobs-paths.keys()))
if __name__=='__main__':prepare()
