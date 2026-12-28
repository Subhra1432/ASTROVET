"""Frozen multi-sector test. Download DV with fetch_multisector_tables.py first."""
import re
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate_unseen_eclipses as runner

ROOT=runner.ROOT
RAW=ROOT/"artifacts/reports/unseen_multisector"
PREVIOUS=ROOT/"artifacts/reports/blind_signal_screen"
OUT=ROOT/"artifacts/reports/independent_500"
SOURCES=ROOT/"artifacts/reports/unseen_expansion_sources"

V2=ROOT/"artifacts/reports/expanded_vetting_v2"

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    old=json.loads((ROOT/"artifacts/reports/unseen_expanded/freeze.json").read_text())
    excluded=set(old["excluded_hosts"])
    excluded.update(pd.read_csv(ROOT/"artifacts/reports/unseen_expanded/selection.csv").target_id)
    excluded.update(pd.read_csv(V2/"training.csv").event.str.split("-").str[0].astype(int))
    excluded.update(pd.read_csv(V2/"validation.csv").iloc[:,0].str.split("-").str[0].astype(int))
    excluded.update(json.loads((PREVIOUS/"freeze.json").read_text())["excluded_hosts"])
    excluded.update(pd.read_csv(PREVIOUS/"selection.csv").target_id)
    # The NASA confirmed planet table provides ephemerides independently of ExoMiner++.
    planets=pd.read_csv(SOURCES/"confirmed_planets.csv")
    planets["host"]=pd.to_numeric(planets.tic_id.str.replace("TIC ","",regex=False),errors="coerce")
    planets=planets.dropna(subset=["host","pl_orbper","pl_tranmid"])
    planets=planets[~planets.host.isin(excluded)&(planets.pl_orbper>0)]
    byhost={int(k):v.to_dict("records") for k,v in planets.groupby("host")}
    toi=pd.read_csv(SOURCES/"archive_toi.csv")
    toi=toi[~toi.tid.isin(excluded)&toi.tfopwg_disp.isin(["CP","KP","FP","FA"])]
    bytoi={int(k):v.to_dict("records") for k,v in toi.groupby("tid")}
    labeled=pd.read_csv(ROOT/"artifacts/reports/centroid_comparison/nasa_labeled.csv")
    labeled=labeled[~labeled.target_id.isin(excluded)]
    unlab=pd.read_csv(ROOT/"artifacts/reports/centroid_comparison/nasa_unlabeled.csv",low_memory=False)
    unlab=unlab.rename(columns={"TCE ID":"uid","TIC ID":"target_id","Planet Number":"tce_plnt_num",
                               "ExoMiner Score":"score","Orbital Period [day]":"tce_period",
                               "Transit Epoch [BTJD]":"tce_time0bk"})
    unlab=unlab[~unlab.target_id.isin(excluded)]
    cat=pd.concat([labeled[["uid","target_id","score","tce_period","tce_time0bk"]],
                   unlab[["uid","target_id","score","tce_period","tce_time0bk"]]]).set_index("uid",verify_integrity=True)
    # Negative reference labels plus independently updated TOI dispositions.
    negatives=labeled[labeled.label.isin(["EB","NEB","FP","NTP","BD"])].set_index("uid").label.to_dict()
    selected=[]
    dv={}
    manifest=OUT/"tables.txt"
    if not manifest.exists():manifest.write_text("\n".join(sorted(p.name for p in (RAW/"dv").glob("*.csv"))))
    paths=[RAW/"dv"/name for name in manifest.read_text().splitlines()]
    for path in paths:
        run=path.name.split("_")[0].split("-",1)[1]
        table=pd.read_csv(path,comment="#",low_memory=False,dtype={"tce_sectors":str})
        table=table[~table.ticid.isin(excluded)]
        for d in table.to_dict("records"):
            sectors=[i for i,bit in enumerate(str(d["tce_sectors"])) if bit=="1"]
            start,end=[int(v[1:]) for v in run.split("-")]
            if len(sectors)<2 or min(sectors)<start or max(sectors)>end:continue
            event=runner.dv_candidate_id(d["ticid"],d["tce_plnt_num"],run)
            if event not in cat.index:continue
            if int(cat.loc[event,"target_id"])!=int(d["ticid"]):raise ValueError(event)
            ref=cat.loc[event]
            period,epoch=d["tce_period"],d["tce_time0bt"]
            if not np.isfinite([period,epoch]).all() or period<=0:continue
            phase=abs((epoch-ref.tce_time0bk+period/2)%period-period/2)
            if not (abs(period/ref.tce_period-1)<=.005 and phase<=.08 and 0<=ref.score<=1 and 0<d["tce_duration"]<period*24 and d["tce_depth"]>0):continue
            tic=int(d["ticid"])
            confirmations=[]
            for p in byhost.get(tic,[]):
                phase=abs((epoch-(p["pl_tranmid"]-2457000)+p["pl_orbper"]/2)%p["pl_orbper"]-p["pl_orbper"]/2)
                dur=p["pl_trandur"]/24 if pd.notna(p["pl_trandur"]) else .1
                if abs(period/p["pl_orbper"]-1)<=.005 and phase<=max(.08,dur):
                    confirmations.append(("CP",p["pl_name"],"NASA pscomppars"))
            dispos=[]
            for p in bytoi.get(tic,[]):
                pp=p["pl_orbper"];ee=p["pl_tranmid"]-2457000
                if not np.isfinite([pp,ee]).all() or pp<=0:continue
                phase=abs((epoch-ee+pp/2)%pp-pp/2)
                dur=p["pl_trandurh"]/24 if pd.notna(p["pl_trandurh"]) else .1
                if abs(period/pp-1)<=.005 and phase<=max(.08,dur):
                    dispos.append((p["tfopwg_disp"],str(p["toi"]),"NASA TOI"))
            positive=confirmations+[p for p in dispos if p[0] in ("CP","KP")]
            negative=[p for p in dispos if p[0] in ("FP","FA")]
            if positive and (negative or event in negatives):continue
            if len(confirmations)>1:continue
            if positive:label,name,source=positive[0]
            elif negative:label,name,source=negative[0]
            elif ref.name in negatives:label,name,source=negatives[event],event,"Published ExoMiner++ label"
            else:continue
            selected.append({"uid":event,"target_id":tic,"label":label,"reference_name":name,
                             "reference_source":source,"score":float(ref.score),
                             "sector":min(sectors),"observations":len(sectors),"dv_verified":True,
                             "selection":hashlib.sha256(("independent-500-v1-"+event).encode()).hexdigest()})
            dv[event]=d
    table=pd.DataFrame(selected)
    table["positive"]=table.label.isin(["CP","KP"])
    # One event per host, confirmed planet events take priority over other events.
    table=table.sort_values(["positive","selection"],ascending=[False,True]).drop_duplicates("target_id")
    eligible=table.copy()

    print("Eligible",len(eligible),eligible.label.value_counts().to_dict(),flush=True)
    positives=table[table.positive]
    table=pd.concat([positives,table[~table.positive].head(500-len(positives))]).sort_values("selection")
    assert len(table)==table.target_id.nunique()==500 and not set(table.target_id)&excluded
    files={k:Path(v["path"]) for k,v in old["files"].items() if k!="selection"}
    files.update(screen_v2=V2/"screen.cbm",policy_v2=V2/"policy.json",source=ROOT/"src/astrovet/models/signal_screen.py")
    prior=json.loads((PREVIOUS/"freeze.json").read_text())
    for k,p in files.items():
        assert runner.digest(p)==prior["files"][k]
    for name in ("models/pixel_review","models/repeat_screen","lightcurves/stitching","models/vetting_checks","models/pixel_vetting"):
        files[name]=ROOT/("src/astrovet/"+name+".py")
    files["predict"]=ROOT/"scripts/evaluate_stitched_310.py"
    files["first"]=ROOT/"scripts/evaluate_multisector_holdout.py"
    plan={r.uid:[i for i,b in enumerate(dv[r.uid]["tce_sectors"]) if b=="1"] for r in table.itertuples()}
    frozen={"excluded_hosts":sorted(excluded),"files":{k:runner.digest(p) for k,p in files.items()},
            "dv":{p.name:runner.digest(p) for p in paths},
            "selection":hashlib.sha256(table.to_csv(index=False).encode()).hexdigest(),
            "sectors":plan,"threshold":prior["threshold"],"reference_threshold":.5,
            "design":"All remaining matched CP/KP plus hash-selected multi-sector negatives. One event per new host, 500 total. First sector plus repeat screen, then pixel review. Review is not selected. Recall floor .9197. No threshold search."}
    assert frozen["dv"]==prior["dv"]
    fp=OUT/"freeze.json"
    if fp.exists() and json.loads(fp.read_text())!=frozen:raise ValueError("Frozen design changed")
    if not fp.exists():
        fp.write_text(json.dumps(frozen,indent=2))
        table.to_csv(OUT/"selection.csv",index=False)
    print("Frozen",table.label.value_counts().to_dict(),table.observations.sum(),flush=True)
    return table,{k:dv[k] for k in table.uid},files

if __name__=="__main__":prepare()

