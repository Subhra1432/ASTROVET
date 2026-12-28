"""Expanded frozen evaluation using newly retrieved NASA confirmed-planet labels."""
import re
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate_unseen_eclipses as runner

ROOT=runner.ROOT
OUT=ROOT/"artifacts/reports/unseen_expanded"
SOURCES=ROOT/"artifacts/reports/unseen_expansion_sources"

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    old=json.loads((ROOT/"artifacts/reports/unseen_eclipse_pilot/freeze.json").read_text())
    excluded=set(old["excluded_hosts"])
    excluded.update(pd.read_csv(ROOT/"artifacts/reports/unseen_eclipse_pilot/selection.csv").target_id)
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
    unlab=pd.read_csv(ROOT/"artifacts/reports/centroid_comparison/nasa_unlabeled.csv")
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
    for path in sorted((runner.DATA/"raw/mast_tce_single_sector").glob("*.csv")):
        table=pd.read_csv(path,comment="#",low_memory=False)
        table=table[~table.ticid.isin(excluded)]
        for d in table.to_dict("records"):
            if not re.fullmatch(r"s\d{4}",str(d["sectors"])):continue
            event=runner.dv_candidate_id(d["ticid"],d["tce_plnt_num"],d["sectors"])
            if event not in cat.index:continue
            ref=cat.loc[event]
            period,epoch=d["tce_period"],d["tce_time0bt"]
            if not np.isfinite([period,epoch]).all() or period<=0:continue
            phase=abs((epoch-ref.tce_time0bk+period/2)%period-period/2)
            if abs(period/ref.tce_period-1)>.005 or phase>.08:continue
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
            elif event in negatives:label,name,source=negatives[event],event,"Published ExoMiner++ label"
            else:continue
            selected.append({"uid":event,"target_id":tic,"label":label,"reference_name":name,
                             "reference_source":source,"score":float(ref.score),
                             "sector":int(d["sectors"][1:]),"dv_verified":True,
                             "selection":hashlib.sha256(("unseen-expanded-v1-"+event).encode()).hexdigest()})
            dv[event]=d
    table=pd.DataFrame(selected)
    table["positive"]=table.label.isin(["CP","KP"])
    # One event per host, confirmed planet events take priority over other events.
    table=table.sort_values(["positive","selection"],ascending=[False,True]).drop_duplicates("target_id")
    eligible=table.copy()
    eligible.to_csv(OUT/"eligible.csv",index=False)
    table=pd.concat([table[table.positive].head(100),table[~table.positive].head(100)]).sort_values("selection")
    table.to_csv(OUT/"selection.csv",index=False)
    dv={k:dv[k] for k in table.uid}
    files={k:Path(v["path"]) for k,v in old["files"].items() if k!="selection"}
    files["selection"]=OUT/"selection.csv"
    frozen={"design":"New stars only; up to 100 confirmed or known planets and 100 reference negatives, one event per host, hash order independent of scores.",
            "excluded_hosts":sorted(excluded),"eligible_planets":int(eligible.positive.sum()),
            "selected":len(table),"positives":int(table.positive.sum()),
            "files":{k:{"path":str(p),"sha256":runner.digest(p)} for k,p in files.items()},
            "sources":{p.name:runner.digest(p) for p in (SOURCES/"confirmed_planets.csv",SOURCES/"archive_toi.csv")},
            "thresholds":json.loads(files["eclipse_policy"].read_text())}
    fp=OUT/"freeze.json"
    if fp.exists() and json.loads(fp.read_text())!=frozen:raise ValueError("Frozen expansion inputs changed")
    fp.write_text(json.dumps(frozen,indent=2))
    print("Eligible new planet hosts",int(eligible.positive.sum()),"negative hosts",int((~eligible.positive).sum()),flush=True)
    return table,dv,files

if __name__=="__main__":
    import sys
    runner.OUT=OUT
    runner.prepare=prepare
    if "--prepare-only" in sys.argv:prepare()
    else:runner.main()
