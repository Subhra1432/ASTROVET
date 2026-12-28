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
OUT=ROOT/"artifacts/reports/blind_signal_screen"
SOURCES=ROOT/"artifacts/reports/unseen_expansion_sources"

V2=ROOT/"artifacts/reports/expanded_vetting_v2"

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    old=json.loads((ROOT/"artifacts/reports/unseen_expanded/freeze.json").read_text())
    excluded=set(old["excluded_hosts"])
    excluded.update(pd.read_csv(ROOT/"artifacts/reports/unseen_expanded/selection.csv").target_id)
    excluded.update(pd.read_csv(V2/"training.csv").event.str.split("-").str[0].astype(int))
    excluded.update(pd.read_csv(V2/"validation.csv").iloc[:,0].str.split("-").str[0].astype(int))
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
                             "selection":hashlib.sha256(("multi-blind-v1-"+event).encode()).hexdigest()})
            dv[event]=d
    table=pd.DataFrame(selected)
    table["positive"]=table.label.isin(["CP","KP"])
    # One event per host, confirmed planet events take priority over other events.
    table=table.sort_values(["positive","selection"],ascending=[False,True]).drop_duplicates("target_id")
    eligible=table.copy()

    print("Eligible",len(eligible),eligible.label.value_counts().to_dict(),flush=True)
    table=pd.concat([table[table.positive].head(150),table[~table.positive].head(160)]).sort_values("selection")
    assert table.target_id.is_unique and not set(table.target_id)&excluded
    files={k:Path(v["path"]) for k,v in old["files"].items() if k!="selection"}
    for k,p in files.items():
        assert runner.digest(p)==old["files"][k]["sha256"]
    files.update(screen_v2=V2/"screen.cbm",policy_v2=V2/"policy.json",source=ROOT/"src/astrovet/models/signal_screen.py")
    frozen={"excluded_hosts":sorted(excluded),"files":{k:runner.digest(p) for k,p in files.items()},
            "dv":{p.name:runner.digest(p) for p in paths},
            "selection":hashlib.sha256(table.to_csv(index=False).encode()).hexdigest(),
            "threshold":json.loads(files["policy_v2"].read_text())["threshold"],"reference_threshold":.5,
            "design":"One event per new host. Multi-sector SPOC diagnostics and first contributing sector for LC/pixels. Fixed models. Compare F1, accuracy, precision and recall >= 0.9197."}
    if "--count" in sys.argv:return
    fp=OUT/"freeze.json"
    if fp.exists() and json.loads(fp.read_text())!=frozen:raise ValueError("Inputs changed")
    fp.write_text(json.dumps(frozen,indent=2))
    table.to_csv(OUT/"selection.csv",index=False)
    return table,{k:dv[k] for k in table.uid},files

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from astropy.io import fits
from astrovet.models.signal_screen import score_candidate
from astrovet.models.eclipse import eclipse_features

def fetch(row):
    (OUT/"fits").mkdir(exist_ok=True)
    files=list((OUT/"fits").glob(f"*-s{row.sector:04d}-{row.target_id:016d}-*_lc.fits"))
    if not files:
        import shutil
        for old in (RAW/"fits").glob(f"*-s{row.sector:04d}-{row.target_id:016d}-*_lc.fits"):
            try:
                if old.stat().st_size%2880==0 and old.stat().st_size>300000:
                    files.append(Path(shutil.copy(old,OUT/"fits")))
            except OSError:pass
    if len(files)==1:
        h=fits.getheader(files[0])
        if h["TICID"]==row.target_id and h["SECTOR"]==row.sector:return files[0]
    for attempt in range(3):
        try:return runner.retrieve(row)
        except Exception:
            if attempt==2:raise

def measure(row,path,d):
    cache=OUT/(row.uid+"_pixels.json")
    if cache.exists() and json.loads(cache.read_text())["status"]=="measured":return json.loads(cache.read_text())
    args=(d["tce_period"],d["tce_time0bt"],d["tce_duration"]/24)
    try:
        with runner.requests.Session() as session:
            pixels=runner.read_sparse_target_pixels(session,runner.tpf_url(path.name),path,row.target_id,row.sector,*args)
        ev=dict(runner.difference_image_checks(pixels,*args),status="measured")
    except Exception as exc:ev={"status":"unavailable","reason":str(exc)}
    cache.write_text(json.dumps(ev))
    return ev

def main():
    runner.OUT=OUT
    selected,dv,files=prepare()
    print("Frozen",len(selected),flush=True)
    paths={}
    errors=[]
    pixels={}
    pixel_pool=ThreadPoolExecutor(12)
    with ThreadPoolExecutor(12) as pool:
        jobs={pool.submit(fetch,r):r for r in selected.itertuples()}
        for job in as_completed(jobs):
            r=jobs[job]
            try:
                path=job.result()
                paths[r.uid]=path
                pixels[r.uid]=pixel_pool.submit(measure,r,path,dv[r.uid])
            except Exception as exc:errors.append([r.uid,"download",str(exc)])
            if (len(paths)+len(errors))%20==0:print("Files",len(paths),"errors",len(errors),flush=True)
    (OUT/"errors.json").write_text(json.dumps(errors))
    if "--fetch" not in sys.argv:evaluate(selected,dv,files,paths,pixels,errors)
    pixel_pool.shutdown()

from threadpoolctl import threadpool_limits
from astrovet.models.fusion import AstrovetFusionModel
from astrovet.models.centroid import centroid_features, CENTROID_FEATURE_NAMES, dv_candidate_id
from astrovet.models.dv_vetting import vetting_features
from astrovet.models.vetting_checks import light_curve_checks
from astrovet.models.eclipse import binary_evidence, eclipse_adjusted_score
from astrovet.models.eclipse_gaia import query_gaia
from astrovet.models.pixel_vetting import read_sparse_target_pixels, difference_image_checks, pixel_adjusted_score, tpf_url
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder
from astrovet.lightcurves.reader import read_tess_fits_lightcurve
from astrovet.lightcurves.quality import filter_quality_cadences
from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve
from astrovet.views.folding import extract_transit_views
from astrovet.physics.diagnostics import run_physics_diagnostics
from compare_catboost import summarize


def compute(selected,dv,files,paths):
    model=AstrovetFusionModel.load(files["model"])
    encoder=SelfSupervisedTransitEncoder.load_checkpoint(files["encoder"])
    cache=OUT/"scores"
    cache.mkdir(exist_ok=True)
    for row in selected.itertuples():
        target=cache/(row.uid+".json")
        if row.uid not in paths or target.exists():continue
        path=paths[row.uid]
        d=dv[row.uid]
        try:
            h=fits.getheader(path)
            assert h["TICID"]==row.target_id and h["SECTOR"]==row.sector
            with threadpool_limits(limits=1):
                raw=read_tess_fits_lightcurve(path)
                t,f,fe,q=filter_quality_cadences(raw.time,raw.flux,raw.flux_err,raw.quality)
                p,e,dur=d["tce_period"],d["tce_time0bt"],d["tce_duration"]
                norm=segment_and_normalize_lightcurve(t,f,fe,ephemeris_period_days=p,ephemeris_epoch_btjd=e,ephemeris_duration_hours=dur)
                primary,full,odd,even,stamps=extract_transit_views(norm.time,norm.flux_detrended,norm.flux_err_norm,p,e,dur)
                diag,_=run_physics_diagnostics(primary,full,stamps,norm.time,norm.flux_detrended,norm.flux_err_norm,p,e,dur,d["tce_depth"],periodogram_results={})
                emb=encoder.encode(primary.flux.reshape(1,-1))[0]
                vec,names=model.build_feature_vector(None,diag,emb)
                values={name:value for name,value in zip(names,vec) if not name.startswith("baseline_")}
                values.update(zip(CENTROID_FEATURE_NAMES,centroid_features(d)))
                values.update(vetting_features(d,tuple(model.provenance["spoc_dv_vetting_groups"])))
                values.update(light_curve_checks(path,d))
                matrix=np.array([[values[n] for n in model.feature_names]],dtype=np.float32)
                score=float(model.calibrator.calibrate_batch(model.classifier.predict_proba(matrix)[:,1])[0])
                if int(d["ticid"])!=row.target_id or str(d["tce_sectors"])[row.sector]!="1":
                    raise ValueError("Inconsistent sector membership")
                with fits.open(path,memmap=False) as hdus:
                    tab=hdus[1].data
                    valid=tab["QUALITY"]==0
                    offset=float(hdus[1].header["BJDREFI"])-2457000+float(hdus[1].header.get("BJDREFF",0))
                    eb=eclipse_features(tab["TIME"][valid].astype(float)+offset,tab["PDCSAP_FLUX"][valid].astype(float),p,e,dur,d["tce_depth"])
                eb.update(vetting_features(d,("eclipse",)))
            target.write_text(json.dumps(dict(base=score,features=eb,RA_OBJ=h["RA_OBJ"],DEC_OBJ=h["DEC_OBJ"],
                                              sha256=runner.digest(path))))
        except Exception as error:
            print("Error",row.uid,repr(error),flush=True)


def evaluate(selected,dv,files,paths,pixels,errors):
    compute(selected,dv,files,paths)
    policy=json.loads(files["pixel_policy"].read_text())
    table=selected.set_index("uid").copy()
    missing=[e for e in table.index if not (OUT/"scores"/(e+".json")).exists()]
    if missing:raise ValueError(f"Missing scores {missing}")
    results={e:json.loads((OUT/"scores"/(e+".json")).read_text()) for e in table.index}
    positions=pd.DataFrame.from_dict(results,orient="index")[["RA_OBJ","DEC_OBJ"]]
    def gaia(i):
        batch=positions.iloc[i:i+10]
        cache=OUT/f"gaia_{i}.csv"
        if cache.exists():return pd.read_csv(cache,index_col=0,dtype={"Source":"string"})
        try:
            data=query_gaia(batch)
            data.to_csv(cache)
            return data
        except Exception as exc:
            errors.append([i,"gaia",str(exc)])
            return pd.DataFrame(index=batch.index)
    with ThreadPoolExecutor(4) as pool:
        g=pd.concat(pool.map(gaia,range(0,len(table),10))).loc[table.index]
    g.to_csv(OUT/"gaia.csv")
    print("Gaia matches",g.Source.count(),flush=True)
    for event in table.index:
        r=results[event]
        assert runner.digest(paths[event])==r["sha256"]
        ev=pixels[event].result()
        pixel=pixel_adjusted_score(r["base"],ev,policy)
        adjusted=eclipse_adjusted_score(pixel,binary_evidence(r["features"],g.loc[event].to_dict()))
        final,accepted=score_candidate(V2,adjusted,dv[event])
        table.loc[event,["base","pixel","gaia","updated","pixel_status","fits_sha256"]]=[
            r["base"],pixel,adjusted,final,ev["status"],r["sha256"]]
    freeze=json.loads((OUT/"freeze.json").read_text())
    assert all(runner.digest(p)==freeze["files"][key] for key,p in files.items())
    y=table.positive.astype(int).to_numpy()
    assert len(table)==310 and y.sum()==150 and table.target_id.is_unique
    assert np.isfinite(table[["score","updated"]].to_numpy(float)).all()
    metrics={}
    for name,col,cut in [("ASTROVET","updated",freeze["threshold"]),("ExoMiner++","score",.5)]:
        v=summarize(y,table[col].to_numpy(float),cut)
        v["accuracy"]=(v["tp"]+v["tn"])/len(table)
        v["meets_floor"]=v["recall"]>=.9197
        table[name+"_positive"]=table[col]>=cut
        metrics[name]=v
    table.to_csv(OUT/"predictions.csv")
    table[table.positive!=table.ASTROVET_positive].to_csv(OUT/"errors_by_candidate.csv")
    report=dict(n=len(table),labels=table.label.value_counts().to_dict(),metrics=metrics,
                gaia_matches=int(g.Source.count()),pixels=table.pixel_status.value_counts().to_dict(),errors=errors)
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    if "--finish" in sys.argv:
        import time
        from concurrent.futures import Future
        selected,dv,files=prepare()
        paths,pixels={},{}
        for r in selected.itertuples():
            paths[r.uid]=next((OUT/"fits").glob(f"*-s{r.sector:04d}-{r.target_id:016d}-*_lc.fits"))
            cache=OUT/(r.uid+"_pixels.json")
            pixels[r.uid]=Future()
            evidence=json.loads(cache.read_text())
            if any(key in evidence.get("reason","").lower() for key in ("connection", "timed out", "timeout", "server error", "https", "aborted")):
                for _ in range(2):
                    evidence=measure(r,paths[r.uid],dv[r.uid])
                    if evidence["status"]=="measured":break
            pixels[r.uid].set_result(evidence)
        evaluate(selected,dv,files,paths,pixels,[])
    elif "--compute" in sys.argv:
        import time
        selected,dv,files=prepare()
        for _ in range(100):
            paths={r.uid:p for r in selected.itertuples() for p in (OUT/"fits").glob(f"*-s{r.sector:04d}-{r.target_id:016d}-*_lc.fits")
                   if p.stat().st_size>300000 and p.stat().st_size%2880==0}
            compute(selected,dv,files,paths)
            print("Computed",len(list((OUT/"scores").glob("*.json"))),flush=True)
            if len(paths)==len(selected) or (OUT/"errors.json").exists():break
            time.sleep(6)
    elif "--gaia" in sys.argv:
        import time
        selected=pd.read_csv(OUT/"selection.csv").set_index("uid")
        for i in range(0,len(selected),10):
            paths={k:OUT/"scores"/(k+".json") for k in selected.index[i:i+10]}
            cache=OUT/f"gaia_{i}.csv"
            if cache.exists():continue
            while not all(p.exists() and p.stat().st_size for p in paths.values()):
                if (OUT/"errors.json").exists():break
                time.sleep(3)
            if not all(p.exists() for p in paths.values()):continue
            positions=pd.DataFrame.from_dict({k:json.loads(p.read_text()) for k,p in paths.items()},orient="index")
            try:
                data=query_gaia(positions)
                data.to_csv(cache)
                print(i,data.Source.count(),flush=True)
            except Exception as exc:print(exc,flush=True)
    else:main()

