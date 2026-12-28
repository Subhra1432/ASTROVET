"""Frozen pilot on new hosts using published ExoMiner++ labels and scores."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from threadpoolctl import threadpool_limits
from astrovet.models.fusion import AstrovetFusionModel
from astrovet.models.centroid import centroid_features, CENTROID_FEATURE_NAMES, dv_candidate_id
from astrovet.models.dv_vetting import vetting_features
from astrovet.models.vetting_checks import light_curve_checks
from astrovet.models.eclipse import read_eclipse_features, binary_evidence, eclipse_adjusted_score
from astrovet.models.eclipse_gaia import query_gaia
from astrovet.models.pixel_vetting import read_sparse_target_pixels, difference_image_checks, pixel_adjusted_score, tpf_url
from astrovet.ssl.neural_encoder import SelfSupervisedTransitEncoder
from astrovet.lightcurves.reader import read_tess_fits_lightcurve
from astrovet.lightcurves.quality import filter_quality_cadences
from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve
from astrovet.views.folding import extract_transit_views
from astrovet.physics.diagnostics import run_physics_diagnostics
from compare_catboost import summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "ASTROVET_data"
OUT = ROOT / "artifacts/reports/unseen_eclipse_pilot"
S3 = "https://stpubdata.s3.us-east-1.amazonaws.com"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    split = DATA / "labels/planet_cohort/planet_ssl_host_split_manifest.json"
    used = set(sum(json.loads(split.read_text())["metadata"]["host_ids_by_split"].values(), []))
    # Also exclude stars already shown in saved dashboard results and reports.
    for p in (ROOT/"artifacts/reports").glob("*_report.md"):
        try:
            used.add(int(p.name.split("-")[0]))
        except ValueError:
            pass
    for p in (ROOT/"artifacts/reports").glob("*/run_summary.json"):
        try:
            used.add(int(json.loads(p.read_text())["candidate_id"].split("-")[0]))
        except (ValueError, KeyError):
            pass
    nasa = pd.read_csv(ROOT/"artifacts/reports/centroid_comparison/nasa_labeled.csv")
    nasa = nasa[~nasa.target_id.isin(used) & nasa.uid.str.match(r"^\d+-\d+-S\d+$")].copy()
    nasa["sector"] = nasa.uid.str.extract(r"-S(\d+)$").astype(int)
    # Stable random ordering, independent of model score.
    nasa["selection"] = nasa.uid.map(lambda s: hashlib.sha256(("unseen-v1-"+s).encode()).hexdigest())
    nasa = nasa.sort_values("selection").drop_duplicates("target_id")
    positive = nasa[nasa.label.isin(["CP","KP"])]
    negative = nasa[nasa.label.isin(["EB","NEB","FP","NTP","BD"])].head(30)
    selected = pd.concat([positive, negative]).sort_values("selection")
    # Original cached raw SPOC statistics must identify the event and timing.
    records = {}
    for sector, group in selected.groupby("sector"):
        files = sorted((DATA/"raw/mast_tce_single_sector").glob(f"*-s{sector:04d}-s{sector:04d}_dvr-tcestats.csv"))
        if len(files) != 1:
            continue
        table = pd.read_csv(files[0],comment="#",low_memory=False)
        for row in group.itertuples():
            match = table[(table.ticid==row.target_id)&(table.tce_plnt_num==row.tce_plnt_num)]
            if len(match)!=1:
                continue
            d=match.iloc[0].to_dict()
            phase=abs((d["tce_time0bt"]-row.tce_time0bk+d["tce_period"]/2)%d["tce_period"]-d["tce_period"]/2)
            if abs(d["tce_period"]/row.tce_period-1)>.005 or phase>.08:
                continue
            if dv_candidate_id(d["ticid"],d["tce_plnt_num"],d["sectors"]) != row.uid:
                continue
            records[row.uid] = d
    selected["dv_verified"] = selected.uid.isin(records)
    selected.to_csv(OUT/"selection.csv",index=False)
    files = {
        "model": ROOT/"artifacts/reports/event_vetting_comparison/fusion_catboost_event_vetting.joblib",
        "encoder": ROOT/"artifacts/models/ssl_encoder_trainhosts_v1.npz",
        "pixel_policy": ROOT/"artifacts/reports/pixel_vetting/pixel_policy.json",
        "eclipse_policy": ROOT/"artifacts/reports/eclipse_vetting/eclipse_policy.json",
        "screen": ROOT/"src/astrovet/models/eclipse.py",
        "selection": OUT/"selection.csv",
    }
    freeze = {"design":"New host pilot, one event per star, up to 30 negatives and all unused CP/KP hosts. No retraining.",
              "recall_floor":126/137,"files":{k:{"path":str(p),"sha256":digest(p)} for k,p in files.items()},
              "excluded_hosts":sorted(used), "selected":len(selected), "verified":len(records),
              "thresholds":json.loads(files["eclipse_policy"].read_text())}
    path=OUT/"freeze.json"
    if path.exists() and json.loads(path.read_text()) != freeze:
        raise ValueError("Frozen evaluation inputs changed")
    path.write_text(json.dumps(freeze,indent=2))
    return selected, records, files

def retrieve(row):
    cache=OUT/"fits"
    cache.mkdir(exist_ok=True)
    sector,tic=int(row.sector),int(row.target_id)
    prefix=f"tess/public/tid/s{sector:04d}/"+"/".join(f"{tic:016d}"[i:i+4] for i in range(0,16,4))+"/"
    r=requests.get(S3,params={"list-type":"2","prefix":prefix},timeout=30)
    r.raise_for_status()
    keys=[v.text for v in ET.fromstring(r.content).iter() if v.tag.endswith("}Key") and v.text.endswith("-s_lc.fits")]
    if len(keys)!=1:
        raise ValueError("Expected one SPOC two-minute product")
    path=cache/Path(keys[0]).name
    if not path.exists():
        r=requests.get(S3+"/"+keys[0],timeout=50)
        r.raise_for_status()
        path.write_bytes(r.content)
    h=fits.getheader(path)
    if h["TICID"]!=tic or h["SECTOR"]!=sector:
        raise ValueError("FITS identity mismatch")
    return path

def main():
    selected, dv, files=prepare()
    print("Frozen",len(selected),"events, planet hosts",selected.label.isin(["CP","KP"]).sum(),flush=True)
    downloads={}
    def one(row):
        try:
            return row.uid, retrieve(row), None
        except Exception as exc:
            return row.uid, None, str(exc)
    errors=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for event,path,error in pool.map(one,selected[selected.dv_verified].itertuples()):
            if error:errors.append({"event":event,"stage":"download","error":error})
            else:downloads[event]=path
    print("Downloaded",len(downloads),flush=True)
    model=AstrovetFusionModel.load(files["model"])
    encoder=SelfSupervisedTransitEncoder.load_checkpoint(files["encoder"])
    pixel_policy=json.loads(files["pixel_policy"].read_text())
    eclipse_policy=json.loads(files["eclipse_policy"].read_text())
    pixel_pool=ThreadPoolExecutor(max_workers=8)
    def pixel_measure(event, path):
        cache=OUT/(event+"_pixels.json")
        if cache.exists():return json.loads(cache.read_text())
        d=dv[event]
        tic=int(event.split("-")[0]);sector=int(event.split("-S")[1])
        evidence={"status":"unavailable"}
        try:
            with requests.Session() as session:
                pixels=read_sparse_target_pixels(session,tpf_url(path.name),path,tic,sector,d["tce_period"],d["tce_time0bt"],d["tce_duration"]/24)
            evidence.update(difference_image_checks(pixels,d["tce_period"],d["tce_time0bt"],d["tce_duration"]/24),status="measured")
        except Exception as exc:evidence["reason"]=str(exc)
        cache.write_text(json.dumps(evidence))
        return evidence
    pixel_futures={event:pixel_pool.submit(pixel_measure,event,path) for event,path in downloads.items()}
    result_cache=OUT/"score_checkpoint.json"
    prior_results=json.loads(result_cache.read_text()) if result_cache.exists() else []
    prior_by_event={r["event"]:r for r in prior_results}
    results=[]
    for row in selected.itertuples():
        if row.uid not in downloads:continue
        if row.uid in prior_by_event:
            results.append(prior_by_event[row.uid])
            continue
        d=dv[row.uid];path=downloads[row.uid]
        try:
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
                eb=read_eclipse_features(path,int(row.target_id),int(row.sector),d)
                eb.update(vetting_features(d,("eclipse",)))
            evidence=pixel_futures[row.uid].result()
            pixel=pixel_adjusted_score(score,evidence,pixel_policy)
            h=fits.getheader(path)
            results.append({"event":row.uid,"host":row.target_id,"label":int(row.label in ("CP","KP")),"reference_label":row.label,
                            "ExoMiner++":row.score,"base_score":score,"pixel_score":pixel,"pixel_status":evidence["status"],
                            "RA_OBJ":h["RA_OBJ"],"DEC_OBJ":h["DEC_OBJ"],
                            "tess_score":eclipse_adjusted_score(pixel,binary_evidence(eb)),"features":eb,
                            "fits_sha256":digest(path)})
            result_cache.write_text(json.dumps(results))
            print("Scored",row.uid,flush=True)
        except Exception as exc:
            errors.append({"event":row.uid,"stage":"inference","error":str(exc)})
        (OUT/"errors.json").write_text(json.dumps(errors,indent=2))
    pixel_pool.shutdown()
    if not results:raise ValueError("No usable independent candidates")
    table=pd.DataFrame(results).set_index("event")
    # Query without outcome-based selection. Failures preserve the TESS screen.
    gaia=[]
    for i in range(0,len(table),10):
        batch=table.iloc[i:i+10]
        try:
            gaia.append(query_gaia(batch))
        except Exception as exc:
            errors.append({"stage":"gaia","events":batch.index.tolist(),"error":str(exc)})
            gaia.append(pd.DataFrame(index=batch.index))
    g=pd.concat(gaia).reindex(table.index)
    g.to_csv(OUT/"gaia.csv")
    table["gaia_score"]=[eclipse_adjusted_score(r.pixel_score,binary_evidence(r.features,g.loc[event].to_dict()))
                         for event,r in table.iterrows()]
    table.drop(columns="features").to_csv(OUT/"predictions.csv")
    metrics={}
    for mode,col in [("tess","tess_score"),("tess_gaia","gaia_score")]:
        for setting,key in [("default","threshold"),("recall_buffer","buffered_threshold")]:
            metrics[mode+"_"+setting]=summarize(table.label,table[col],eclipse_policy[mode][key])
    metrics["ExoMiner++"]=summarize(table.label,table["ExoMiner++"],.5)
    report={"events":len(table),"positives":int(table.label.sum()),"metrics":metrics,"errors":errors,
            "gaia_matched":int(g.Source.count()) if "Source" in g else 0,
            "pixel_measured":int(table.pixel_status.eq("measured").sum()),
            "interpretation":"Small new-host pilot with published reference labels. No threshold tuning on this sample.",
            "goals":{k:{"recall_floor_met":s["recall"]>=126/137,"precision_beats_reference":s["precision"]>metrics["ExoMiner++"]["precision"]} for k,s in metrics.items() if k!="ExoMiner++"}}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
