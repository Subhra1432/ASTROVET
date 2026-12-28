"""Replay the frozen first-sector + stitched + human-review workflow."""
import json
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import binomtest
from independent_500 import OUT, prepare, runner
import evaluate_multisector_holdout as old
from evaluate_stitched_310 import predict
from astrovet.models.repeat_screen import repeat_screen
from astrovet.models.pixel_review import route_candidate

CACHE=OUT/"paired"


def classification(y,pred):
    tp,fp,tn,fn=map(int,((pred&y).sum(),(pred&~y).sum(),(~pred&~y).sum(),(~pred&y).sum()))
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/len(y),specificity=tn/(tn+fp),
                recall_ci=list(binomtest(tp,tp+fn).proportion_ci()),
                precision_ci=list(binomtest(tp,tp+fp).proportion_ci()) if tp+fp else None,
                recall_target_met=tp/(tp+fn)>=.9197)


def score_one(r,paths,d,star,policy,model,encoder,cut):
    pixels=json.loads((OUT/(r.uid+"_pixels.json")).read_text())
    first=json.loads((OUT/"scores"/(r.uid+".json")).read_text())
    assert first["sha256"]==runner.digest(paths[0])
    initial=old.pixel_adjusted_score(first["base"],pixels,policy)
    initial=old.eclipse_adjusted_score(initial,old.binary_evidence(first["features"],star))
    first_score=old.score_candidate(old.V2,initial,d)[0]
    result=predict(paths,r,d,model,encoder,star,policy)
    approved,why=repeat_screen(first_score,result["stitched"],cut,result["checks"])
    result.update(first=first_score,combined=approved,reason=why,
                  route=route_candidate(approved,pixels),pixel_status=pixels["status"],
                  gaia_match=bool(pd.notna(star.get("Source"))))
    return result


def report(selected,freeze):
    rows=[]
    hashes=set()
    for r in selected.itertuples():
        entry=json.loads((CACHE/(r.uid+".json")).read_text())
        assert [s["sector"] for s in entry["sectors"]]==freeze["sectors"][r.uid]
        assert len(entry["hashes"])==r.observations
        hashes.update(entry["hashes"].values())
        rows.append({k:v for k,v in entry.items() if k not in ("sectors","hashes","checks")})
    assert len(hashes)==selected.observations.sum()
    frame=selected.join(pd.DataFrame(rows,index=selected.index))
    assert np.isfinite(frame[["first","stitched","score"]].values).all()
    assert frame.target_id.is_unique and not set(frame.target_id)&set(freeze["excluded_hosts"])
    y=frame.positive
    frame["automatic"]=frame.route=="selected"
    frame["exominer"]=frame.score>=freeze["reference_threshold"]
    frame["first_positive"]=frame["first"]>=freeze["threshold"]
    metrics={key:classification(y,frame[key]) for key in
             ("first_positive","accepted","combined","automatic","exominer")}
    astro=frame.automatic
    nasa=frame.exominer
    better=int(((astro==y)&(nasa!=y)).sum())
    worse=int(((astro!=y)&(nasa==y)).sum())
    results=dict(metrics=metrics,n=len(frame),files=len(hashes),labels=frame.label.value_counts().to_dict(),
                 reviews=int((frame.route=="review").sum()),reviewed_planets=int(((frame.route=="review")&y).sum()),
                 measured_pixels=int((frame.pixel_status=="measured").sum()),gaia=int(frame.gaia_match.sum()),
                 only_astrovet_correct=better,only_exominer_correct=worse,
                 paired_accuracy_p=binomtest(better,better+worse).pvalue if better+worse else 1,
                 note="Review counts as non-selection. Scores from published ExoMiner++ catalog. Negatives largely use catalog labels. New to ASTROVET, not necessarily to ExoMiner++.")
    frame.to_csv(OUT/"predictions.csv",index=False)
    frame[y].to_csv(OUT/"planets.csv",index=False)
    frame[(y!=astro)|(frame.route=="review")].to_csv(OUT/"errors_and_reviews.csv",index=False)
    (OUT/"results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


def main():
    old.OUT=OUT
    selected,dv,files=prepare()
    freeze=json.loads((OUT/"freeze.json").read_text())
    model=old.AstrovetFusionModel.load(files["model"])
    encoder=old.SelfSupervisedTransitEncoder.load_checkpoint(files["encoder"])
    policy=json.loads(files["pixel_policy"].read_text())
    CACHE.mkdir(exist_ok=True)
    if "--finalize" in sys.argv:
        if not (OUT/"download_errors.json").exists():raise ValueError("Retrieval still active")
        index={(int(p.name.split("-")[2]),int(p.name.split("-")[1][1:])):p
               for p in (OUT/"fits").glob("*-s_lc.fits")}
        missing={r.uid:[s for s in freeze["sectors"][r.uid] if (r.target_id,s) not in index]
                 for r in selected.itertuples()}
        selected["missing_sectors"]=[" ".join(map(str,missing[k])) for k in selected.uid]
        selected["invalid_duration"]=[not (0<dv[k]["tce_duration"]<12*dv[k]["tce_period"]) for k in selected.uid]
        unavailable=(selected.missing_sectors!="")|selected.invalid_duration
        selected[unavailable].to_csv(OUT/"unavailable.csv",index=False)
        selected=selected[~unavailable].reset_index(drop=True)
        assert len(selected)+unavailable.sum()==500
        for u in selected.uid:
            if not (CACHE/(u+".json")).exists():raise ValueError("Missing score: "+u)
        report(selected,freeze)
        return
    pending={r.uid:r for r in selected.itertuples() if not (CACHE/(r.uid+".json")).exists()
             and 0<dv[r.uid]["tce_duration"]<12*dv[r.uid]["tce_period"]}
    gaia={}
    for _ in range(300):
        index={(int(p.name.split("-")[2]),int(p.name.split("-")[1][1:])):p
                for p in (OUT/"fits").glob("*-s_lc.fits")}
        for i in range(0,500,10):
            cache=OUT/f"gaia_{i}.csv"
            if selected.uid.iloc[i] not in gaia and cache.exists() and cache.stat().st_size:
                batch=pd.read_csv(cache,index_col=0,dtype={"Source":"string"})
                assert list(batch.index)==list(selected.uid.iloc[i:i+10])
                gaia.update(batch.to_dict("index"))
        for uid,r in list(pending.items()):
            if uid not in gaia or not (OUT/"scores"/(uid+".json")).exists():continue
            pix=OUT/(uid+"_pixels.json")
            if not pix.exists() or time.time()-pix.stat().st_mtime<2:continue
            if any(s in pix.read_text().lower() for s in ("connection","timeout","server error","https","timed out")) and not (OUT/"gaia.csv").exists():continue
            sectors=freeze["sectors"][uid]
            if any((r.target_id,s) not in index for s in sectors):continue
            paths=[index[r.target_id,s] for s in sectors]
            with threadpool_limits(limits=1):
                entry=score_one(r,paths,dv[uid],gaia[uid],policy,model,encoder,freeze["threshold"])
            (CACHE/(uid+".json")).write_text(json.dumps(entry,default=float))
            del pending[uid]
            if len(pending)%20==0:print("Paired",500-len(pending),flush=True)
        if not pending:break
        if (OUT/"download_errors.json").exists() and all(any((r.target_id,s) not in index for s in freeze["sectors"][uid]) for uid,r in pending.items()):return
        if "--wait" not in sys.argv:break
        time.sleep(6)
    if pending:raise ValueError(f"Missing data for {len(pending)} events")
    for k,p in files.items():assert runner.digest(p)==freeze["files"][k]
    if all((CACHE/(uid+".json")).exists() for uid in selected.uid):report(selected,freeze)


if __name__=="__main__":
    main()

