"""Paired replay of the 310 frozen events. Only the photometry span changes."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import evaluate_multisector_holdout as old
from astrovet.lightcurves.stitching import stitch_spoc
from astrovet.models.signal_screen import score_candidate
from astrovet.models.eclipse import binary_evidence, eclipse_adjusted_score, eclipse_features
from astrovet.models.pixel_vetting import pixel_adjusted_score
from astrovet.models.centroid import CENTROID_FEATURE_NAMES, centroid_features
from astrovet.models.dv_vetting import vetting_features
from astrovet.physics.diagnostics import run_physics_diagnostics
from astrovet.views.folding import extract_transit_views
from compare_catboost import summarize

OUT = old.OUT.parent/"stitched_310"
CACHE = OUT/"scores"


def predict(paths, row, d, model, encoder, gaia, policy):
    curve = stitch_spoc(paths, row.target_id, d)
    p, e, dur = d["tce_period"], d["tce_time0bt"], d["tce_duration"]
    primary, full, _, _, stamps = extract_transit_views(curve.time,curve.flux,curve.error,p,e,dur)
    diag,_ = run_physics_diagnostics(primary,full,stamps,curve.time,curve.flux,curve.error,
                                     p,e,dur,d["tce_depth"],periodogram_results={})
    emb = encoder.encode(primary.flux.reshape(1,-1))[0]
    vec,names = model.build_feature_vector(None,diag,emb)
    values = {name:v for name,v in zip(names,vec) if not name.startswith("baseline_")}
    values.update(zip(CENTROID_FEATURE_NAMES,centroid_features(d)))
    values.update(vetting_features(d,tuple(model.provenance["spoc_dv_vetting_groups"])))
    checks = curve.checks(d)
    values.update(checks)
    matrix = np.array([[values[n] for n in model.feature_names]],dtype=np.float32)
    raw = float(model.calibrator.calibrate_batch(model.classifier.predict_proba(matrix)[:,1])[0])
    eb = eclipse_features(curve.check_time,curve.corrected,p,e,dur,d["tce_depth"])
    eb.update(vetting_features(d,("eclipse",)))
    pixels = json.loads((old.OUT/(row.uid+"_pixels.json")).read_text())
    pixel = pixel_adjusted_score(raw,pixels,policy)
    adjusted = eclipse_adjusted_score(pixel,binary_evidence(eb,gaia))
    final,accepted = score_candidate(old.V2,adjusted,d)
    return dict(base_stitched=raw, gaia_stitched=adjusted, stitched=final, accepted=accepted,
                checks=checks, sectors=curve.sectors, samples=len(curve.time),
                hashes={path.name:old.runner.digest(path) for path in paths})


def report(table, plan):
    rows = []
    for event in table.index:
        data=json.loads((CACHE/(event+".json")).read_text())
        sectors=data.pop("sectors")
        hashes=data.pop("hashes")
        assert len(hashes)==len(sectors)==table.loc[event,"observations"]
        assert table.loc[event,"fits_sha256"] in hashes.values()
        assert [v["sector"] for v in sectors]==plan[event]
        data["first_events"]=len(sectors[0]["transit_numbers"])
        data["all_events"]=len(set(n for v in sectors for n in v["transit_numbers"]))
        data["usable_sectors"]=sum(v["retained"]>0 for v in sectors)
        data.update(data.pop("checks"))
        rows.append(data)
    frame=table.join(pd.DataFrame(rows,index=table.index))
    freeze=json.loads((old.OUT/"freeze.json").read_text())
    cut=freeze["threshold"]
    assert np.array_equal(frame.accepted,frame.stitched>=cut)
    assert frame.target_id.is_unique and len(frame)==310 and frame.positive.sum()==150
    y=frame.positive.to_numpy(int)
    metrics={}
    for name,col,threshold in [("original","updated",cut),("stitched","stitched",cut),("ExoMiner++","score",.5)]:
        scores=frame[col].to_numpy(float)
        assert np.isfinite(scores).all()
        m=summarize(y,scores,threshold)
        m["accuracy"]=(m["tp"]+m["tn"])/len(y)
        metrics[name]=m
    assert metrics["original"]["tp"]==135 and metrics["original"]["fp"]==2
    frame.to_csv(OUT/"predictions.csv")
    frame[frame.positive & ~frame.ASTROVET_positive].to_csv(OUT/"previous_15_misses.csv")
    frame[frame.accepted!=frame.positive].to_csv(OUT/"errors_by_candidate.csv")
    changed=frame[frame.accepted!=frame.ASTROVET_positive]
    changed.to_csv(OUT/"changes.csv")
    (OUT/"results.json").write_text(json.dumps(metrics,indent=2))
    print(pd.DataFrame(metrics).T.to_string())
    print(changed[["reference_name","positive","first_events","all_events","updated","stitched"]].to_string())


def main():
    CACHE.mkdir(exist_ok=True)
    selected,dv,files=old.prepare()
    baseline=pd.read_csv(old.OUT/"predictions.csv",index_col="uid",float_precision="round_trip")
    pd.testing.assert_index_equal(selected.set_index("uid").index,baseline.index)
    np.testing.assert_array_equal(selected.target_id,baseline.target_id)
    np.testing.assert_array_equal(selected.label,baseline.label)
    np.testing.assert_allclose(selected.score,baseline.score)
    plan=json.loads((OUT/"sectors.json").read_text())
    gaia=pd.read_csv(old.OUT/"gaia.csv",index_col=0,dtype={"Source":"string"}).loc[baseline.index]
    model=old.AstrovetFusionModel.load(files["model"])
    encoder=old.SelfSupervisedTransitEncoder.load_checkpoint(files["encoder"])
    policy=json.loads(files["pixel_policy"].read_text())
    pending={r.uid:r for r in selected.itertuples() if not (CACHE/(r.uid+".json")).exists()}
    for _ in range(240):
        index={(int(p.name.split("-")[2]),int(p.name.split("-")[1][1:])):p
               for folder in [old.OUT,OUT] for p in (folder/"fits").glob("*-s_lc.fits")}
        for uid,row in list(pending.items()):
            sectors=[i for i,b in enumerate(dv[uid]["tce_sectors"]) if b=="1"]
            assert sectors==plan[uid] and sectors[0]==row.sector
            if any((row.target_id,s) not in index for s in sectors):continue
            paths=[index[row.target_id,s] for s in sectors]
            with threadpool_limits(limits=1):
                data=predict(paths,row,dv[uid],model,encoder,gaia.loc[uid].to_dict(),policy)
            (CACHE/(uid+".json")).write_text(json.dumps(data,default=float))
            del pending[uid]
            if len(pending)%10==0:print("Scored",310-len(pending),flush=True)
        if not pending:break
        if "--wait" not in sys.argv or (OUT/"download_errors.json").exists():break
        time.sleep(5)
    if pending:raise ValueError(f"Missing sectors for {len(pending)} targets")
    report(baseline,plan)


if __name__=="__main__":
    main()

