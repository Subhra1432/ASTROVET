"""Replay a fixed review policy with separate reporting of abstentions."""
import json
import sys
from pathlib import Path
import pandas as pd
from astrovet.models.sector_verification import verify_shortlist, corroborated_screen
from score_independent_500 import classification
from collect_pixel_confirmation import OUT, DEST, CACHE, runner

ROOT=OUT.parent


def replay(earlier=False):
    if earlier:
        src=ROOT/"blind_signal_screen"
        paired=ROOT/"stitched_310/scores"
        frame=pd.read_csv(ROOT/"stitched_310/comparison.csv",index_col="uid")
        frame["original"]=pd.read_csv(ROOT/"precision_review/stitched310.csv",index_col="uid").routing=="selected"
        cohort="prior310"
    else:
        src=OUT
        paired=OUT/"paired"
        frame=pd.read_csv(OUT/"predictions.csv",index_col="uid")
        frame["original"]=frame.automatic
        cohort="replay496"
    assert frame.index.is_unique and frame.target_id.is_unique and frame.original.notna().all()
    gaia=pd.read_csv(src/"gaia.csv",index_col=0)
    tables={}
    rows={}
    pixels=[]
    for uid,r in frame[frame.original].iterrows():
        run=tuple(map(int,uid.split("-S")[1].split("-")))
        if run not in tables:
            path,=(ROOT/"unseen_multisector/dv").glob("*-s%04d-s%04d_*"%run)
            tables[run]=pd.read_csv(path,comment="#",usecols=["ticid","tce_plnt_num","tce_robstat","tce_max_sngle_ev","tce_max_mult_ev","tce_model_snr","tce_bin_oedp_stat"])
        t=tables[run]
        robust,=t.loc[(t.ticid==r.target_id)&(t.tce_plnt_num==int(uid.split("-")[1])),"tce_robstat"]
        data=json.loads((paired/(uid+".json")).read_text())
        evidence=[]
        for sec in data["sectors"]:
            if not sec["transit_points"]:continue
            s=sec["sector"]
            ev=json.loads((CACHE/f"{uid}_{s}.json").read_text())
            name,=[n for n in data["hashes"] if f"-s{s:04d}-{r.target_id:016d}-" in n]
            if (ev["sector"],ev["tic"],ev["uid"],ev["sha256"])!=(s,r.target_id,uid,data["hashes"][name]):
                raise ValueError("Sector identity mismatch")
            evidence.append(ev)
        dv=t.loc[(t.ticid==r.target_id)&(t.tce_plnt_num==int(uid.split("-")[1]))].iloc[0].to_dict()
        pixels.extend(evidence)
        checks=data["checks"]
        rows[uid]=dict(**verify_shortlist(evidence,checks,robust,gaia.loc[uid].to_dict()),
                       complete_events=checks["check_event_count"], robust_stat=robust)
        rows[uid].update(corroborated_screen(rows[uid],checks,dv,gaia.loc[uid].to_dict()))
    frame=frame.join(pd.DataFrame.from_dict(rows,orient="index"))
    frame["verification"]=frame.verification.fillna("not_selected")
    frame["corroborated"]=frame.corroborated.fillna("not_selected")
    y=frame.positive
    automatic=frame.verification=="selected"
    review=frame.verification=="review"
    assert (automatic|review).equals(frame.original)
    metrics={k:classification(y,v) for k,v in dict(original=frame.original,automatic=automatic,
                                                   exominer=frame.score>=.5).items()}
    metrics["corroborated"]=classification(y,frame.corroborated=="selected")
    summary=dict(corroborated_reviews=int((frame.corroborated=="review").sum()),metrics=metrics,events=len(frame),reviewed=int(review.sum()),
                 planets_deferred=int((y&review).sum()),attempted=len(pixels),
                 measured=sum(p["status"]=="measured" for p in pixels),
                 sourced_from="Post-hoc policy on previously examined cases. All deferred planets count as missed.",
                 rule_sha256=runner.digest(runner.ROOT/"src/astrovet/models/sector_verification.py"))
    cohort+="_final"
    frame.to_csv(DEST/(cohort+".csv"))
    frame[frame.original&~y].to_csv(DEST/(cohort+"_false_alarms.csv"))
    frame[frame.corroborated=="review"].to_csv(DEST/(cohort+"_review.csv"))
    pd.DataFrame(pixels).to_csv(DEST/(cohort+"_pixels.csv"),index=False)
    (DEST/(cohort+".json")).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print(frame.loc[review,"concerns"].value_counts())

if __name__=="__main__":
    replay("--earlier" in sys.argv)

