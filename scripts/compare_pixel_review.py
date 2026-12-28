"""Retrospective precision audit. Recompute decisions before evaluating labels."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from astrovet.models.signal_screen import combine
from astrovet.models.repeat_screen import repeat_screen
from astrovet.models.pixel_review import route_candidate

ROOT=Path(__file__).resolve().parents[1]/"artifacts/reports"
OUT=ROOT/"precision_review"
V2=ROOT/"expanded_vetting_v2"


def metrics(y,pred):
    tp,fp,fn,tn=[int(v.sum()) for v in (pred&y,pred&~y,~pred&y,~pred&~y)]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=tp/(tp+fn),precision=tp/(tp+fp),
                f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/len(y),
                nominal_precision_interval=list(binomtest(tp,tp+fp).proportion_ci()))


def check(name,frame,paths):
    assert frame.index.is_unique
    pixels=[json.loads(p.read_text()) for p in paths]
    for k,p in zip(frame.index,pixels):
        assert p.get("event",k)==k
    frame["routing"]=[route_candidate(a,p) for a,p in zip(frame.before_review,pixels)]
    for key in ("status","pixel_event_count","pixel_offset_pixels","pixel_off_target_significance","pixel_snr"):
        frame["evidence_"+key]=[p.get(key) for p in pixels]
    y=frame.truth.astype(bool)
    selected=frame.routing=="selected"
    review=frame.routing=="review"
    assert np.array_equal(selected|review,frame.before_review)
    result=dict(n=len(y),before=metrics(y,frame.before_review),automatic=metrics(y,selected),
                review_count=int(review.sum()),planets_routed_to_review=int((review&y).sum()))
    frame.to_csv(OUT/(name+".csv"))
    print(name,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    policy=json.loads((V2/"policy.json").read_text())
    cut=policy["threshold"]
    a=pd.read_csv(ROOT/"stitched_310/comparison.csv",index_col="uid",float_precision="round_trip")
    a["before_review"]=[repeat_screen(r.updated,r.stitched,cut,r.to_dict())[0] for _,r in a.iterrows()]
    np.testing.assert_array_equal(a.before_review,a.combined)
    a["truth"]=a.positive
    b=pd.read_csv(V2/"predictions.csv",index_col="uid")
    b["before_review"]=b.updated>=cut
    b["truth"]=b.label
    c=pd.read_csv(V2/"validation.csv",index_col="event",float_precision="round_trip")
    c["before_review"]=combine(c.gaia,c.screen,policy["weight"])>=cut
    c["truth"]=c.label
    summary={}
    for key,table,directory,suffix in [
        ("stitched310",a,"blind_signal_screen","_pixels.json"),
        ("single178",b,"unseen_expanded","_pixels.json"),
        ("validation217",c,"pixel_vetting/measurements",".json")]:
        summary[key]=check(key,table,[ROOT/directory/(k+suffix) for k in table.index])
    summary["ExoMiner310"]=metrics(a.truth,a.score>=.5)
    summary["limitations"]="Rule developed after seeing 310 errors. Counts review as non-selection, including for recall. Earlier cohorts are cross-checks only."
    a[a.routing=="review"].to_csv(OUT/"manual_review.csv")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

