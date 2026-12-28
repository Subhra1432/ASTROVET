"""Retrospective test of promotion rules. No model training or threshold search."""
import json
import pandas as pd
import numpy as np
from astrovet.models.repeat_screen import repeat_screen
from evaluate_stitched_310 import OUT, old


def metrics(truth, pred):
    tp,fp,fn,tn = (int(m.sum()) for m in (truth & pred, ~truth & pred, truth & ~pred, ~truth & ~pred))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, recall=tp/(tp+fn), precision=tp/(tp+fp),
                accuracy=(tp+tn)/len(pred), f1=2*tp/(2*tp+fp+fn))


def main():
    frame=pd.read_csv(OUT/"predictions.csv",index_col="uid",float_precision="round_trip")
    assert len(frame)==310 and frame.target_id.is_unique and frame.positive.sum()==150
    cut=json.loads((old.OUT/"freeze.json").read_text())["threshold"]
    decisions=[repeat_screen(r.updated,r.stitched,cut,r.to_dict()) for _,r in frame.iterrows()]
    frame["combined"],frame["reason"]=zip(*decisions)
    y=frame.positive
    assert (frame.combined[frame.ASTROVET_positive]).all()
    assert (frame.accepted[frame.combined & ~frame.ASTROVET_positive]).all()
    scores={name:metrics(y,frame[key]) for name,key in (
        ("original","ASTROVET_positive"),("stitched","accepted"),
        ("repeat_screen","combined"),("ExoMiner++","ExoMiner++_positive"))}
    print(pd.DataFrame(scores).T.to_string())
    frame.to_csv(OUT/"comparison.csv")
    misses=frame[y & ~frame.ASTROVET_positive][["reference_name","first_events","all_events",
        "observations","updated","stitched","accepted","combined","reason"]]
    print(misses.to_string())
    misses.to_csv(OUT/"review_15.csv")
    frame[y!=frame.combined].to_csv(OUT/"remaining_errors.csv")
    frame[~y & (frame.accepted|frame.combined)].to_csv(OUT/"false_alarms.csv")
    print(frame[~y & (frame.accepted|frame.combined)][["updated","stitched","combined","reason"]])
    rng=np.random.default_rng(310)
    pos=rng.choice(np.flatnonzero(y),size=(10000,150))
    neg=rng.choice(np.flatnonzero(~y),size=(10000,160))
    def f1(a):
        tp=a[pos].sum(axis=1)
        return 2*tp/(150+tp+a[neg].sum(axis=1))
    ci=np.quantile(f1(frame.combined.to_numpy())-f1(frame["ExoMiner++_positive"].to_numpy()),[.025,.975])
    info=dict(metrics=scores,paired_f1_delta_interval=ci.tolist(),cutoff=cut,
              design="Reused 310 targets. Repeat screen developed after inspecting new false alarms. Exploratory only.")
    (OUT/"comparison.json").write_text(json.dumps(info,indent=2))
    print(ci)


if __name__=="__main__":
    main()

