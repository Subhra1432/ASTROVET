"""Verify cached sector coverage and paired results. Render the original 15 misses."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_stitched_310 import OUT, CACHE, old


def main():
    data=pd.read_csv(OUT/"predictions.csv",index_col="uid",float_precision="round_trip")
    before=pd.read_csv(old.OUT/"predictions.csv",index_col="uid",float_precision="round_trip")
    pd.testing.assert_frame_equal(before,data[before.columns])
    freeze=json.loads((old.OUT/"freeze.json").read_text())
    for key, path in (("screen_v2",old.V2/"screen.cbm"),("policy_v2",old.V2/"policy.json")):
        assert old.runner.digest(path)==freeze["files"][key]
    assert not set(data.target_id).intersection(freeze["excluded_hosts"])
    threshold=freeze["threshold"]
    y=data.positive.to_numpy()
    base=data.updated.to_numpy()>=threshold
    new=data.stitched.to_numpy()>=threshold
    nasa=data.score.to_numpy()>=.5
    assert np.array_equal(new,data.accepted) and np.array_equal(base,data.ASTROVET_positive)
    assert np.array_equal(nasa,data["ExoMiner++_positive"])
    results=json.loads((OUT/"results.json").read_text())
    for key,pred in (("original",base),("stitched",new),("ExoMiner++",nasa)):
        m=results[key]
        assert [m[n] for n in ["tp","fp","fn","tn"]]==[sum(pred&y),sum(pred&~y),sum(~pred&y),sum(~pred&~y)]
    audit={}
    for name,mask in [("recovered",y&~base&new),("lost",y&base&~new),
                      ("new_false_alarms",~y&~base&new),("removed_false_alarms",~y&base&~new),
                      ("missed_by_both",y&~base&~new)]:
        audit[name]=data.index[mask].tolist()
    assert sum(data.observations)==2095
    records=[]
    for uid,r in data.iterrows():
        entry=json.loads((CACHE/(uid+".json")).read_text())
        for item in entry["sectors"]:
            sector=item["sector"]
            fname,=[n for n in entry["hashes"] if f"-s{sector:04d}-{r.target_id:016d}-" in n]
            path=(old.OUT if r.sector==sector else OUT)/"fits"/fname
            assert old.runner.digest(path)==entry["hashes"][fname]
            records.append(dict(uid=uid,sector=sector,file=fname,sha256=entry["hashes"][fname],
                                samples=item["total"],retained=item["retained"],
                                in_window=item["transit_points"],events=len(item["transit_numbers"])))
    sectors=pd.DataFrame(records)
    assert len(sectors)==sectors.sha256.nunique()==2095
    sectors.to_csv(OUT/"coverage.csv",index=False)
    audit.update(samples=int(sectors.samples.sum()),retained=int(sectors.retained.sum()),
                 empty_sectors=int(sum(sectors.retained==0)))
    rng=np.random.default_rng(310)
    pos=rng.choice(np.flatnonzero(y),size=(10000,150))
    neg=rng.choice(np.flatnonzero(~y),size=(10000,160))
    def f1(a):
        tp=a[pos].sum(axis=1)
        return 2*tp/(150+tp+a[neg].sum(axis=1))
    audit["paired_f1_delta_vs_exominer_95_interval"]=np.quantile(f1(new)-f1(nasa),[.025,.975]).tolist()
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    missed=data[y&~base].sort_values("stitched",ascending=False)
    fig,ax=plt.subplots(figsize=(11,7.5))
    fig.subplots_adjust(left=.22,right=.82,top=.83,bottom=.16)
    fig.text(.045,.94,"ASTROVET   /   Multi-sector review",size=19,weight="bold",color="#16283e")
    fig.text(.045,.89,"The 15 planets missed in the first sector     |     Decision threshold %.4f     |     Same model weights"%threshold,size=11)
    for j,(_,r) in enumerate(missed.iterrows()):
        ax.plot([r.updated,r.stitched],[j,j],color="#9aabba",lw=2,zorder=1)
        ax.text(1.14,j,f"{r.first_events}  →  {r.all_events}",va="center",ha="center",size=10)
    ax.text(1.14,-1.05,"Events sampled",ha="center",size=10,weight="bold")
    ax.axvline(threshold,ls="--",color="#3c4a61",lw=1.4)
    ax.scatter(missed.updated,range(15),color="#62768c",label="First sector",s=32,zorder=3)
    for flag,color,label in [(True,"#007a68","Recovered"),(False,"#b44924","Still missed")]:
        mask=missed.accepted==flag
        ax.scatter(missed.stitched[mask],np.flatnonzero(mask),s=58,color=color,label=label,zorder=4)
    ax.set_yticks(range(15),missed.reference_name)
    ax.set_ylim(14.65,-.65)
    ax.set_xlim(0,1)
    ax.set_xlabel("Vetting score")
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=10)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),frameon=False,ncol=3)
    fig.text(.045,.025,"Events sampled count expected transit windows containing at least one retained measurement. Scores are for candidate ranking.",size=9)
    fig.savefig(OUT/"missed_planets.png",dpi=200)
    fig.savefig(OUT/"missed_planets.svg")


if __name__=="__main__":
    main()

