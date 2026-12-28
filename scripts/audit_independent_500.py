"""Check paired membership, frozen input hashes, baseline scores and confusion counts."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from independent_500 import OUT, runner

def main():
    plan=json.loads((OUT/"freeze.json").read_text())
    selection=pd.read_csv(OUT/"selection.csv",float_precision="round_trip")
    assert runner.digest(OUT/"selection.csv")==plan["selection"]
    paired=pd.read_csv(OUT/"predictions.csv",float_precision="round_trip")
    missing=pd.read_csv(OUT/"unavailable.csv")
    assert selection.target_id.nunique()==500
    assert set(selection.target_id).isdisjoint(plan["excluded_hosts"])
    assert not set(paired.uid)&set(missing.uid)
    assert set(selection.uid)==set(paired.uid)|set(missing.uid)
    pd.testing.assert_frame_equal(selection[selection.uid.isin(paired.uid)].reset_index(drop=True),paired[selection.columns])
    prior=OUT.parent
    overlaps={}
    for key,col in (("unseen_eclipse_pilot/selection","target_id"),("unseen_expanded/selection","target_id"),
                    ("expanded_vetting_v2/training","event"),("expanded_vetting_v2/validation","event"),
                    ("blind_signal_screen/selection","target_id"),("eclipse_vetting/predictions","host")):
        ids=pd.read_csv(prior/(key+".csv"))[col].astype(str).str.split("-").str[0].astype(int)
        overlaps[key]=len(set(ids)&set(selection.target_id))
    split=runner.DATA/"labels/planet_cohort/planet_ssl_host_split_manifest.json"
    for name,ids in json.loads(split.read_text())["metadata"]["host_ids_by_split"].items():
        overlaps[name]=len(set(map(int,ids))&set(selection.target_id))
    assert not any(overlaps.values())
    cat=prior/"centroid_comparison"
    labeled=pd.read_csv(cat/"nasa_labeled.csv",usecols=["uid","target_id","score"])
    other=pd.read_csv(cat/"nasa_unlabeled.csv",usecols=["TCE ID","TIC ID","ExoMiner Score"]).rename(
        columns={"TCE ID":"uid","TIC ID":"target_id","ExoMiner Score":"score"})
    nasa=pd.concat([labeled,other]).set_index("uid",verify_integrity=True).loc[paired.uid]
    np.testing.assert_allclose(nasa.score,paired.score,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(nasa.target_id,paired.target_id)
    np.testing.assert_array_equal(nasa.score>=.5,paired.exominer)
    results=json.loads((OUT/"results.json").read_text())
    hashes=set()
    for r in paired.itertuples():
        cache=json.loads((OUT/"paired"/(r.uid+".json")).read_text())
        assert plan["sectors"][r.uid]==[a["sector"] for a in cache["sectors"]]
        for name,digest in cache["hashes"].items():
            assert runner.digest(OUT/"fits"/name)==digest
            hashes.add(digest)
    assert len(hashes)==results["files"]
    for key,pred in (("automatic",paired.route=="selected"),("exominer",paired.score>=.5)):
        y=paired.label.isin(["CP","KP"])
        m=results["metrics"][key]
        assert [m[k] for k in ("tp","fp","tn","fn")]==[sum(y&pred),sum(~y&pred),sum(~y&~pred),sum(y&~pred)]
    audit=dict(overlaps=overlaps,selected=len(selection),paired=len(paired),unique_FITS=len(hashes),
               unavailable=missing.uid.tolist(),labels=paired.label.value_counts().to_dict(),
               references=paired.reference_source.value_counts().to_dict())
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":main()

