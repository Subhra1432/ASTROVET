"""Verify the new evaluation and write a report with exact recall intervals."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    root=Path(__file__).resolve().parents[1]
    out=root/"artifacts/reports/unseen_expanded"
    frozen=json.loads((out/"freeze.json").read_text())
    report=json.loads((out/"metrics.json").read_text())
    rows=pd.read_csv(out/"predictions.csv")
    selection=pd.read_csv(out/"selection.csv")
    assert rows.event.is_unique and rows.host.is_unique
    assert not set(rows.host)&set(frozen["excluded_hosts"])
    assert set(rows.event)<=set(selection.uid)
    for name,record in frozen["files"].items():
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()==record["sha256"],name
    for name,digest in frozen["sources"].items():
        path=root/"artifacts/reports/unseen_expansion_sources"/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    modes=[("tess_default","TESS default","tess_score","tess","threshold"),
           ("tess_recall_buffer","TESS recall buffer","tess_score","tess","buffered_threshold"),
           ("tess_gaia_default","Gaia default","gaia_score","tess_gaia","threshold"),
           ("tess_gaia_recall_buffer","Gaia recall buffer","gaia_score","tess_gaia","buffered_threshold"),
           ("ExoMiner++","ExoMiner++","ExoMiner++",None,None)]
    lines=[]
    chart=[]
    stats=[]
    for name,title,col,mode,key in modes:
        threshold=frozen["thresholds"][mode][key] if mode else .5
        m=report["metrics"][name]
        assert m["threshold"]==threshold
        assert confusion_matrix(rows.label,rows[col]>=threshold,labels=[0,1]).tolist()==[[m["tn"],m["fp"]],[m["fn"],m["tp"]]]
        low=float(beta.ppf(.025,m["tp"],m["fn"]+1)) if m["tp"] else 0.
        high=float(beta.ppf(.975,m["tp"]+1,m["fn"])) if m["fn"] else 1.
        goal=m["recall"]>=126/137 and m["precision"]>report["metrics"]["ExoMiner++"]["precision"]
        stats.append({"method":title,"recall_ci":[low,high],"goal_met":goal})
        lines.append(f"| {title} | {threshold:.6f} | {m['tp']} | {m['fp']} | {100*m['recall']:.2f}% | {100*m['precision']:.2f}% | {'Yes' if goal else 'No'} |")
        chart.append((title,m,low,high))
    (out/"verification.json").write_text(json.dumps({"host_overlap":0,"frozen_files_unchanged":True,"rows_verified":len(rows),"methods":stats},indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    ypos=np.arange(len(chart))
    recall=np.array([m["recall"]*100 for _,m,_,_ in chart])
    axes[0].barh(ypos,recall,color="#276176")
    axes[0].errorbar(recall,ypos,xerr=np.maximum(0,np.array([[m["recall"]-lo for _,m,lo,_ in chart],[hi-m["recall"] for _,m,_,hi in chart]]))*100,fmt="none",color="black",capsize=3)
    axes[0].axvline(126/137*100,color="black",ls=":")
    axes[0].set(yticks=ypos,yticklabels=[t for t,_,_,_ in chart],xlabel="Recall (%) with exact 95% interval",xlim=(0,102))
    axes[0].invert_yaxis()
    axes[1].barh(ypos,[m["fp"] for _,m,_,_ in chart],color="#276176")
    for i,(_,m,_,_) in enumerate(chart):axes[1].text(m["fp"]+.2,i,str(m["fp"]),va="center")
    axes[1].set(yticks=ypos,yticklabels=[],xlabel="False positives",xlim=(0,max(1,max(m["fp"] for _,m,_,_ in chart))*1.2+1))
    axes[1].invert_yaxis()
    fig.suptitle(f"Frozen comparison on {len(rows)} previously unused TESS stars")
    fig.savefig(out/"comparison.png",dpi=250)
    plt.close(fig)
    positives=int(rows.label.sum())
    text=f"""# Expanded evaluation on previously unused stars

This run evaluated {len(rows)} stars, with {positives} confirmed planets and {len(rows)-positives} reference negatives. Both ASTROVET screens used saved models and cutoffs with no fitting or tuning on this set.

| Workflow | Cutoff | Planets retrieved | False positives | Recall | Precision | Beats NASA precision and meets recall floor |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
"""+ "\n".join(lines)+"""

The target is observed recall of at least 126/137 (91.9708%) and strictly higher precision than ExoMiner++ at 0.50. The verification file includes exact two-sided 95% recall intervals. General superiority cannot be inferred from one selected sample.

## Data and independence

Fresh NASA Exoplanet Archive pscomppars and TOI tables supplied confirmed-planet labels and reference ephemerides. Matches required the same star, orbital period within 0.5% and epoch modulo period within the greater of 0.08 day or reference transit duration. The compound TESS event ID and ephemeris also had to match the published ExoMiner++ score and original SPOC statistics. Conflicting positive and negative reference labels were excluded.

The eligible pool contained 78 unused confirmed planet hosts. All 78 and 100 negative hosts were selected and frozen before inference. One event per star was chosen with a stable hash ordering independent of scores. Of the 78 planet labels, 74 matched pscomppars and four additional CP dispositions matched TOI. Negatives included 42 published eclipsing binaries, 57 non-transit phenomena and one updated TOI false positive. This chosen class balance differs from the earlier benchmark and affects precision.

Exclusions cover every original training, validation, calibration and test host, saved dashboard/report stars, and every star selected in the preceding pilot. All SSL encoder input stars were covered by the original manifest. The selected list contains 178 stars. Download or inference failures are recorded in metrics.json and are not replaced based on scores. Every successfully scored event remains in the common comparison.

ExoMiner++ scores come from its published catalog. This run does not reproduce NASA inference or independently audit its upstream training history. Updated confirmed-planet labels can postdate the score release.

## Artifacts

The artifacts/reports/unseen_expanded folder contains predictions.csv, selection.csv, eligible.csv, freeze.json, metrics.json, gaia.csv and verification.json. The frozen inputs and source checksums are independently checked after scoring. score_checkpoint.json retains eclipse features and individual pixel JSON files retain spatial evidence. Missing Gaia velocity measurements receive no velocity penalty.

Reproduce from the project root by running scripts/evaluate_expanded_unseen.py and then scripts/summarize_expanded_unseen.py with Python 3.11. The evaluator refuses changes to frozen selections, policies or source files.
"""
    (root/"docs/unseen_expanded_evaluation.md").write_text(text,encoding="utf-8")
    print("\n".join(lines))
    print("Verified",len(rows),"new stars and all frozen inputs")

if __name__=="__main__":main()
