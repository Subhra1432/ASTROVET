"""Assess precision and recall uncertainty on a locked, independently labelled sample."""
import argparse
import json
import math
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest


def lower_bound(successes, total, alpha=.05):
    if not total:
        return 0.0
    return float(binomtest(successes,total,alternative="greater").proportion_ci(1-alpha).low)


def check(table, independent=False):
    if not table.target_id.is_unique or table.target_id.isna().any():
        raise ValueError("Use one event per unique star")
    if table.positive.isna().any() or not pd.api.types.is_bool_dtype(table.positive):
        raise ValueError("Expected verified true/false labels")
    if not table.verification.isin(["selected","not_selected","review"]).all():
        raise ValueError("Include every decision including review")
    y=table.positive
    selected=table.verification=="selected"
    tp=int((y&selected).sum())
    n=int(selected.sum())
    positives=int(y.sum())
    precision_low=lower_bound(tp,n)
    recall_low=lower_bound(tp,positives)
    return dict(independence_attested=independent,automatic_selections=n,planets=positives,
                verified_selections=tp,reviews=int((table.verification=="review").sum()),
                precision=tp/n if n else None,recall=tp/positives if positives else None,
                nominal_one_sided_95_precision_lower=precision_low,
                nominal_one_sided_95_recall_lower=recall_low,
                min_error_free_selections_for_precision=math.floor(math.log(.05)/math.log(.99))+1,
                precision_supported=independent and precision_low>.99,
                recall_supported=independent and recall_low>=.9197)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    parser.add_argument("--independent",action="store_true",
                        help="Attest to a representative independent evaluation with decisions fixed before labels.")
    args=parser.parse_args()
    print(json.dumps(check(pd.read_csv(args.csv), args.independent),indent=2))

