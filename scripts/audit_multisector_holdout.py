"""Independent count checks and paired uncertainty for the fixed multi-sector run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"artifacts/reports/blind_signal_screen"


def audit():
    plan = json.loads((OUT/"freeze.json").read_text())
    selected = pd.read_csv(OUT/"selection.csv", index_col="uid")
    table = pd.read_csv(OUT/"predictions.csv", index_col="uid")
    results = json.loads((OUT/"results.json").read_text())
    pd.testing.assert_frame_equal(table[selected.columns], selected)
    assert table.target_id.is_unique and not set(table.target_id).intersection(plan["excluded_hosts"])
    assert table.fits_sha256.nunique() == 310
    truth = table.positive.to_numpy()
    astro = table.updated.to_numpy() >= plan["threshold"]
    exo = table.score.to_numpy() >= .5
    assert len(truth) == 310 and truth.sum() == 150
    out = {}
    for key, pred in (("ASTROVET", astro), ("ExoMiner++", exo)):
        metrics = results["metrics"][key]
        tp, fp = int(pred[truth].sum()), int(pred[~truth].sum())
        assert (metrics["tp"], metrics["fp"]) == (tp, fp)
        ci = binomtest(tp, int(truth.sum())).proportion_ci(method="wilson")
        out[key] = {"recall_interval_95": list(ci),
                    "missed": table.index[truth & ~pred].tolist(),
                    "false_positive": table.index[~truth & pred].tolist()}
    rng = np.random.default_rng(20261228)
    pos = rng.choice(np.flatnonzero(truth), size=(10000,150))
    neg = rng.choice(np.flatnonzero(~truth), size=(10000,160))

    def paired_f1(p):
        tp = p[pos].sum(axis=1)
        return 2*tp/(150+tp+p[neg].sum(axis=1))

    out["paired_stratified_f1_delta_interval_95"] = np.quantile(
        paired_f1(astro)-paired_f1(exo), [.025,.975]).tolist()
    wins = int(((astro == truth) & (exo != truth)).sum())
    losses = int(((exo == truth) & (astro != truth)).sum())
    out.update(only_astrovet_correct=wins, only_exominer_correct=losses,
               paired_accuracy_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
    out["pixel_reasons"] = pd.Series([
        json.loads((OUT/(uid+"_pixels.json")).read_text()).get("reason","measured")
        for uid in table.index]).value_counts().to_dict()
    (OUT/"audit.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    audit()

