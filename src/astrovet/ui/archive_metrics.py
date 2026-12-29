"""Read matched V5 and V7 decisions. Only aggregate statistics reach the UI."""
import json
import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

log = logging.getLogger(__name__)


def _counts(y, selected):
    return dict(tp=int((y & selected).sum()), fp=int((~y & selected).sum()),
                fn=int((y & ~selected).sum()), tn=int((~y & ~selected).sum()))


def _model(name, y, scores, cutoff):
    scores = np.asarray(scores, dtype=float)
    if not np.all((scores >= 0) & (scores <= 1)) or not 0 < cutoff < 1:
        raise ValueError("Invalid archive score or cutoff")
    sweep = [dict(cutoff=i / 100, **_counts(y, scores >= i / 100)) for i in range(101)]
    return dict(name=name, cutoff=cutoff, **_counts(y, scores >= cutoff),
                auc=roc_auc_score(y, scores), ap=average_precision_score(y, scores),
                brier=float(np.mean((scores-y.astype(float))**2)), sweep=sweep)


def archive_metrics(root):
    snapshot = root / "archive_summary.json"
    if snapshot.is_file() and not (root / "raw_feedback_v7/comparison.csv").exists():
        try:
            return json.loads(snapshot.read_text())
        except (ValueError, OSError):
            return None
    folder = root / "raw_feedback_v7"
    files = (folder / "comparison.csv", folder / "blend.csv",
             root / "archive_screen_v5/policy.json", folder / "round_2/policy.json")
    try:
        return _load(tuple((path, path.stat().st_mtime_ns) for path in files))
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, OSError, pd.errors.ParserError):
        log.exception("Cannot verify matched archive data")
        return None


@lru_cache(maxsize=2)
def _load(files):
    comparison, blend, v5, v7 = [item[0] for item in files]
    a = pd.read_csv(comparison, index_col=0, float_precision="round_trip")
    b = pd.read_csv(blend, index_col=0, float_precision="round_trip")
    if not a.index.is_unique or not b.index.is_unique or not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError("Mismatched event identifiers")
    b = b.loc[a.index]
    if any(a[c].dtype != bool for c in ("positive", "v5_selected", "nasa_selected", "selected_2", "raw_2")):
        raise ValueError("Missing or invalid decision flag")
    if not np.array_equal(b.positive, a.positive) or not np.allclose(b.v5, a.v5_score, rtol=1e-10, atol=1e-12):
        raise ValueError("Inconsistent comparison inputs")
    first = json.loads(v5.read_text())["threshold"]
    second = json.loads(v7.read_text())["threshold"]
    eligible = b.raw.notna()
    chosen = a.v5_score >= first
    retry = b.raw.where(eligible, a.v5_score) >= np.where(eligible, second, first)
    for actual, recorded in [(eligible, a.raw_2), (chosen, a.v5_selected),
                             (retry, a.selected_2), (a.nasa_score >= .5, a.nasa_selected)]:
        if not np.array_equal(actual, recorded):
            raise ValueError("Saved decision differs from policy")
    y = a.positive
    pair = y[eligible]
    wrong = a[chosen & ~y]
    return dict(events=len(a), hosts=int(a.ticid.nunique()), positives=int(y.sum()),
                checked=int(eligible.sum()), checkedPositive=int(pair.sum()),
                full=[_model("V5", y, a.v5_score, first),
                      _model("ExoMiner++", y, a.nasa_score, .5)],
                paired=[_model("V5", pair, a.v5_score[eligible], first),
                        _model("V7 Feedback", pair, b.raw[eligible], second),
                        _model("ExoMiner++", pair, a.nasa_score[eligible], .5)],
                replacement=_counts(y, retry),
                lost=int((y & chosen & ~retry).sum()), gained=int((y & ~chosen & retry).sum()),
                removed=int((~y & chosen & ~retry).sum()), added=int((~y & ~chosen & retry).sum()),
                alarmHosts=int(wrong.ticid.nunique()), alarms=wrong.label.value_counts().to_dict())
