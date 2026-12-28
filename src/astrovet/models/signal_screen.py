"""Optional second-stage CatBoost screen for a Gaia-assisted ASTROVET score."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .centroid import CENTROID_FEATURE_NAMES, centroid_features
from .dv_vetting import vetting_features
from .vetting_checks import additional_dv_features


def signal_features(row):
    values = dict(zip(CENTROID_FEATURE_NAMES, centroid_features(row)))
    values.update(vetting_features(row, ("eclipse", "shape", "robustness")))
    values.update(additional_dv_features(row))
    for name in ("tce_duration_err", "tce_period_err", "tce_time0bt_err",
                 "tce_impact_err", "tce_ror_err", "boot_fap", "boot_mesthresh",
                 "boot_messtd", "bootstrap_transit_count", "tcet_depth_err",
                 "tcet_duration_err", "tce_ws_mesmedian", "tce_ingress_err"):
        value = float(row.get(name, np.nan))
        values[name] = value if np.isfinite(value) and value >= 0 else np.nan
    return values


def combine(gaia, screen, weight):
    scores = np.asarray([gaia, screen], dtype=float)
    if not 0 <= weight <= 1 or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected scores and weight in [0, 1]")
    a, b = logit(np.clip(scores, 1e-9, 1-1e-9))
    return expit((1-weight)*a + weight*b)


def score_candidate(directory, gaia_score, dv_row):
    """Use with a verified matching SPOC row from read_dv_candidate."""
    from catboost import CatBoostClassifier

    directory = Path(directory)
    policy = json.loads((directory/"policy.json").read_text())
    model = CatBoostClassifier().load_model(str(directory/"screen.cbm"))
    values = signal_features(dv_row)
    if list(values) != model.feature_names_ or not values["dv_period_days"] > 0:
        raise ValueError("Invalid DV measurements or incompatible model")
    probability = model.predict_proba([list(values.values())])[0, 1]
    score = float(combine(gaia_score, probability, policy["weight"]))
    return score, score >= policy["threshold"]
