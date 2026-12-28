"""Exploratory add-only pass for newly supported multi-sector candidates."""
from math import isfinite


def repeat_screen(first_score, stitched_score, threshold, checks):
    """Preserve first-sector detections and require corroboration for new ones.

    The baseline and stitched scores must come from the same frozen model.
    A new detection needs two or more well-sampled events, majority dimming,
    a positive SAP signal, and scatter and odd-even contrast smaller than the
    median depth. If parity is unavailable, defer the promotion.
    """
    if not all(0 <= value <= 1 for value in (first_score, stitched_score, threshold)):
        raise ValueError("Expected finite scores and threshold in [0, 1]")
    if first_score >= threshold:
        return True, "first-sector detection"
    if stitched_score < threshold:
        return False, "below cutoff"
    limits = {
        "count": lambda v: v >= 2,
        "positive_fraction": lambda v: .5 < v <= 1,
        "depth_to_local_noise": lambda v: v > 0,
        "sap_pdc_depth_ratio": lambda v: v > 0,
        "depth_scatter": lambda v: 0 <= v < 1,
        "odd_even_depth_difference": lambda v: 0 <= v < 1,
    }
    for key, valid in limits.items():
        value = checks.get("check_event_"+key)
        if value is None or not isfinite(value) or not valid(value):
            return False, "insufficient evidence: "+key
    return True, "repeated dip"

