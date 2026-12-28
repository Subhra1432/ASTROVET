"""Experimental precision-first triage for already selected transit candidates."""
from math import isfinite, sqrt
from .eclipse import binary_evidence


def verify_shortlist(evidence, checks, robust_stat, gaia):
    """Use the target's WCS location in each sector, never raw detector coordinates.

    The signed, equal-sector sum is a consistency diagnostic, not a calibrated
    significance. A flag requests inspection and is not a physical disposition.
    """
    seen = set()
    targets = []
    centered = 0
    displaced = 0
    for entry in evidence:
        if entry["sector"] in seen:
            raise ValueError("Duplicate sector")
        seen.add(entry["sector"])
        if entry.get("status") != "measured":
            continue
        target = entry["pixel_target_snr"]
        offset = entry["pixel_offset_pixels"]
        contrast = entry["pixel_off_target_significance"]
        if not all(map(isfinite, (target, offset, contrast))) or min(offset, contrast) < 0:
            continue
        targets.append(target)
        centered += int(offset <= 1 and target > 0)
        displaced += int(offset >= 1 and contrast >= 3)
    n = len(targets)
    support = sum(targets)/sqrt(n) if n else None
    count = checks.get("check_event_count")
    scatter = checks.get("check_event_depth_scatter")
    fraction = checks.get("check_event_positive_fraction")
    flags = []
    if not n:
        flags.append("No usable pixel localization")
    elif displaced >= 2 and displaced * 2 >= n:
        flags.append("Repeated displaced pixel peaks")
    elif support <= 0:
        flags.append("No net dimming at the target")
    if count is None or not isfinite(count) or count < 2:
        flags.append("Fewer than two complete dips")
    elif count < 3 and not (support is not None and support >= 5 and
                           robust_stat is not None and robust_stat >= 10 and isfinite(robust_stat)):
        flags.append("Two dips without strong pixel and light-curve support")
    if scatter is not None and fraction is not None and scatter > 2 and fraction < 2/3:
        flags.append("Highly inconsistent event depths")
    if binary_evidence({}, gaia)["variable_velocity"]:
        flags.append("Gaia velocity variability")
    return dict(centered_sectors=centered, measured_sectors=n, attempted_sectors=len(seen), displaced_sectors=displaced,
                target_support=support, verification="review" if flags else "selected",
                concerns=" | ".join(flags))



def corroborated_screen(summary, checks, dv, gaia):
    """Experimental second policy. Require corroboration for ambiguous flags.

    All thresholds are exploratory. The odd-even statistic is used as an
    empirical score, not a probability. Preserve the strict flags for audit.
    """
    support = summary["target_support"]
    count = checks.get("check_event_count")
    scatter = checks.get("check_event_depth_scatter", float("nan"))
    fraction = checks.get("check_event_positive_fraction", float("nan"))
    odd = dv["tce_bin_oedp_stat"]
    single, multiple = dv["tce_max_sngle_ev"], dv["tce_max_mult_ev"]
    dominated = single >= multiple > 0
    flags = []
    if support is None or count is None or not isfinite(count) or count < 2:
        flags.append("Insufficient event coverage")
    elif count == 2:
        strong = support >= 5 and dv["tce_robstat"] >= 10
        consistent = (summary["centered_sectors"] >= 2 and support >= 3 and dv["tce_model_snr"] >= 10 and
                      0 <= scatter < .1 and fraction == 1 and 0 <= odd < 3)
        if not (strong or consistent):
            flags.append("Two dips without corroboration")
    elif support <= 0 and (dominated or count <= 3):
        flags.append("Weak recurrence and no net target dimming")
    if dominated and summary["displaced_sectors"] >= 2 and summary["displaced_sectors"]*2 >= summary["measured_sectors"]:
        flags.append("Repeated displacement with one dominant event")
    if dominated and scatter > 2 and fraction < 2/3:
        flags.append("Strongest event dominates inconsistent dips")
    if binary_evidence({}, gaia)["variable_velocity"] and odd >= 3:
        flags.append("Velocity variability and odd-even warning")
    return dict(corroborated="review" if flags else "selected", corroboration_flags=" | ".join(flags))
