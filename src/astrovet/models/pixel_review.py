"""Optional high-precision routing after vetting. Keep scores unchanged."""
from math import isfinite


def route_candidate(accepted, pixels):
    """A lone displaced pixel event warrants human inspection, not a rejection."""
    if not accepted:
        return "not_selected"
    if pixels and pixels.get("status") == "measured" and pixels.get("pixel_event_count") == 1:
        offset = pixels.get("pixel_offset_pixels")
        strength = pixels.get("pixel_off_target_significance")
        if (offset is not None and strength is not None and isfinite(offset) and isfinite(strength)
                and offset >= 2.0 and strength >= 3.0):
            return "review"
    return "selected"

