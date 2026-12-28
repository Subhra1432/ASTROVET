"""Features from SPOC difference-image centroid offsets in the DV TCE table."""

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from astrovet.ids import make_canonical_candidate_id, parse_candidate_string


CENTROID_COLUMNS = ("tce_dicco_msky", "tce_ditco_msky")
CENTROID_FEATURE_NAMES = tuple(
    f"dv_{source}_{measurement}"
    for source in ("out_of_transit", "catalog_target")
    for measurement in ("offset_arcsec", "uncertainty_arcsec", "significance", "available")
)


def dv_candidate_id(tic_id: int, number: int, sectors: str) -> str:
    """Canonical ID of the SPOC search event, including both sector endpoints."""
    match = re.fullmatch(r"s(\d+)(?:-s(\d+))?", sectors)
    if not match:
        raise ValueError(f"Unexpected SPOC search sector: {sectors}")
    start, stop = match.groups()
    sector = str(int(start))
    if stop and int(stop) != int(start):
        sector += f"-{int(stop)}"
    return make_canonical_candidate_id(tic_id, number, sector)


def centroid_features(measurements: Mapping[str, object]) -> np.ndarray:
    """Encode offsets, treating SPOC's invalid offset/uncertainty pairs as missing."""
    values = []
    maximum = np.finfo(np.float32).max
    for column in CENTROID_COLUMNS:
        try:
            offset = float(measurements[column])
            uncertainty = float(measurements[f"{column}_err"])
        except (KeyError, TypeError, ValueError, OverflowError):
            values.extend((np.nan, np.nan, np.nan, 0.0))
            continue
        valid = np.isfinite(offset) and offset >= 0 and np.isfinite(uncertainty) and uncertainty > 0
        significance = offset / uncertainty if valid else np.nan
        if valid and max(offset, uncertainty, significance) <= maximum:
            values.extend((offset, uncertainty, significance, 1.0))
        else:
            values.extend((np.nan, np.nan, np.nan, 0.0))
    return np.asarray(values, dtype=np.float32)


def read_dv_candidate(path: str | Path, candidate_id: str) -> dict:
    """Read a unique SPOC DV row for the full event identity."""
    tic_id, number, _ = parse_candidate_string(candidate_id)
    tables = pd.read_csv(path, comment="#", low_memory=False)
    candidates = tables.loc[(tables.ticid == tic_id) & (tables.tce_plnt_num == number)]
    matches = [
        row for row in candidates.to_dict("records")
        if dv_candidate_id(tic_id, number, row["sectors"]) == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one SPOC DV row for {candidate_id}; found {len(matches)}")
    row = matches[0]
    fields = ("tce_period", "tce_time0bt", "tce_duration", "tce_depth")
    values = np.asarray([row[field] for field in fields], dtype=float)
    if not np.isfinite(values).all() or (values[[0, 2]] <= 0).any():
        raise ValueError(f"SPOC DV timing or depth is invalid for {candidate_id}")
    return row
