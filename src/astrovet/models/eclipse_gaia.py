"""Match Gaia DR3 radial velocities to TESS target positions."""

from time import sleep

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
import pandas as pd

COLUMNS = ["Source", "RAJ2000", "DEJ2000", "RUWE", "IPDfmp", "Gmag", "BP-RP", "e_RV",
           "o_RV", "RVgof", "RVchi2", "RVamp", "RVS/N", "Vbroad", "Plx"]


def match_gaia(candidates, stars):
    """Use propagated Gaia positions at J2000. Reject ambiguous or distant matches."""
    stars = stars.dropna(subset=["RAJ2000", "DEJ2000"]).copy()
    index = stars["_q"].to_numpy(dtype=int) - 1
    if (index < 0).any() or (index >= len(candidates)).any():
        raise ValueError("Malformed VizieR query index")
    stars["separation_arcsec"] = candidates[index].separation(
        SkyCoord(stars.RAJ2000, stars.DEJ2000, unit="deg")).arcsec
    close = stars.loc[stars.separation_arcsec <= 1.5]
    unique = close.loc[~close["_q"].duplicated(keep=False)].set_index("_q")
    return unique.reindex(np.arange(1, len(candidates) + 1))


def query_gaia(batch):
    from astroquery.vizier import Vizier

    catalog = Vizier(columns=COLUMNS, row_limit=-1,
                     vizier_server="vizier.cfa.harvard.edu", timeout=70)
    positions = SkyCoord(batch.RA_OBJ, batch.DEC_OBJ, unit="deg")
    for attempt in range(3):
        try:
            tables = catalog.query_region(positions, radius=5*u.arcsec, catalog="I/355/gaiadr3", cache=attempt == 0)
            stars = tables[0].to_pandas()
            if "_q" not in stars and len(batch) == 1:
                stars["_q"] = 1
            stars["Source"] = stars.Source.astype("string")
            matched = match_gaia(positions, stars)
            matched.index = batch.index
            return matched
        except Exception:
            if attempt == 2:
                raise
            sleep(2**attempt)
