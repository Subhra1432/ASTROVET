"""Combine SPOC light curves while preserving time gaps and orbital parity."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from .normalization import segment_and_normalize_lightcurve
from .quality import filter_quality_cadences
from ..models.vetting_checks import APERTURE_KEYS, event_checks


@dataclass
class StitchedLightCurve:
    time: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    check_time: np.ndarray
    corrected: np.ndarray
    aperture: np.ndarray
    metadata: dict
    sectors: list

    def checks(self, row):
        return event_checks(self.check_time, self.corrected, self.aperture, row, self.metadata)


def stitch_spoc(paths, tic, row):
    """Normalize each sector before merging. Use a single epoch for all event numbers."""
    period, epoch, hours = (float(row[k]) for k in ("tce_period", "tce_time0bt", "tce_duration"))
    if not np.isfinite([period, epoch, hours]).all() or not 0 < hours < 24*period:
        raise ValueError("Invalid ephemeris")
    if int(row.get("ticid", tic)) != tic:
        raise ValueError("Wrong TIC in DV record")
    parts, audit, headers = [], [], []
    seen = set()
    for path in paths:
        with fits.open(Path(path), memmap=False) as hdus:
            primary = hdus[0].header
            sector = int(primary["SECTOR"])
            if int(primary["TICID"]) != tic or sector in seen:
                raise ValueError("Wrong TIC or duplicate sector")
            seen.add(sector)
            header, table = hdus[1].header, hdus[1].data
            if header["TIMEUNIT"] != "d" or header.get("TIMESYS", "TDB") != "TDB":
                raise ValueError("Expected TDB days")
            offset = float(header["BJDREFI"]) - 2457000 + float(header.get("BJDREFF", 0))
            time = table["TIME"].astype(float) + offset
            pdc = table["PDCSAP_FLUX"].astype(float)
            sap = table["SAP_FLUX"].astype(float)
            err = table["PDCSAP_FLUX_ERR"].astype(float)
            quality = table["QUALITY"].astype(int)
            info = [header.get(key, primary.get(key, np.nan)) for key in APERTURE_KEYS]
        t, f, fe, report = filter_quality_cadences(time, pdc, err, quality)
        good = (quality == 0) & np.isfinite(time) & np.isfinite(pdc)
        rec = dict(sector=sector, total=len(time), retained=len(t), transit_points=0,
                   transit_numbers=[], quality=report)
        audit.append(rec)
        if not len(t):
            continue
        normalized = segment_and_normalize_lightcurve(
            t, f, fe, ephemeris_period_days=period, ephemeris_epoch_btjd=epoch,
            ephemeris_duration_hours=hours)
        cycles = (normalized.time - epoch)/period
        inside = np.abs(cycles-np.rint(cycles))*period <= hours/48
        rec.update(transit_points=int(inside.sum()),
                   transit_numbers=np.unique(np.rint(cycles[inside]).astype(int)).tolist())
        # Eclipse checks use undetrended, quality-zero photometry, with each
        # aperture on a common scale across changes in the photometric mask.
        def relative(a):
            a = a[good]
            valid = a[np.isfinite(a) & (a > 0)]
            return a/np.median(valid) if len(valid) else np.full_like(a, np.nan)
        parts.append((normalized.time, normalized.flux_detrended, normalized.flux_err_norm,
                      time[good], relative(pdc), relative(sap)))
        headers.append(info)
    if not parts:
        raise ValueError("No usable photometry")
    arrays = [np.concatenate(values) for values in zip(*parts)]
    for start in (0, 3):
        _, indices = np.unique(arrays[start], return_index=True)
        for j in range(start, start+3):
            arrays[j] = arrays[j][indices]
    metadata = {}
    for name, values in zip(APERTURE_KEYS, np.asarray(headers, dtype=float).T):
        finite = values[np.isfinite(values)]
        metadata["check_fits_"+name.lower()] = float(np.median(finite)) if len(finite) else np.nan
    return StitchedLightCurve(*arrays, metadata, sorted(audit, key=lambda item:item["sector"]))

