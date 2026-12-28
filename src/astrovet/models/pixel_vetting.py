"""Measure the source of a transit in calibrated TESS SPOC target pixels."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


@dataclass
class TargetPixels:
    time: np.ndarray
    quality: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    target_xy: tuple[float, float]


def _btjd(header, time):
    if str(header.get("TIMEUNIT", "d")).strip() != "d" or "BJDREFI" not in header:
        raise ValueError("Expected TESS FITS times in BJD days")
    return time + (float(header["BJDREFI"]) - 2457000) + float(header.get("BJDREFF", 0))


def _target_xy(primary, aperture):
    wcs = WCS(aperture).celestial
    x, y = wcs.world_to_pixel_values(primary["RA_OBJ"], primary["DEC_OBJ"])
    return float(x), float(y)


def _check_identity(primary, tic, sector):
    if int(primary["TICID"]) != tic or int(primary["SECTOR"]) != sector:
        raise ValueError("Target pixel FITS TIC or sector does not match the event")


def read_target_pixels(path: Path, tic: int, sector: int) -> TargetPixels:
    with fits.open(path, memmap=False) as hdus:
        primary, table, aperture = hdus[0].header, hdus[1], hdus["APERTURE"].header
        _check_identity(primary, tic, sector)
        return TargetPixels(
            _btjd(table.header, table.data["TIME"]), np.array(table.data["QUALITY"]),
            np.array(table.data["FLUX"]), np.array(table.data["FLUX_ERR"]), _target_xy(primary, aperture),
        )


def transit_rows(time, period, epoch, duration_days):
    """Select only cadences needed for the in-transit and shoulder images."""
    if not np.isfinite([period, epoch, duration_days]).all() or not 0 < duration_days < period / 3:
        raise ValueError("Invalid ephemeris for pixel vetting")
    finite = np.isfinite(time)
    offset = np.full_like(time, np.nan, dtype=float)
    offset[finite] = (time[finite] - epoch + period / 2) % period - period / 2
    rows = np.flatnonzero(np.abs(offset) <= min(1.5 * duration_days, period * 0.45))
    events = np.rint((time[rows] - epoch) / period)
    distinct = np.unique(events)
    if len(distinct) > 8:
        keep = distinct[np.linspace(0, len(distinct) - 1, 8, dtype=int)]
        rows = rows[np.isin(events, keep)]
    return rows


def difference_image_checks(pixels: TargetPixels, period: float, epoch: float, duration_days: float):
    """Fit the dip location and compare it with the catalog target's WCS position."""
    subset = transit_rows(pixels.time, period, epoch, duration_days)
    indices = subset[pixels.quality[subset] == 0]
    if not len(indices):
        raise ValueError("No usable target pixels near the expected transits")
    phase = (pixels.time[indices] - epoch) / period
    event = np.rint(phase)
    offset = (phase - event) * period
    images, variances = [], []
    for k in np.unique(event):
        flags = event == k
        masks = [flags & (np.abs(offset) <= 0.40 * duration_days),
                 flags & (offset <= -0.75 * duration_days),
                 flags & (offset >= 0.75 * duration_days)]
        if min(mask.sum() for mask in masks) < 3:
            continue
        samples = [pixels.flux[indices[mask]] for mask in masks]
        uncertainty = [pixels.error[indices[mask]] for mask in masks]
        weights = (1, 0.5, 0.5)
        means = [np.mean(sample, axis=0, dtype=float) for sample in samples]
        variance = sum(
            w**2 * np.maximum(np.var(sample, axis=0, ddof=1), np.mean(err**2, axis=0)) / len(sample)
            for sample, err, w in zip(samples, uncertainty, weights)
        )
        images.append((means[1] + means[2]) / 2 - means[0])
        variances.append(variance)
    if not images:
        raise ValueError("No event has enough valid in-transit and shoulder frames")
    images, variances = np.asarray(images), np.asarray(variances)
    finite = np.isfinite(images) & np.isfinite(variances) & (variances > 0)
    weights = np.divide(1, variances, where=finite, out=np.zeros_like(variances))
    weighted = np.sum(np.where(finite, images, 0) * weights, axis=0)
    weights_sum = np.sum(weights, axis=0)
    good = weights_sum > 0
    if good.sum() < 9:
        raise ValueError("Too few usable pixels to localize the dip")

    y, x = np.indices(good.shape, dtype=float)
    tx, ty = pixels.target_xy
    if not (np.isfinite(tx) and np.isfinite(ty)
            and -0.5 <= tx <= x.max() + 0.5 and -0.5 <= ty <= y.max() + 0.5):
        raise ValueError("Catalog target falls outside the target pixel stamp")
    gy, gx = np.mgrid[0:y.max()+0.1:0.5, 0:x.max()+0.1:0.5]
    positions = np.vstack(([tx, ty], np.column_stack((gx.ravel(), gy.ravel()))))
    distance_squared = (x[good] - positions[:, 0, None])**2 + (y[good] - positions[:, 1, None])**2
    templates = np.exp(-distance_squared / (2 * 0.65**2))
    # Fit a constant background as a nuisance term before estimating signal S/N.
    w = weights_sum[good]
    templates -= np.average(templates, axis=1, weights=w)[:, None]
    norms = np.sqrt(np.sum(templates**2 * w, axis=1))
    scores = np.divide(templates @ weighted[good], norms, where=norms > 0, out=np.zeros_like(norms))
    peak = int(np.argmax(scores))
    snr, target_snr = float(scores[peak]), float(scores[0])
    px, py = positions[peak]
    distance = float(np.hypot(px - tx, py - ty))
    repeated = []
    for im, event_weights in zip(images, weights):
        wi = event_weights[good]
        signal = (templates[[0, peak]] @ (np.nan_to_num(im[good], nan=0) * wi))
        es = signal / np.maximum(1e-12, np.sqrt(np.sum(templates[[0, peak]]**2 * wi, axis=1)))
        if max(es) >= 3:
            repeated.append(bool(es[1] > es[0]))
    return {
        "pixel_event_count": len(images), "pixel_snr": snr, "pixel_target_snr": target_snr,
        "pixel_offset_pixels": distance,
        "pixel_off_target_significance": float(np.sqrt(max(0, max(0, snr)**2 - max(0, target_snr)**2))),
        "pixel_repeat_fraction": float(np.mean(repeated)) if repeated else 0.0,
        "pixel_peak_x": float(px), "pixel_peak_y": float(py),
        "pixel_target_x": tx, "pixel_target_y": ty,
    }


def tpf_url(lc_name):
    match = re.fullmatch(r"(tess\d+)-(s\d{4})-(\d{16})-(\d+)-s_lc\.fits", lc_name)
    if not match:
        raise ValueError(f"Expected a two-minute SPOC light-curve product: {lc_name}")
    _, sector, tic, _ = match.groups()
    folders = "/".join(tic[i:i+4] for i in range(0, 16, 4))
    return ("https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/tid/"
            f"{sector}/{folders}/{lc_name.replace('_lc.fits', '_tp.fits')}")


def read_sparse_target_pixels(session, url, lc_path, tic, sector, period, epoch, duration):
    """Read exact FITS rows by HTTP range and verify them against local LC cadences."""
    def read(first, last):
        with session.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=(12, 45), stream=True) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise ValueError("MAST did not honor the target-pixel byte range")
            if not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
                raise ValueError("MAST returned a different target-pixel byte range")
            data = response.content
            if len(data) != last - first + 1:
                raise ValueError("Incomplete MAST target-pixel byte range")
            return data

    def padded(size):
        return ((size + 2879) // 2880) * 2880

    beginning = read(0, 65535)
    primary = fits.Header.fromstring(beginning.decode("ascii", errors="replace"))
    _check_identity(primary, tic, sector)
    start = len(primary.tostring())
    header = fits.Header.fromstring(beginning[start:].decode("ascii", errors="replace"))
    start += len(header.tostring())
    width, count = header["NAXIS1"], header["NAXIS2"]
    ap_offset = start + padded(width * count + header["PCOUNT"])
    aperture = fits.Header.fromstring(read(ap_offset, ap_offset + 5759).decode("ascii", errors="replace"))
    if aperture.get("EXTNAME") != "APERTURE":
        raise ValueError("Unexpected TPF aperture layout")
    with fits.open(lc_path, memmap=False) as hdus:
        _check_identity(hdus[0].header, tic, sector)
        table = hdus[1].data
        lc_time = _btjd(hdus[1].header, table["TIME"])
        cadence = table["CADENCENO"]
        if len(lc_time) != count:
            raise ValueError("SPOC light curve and TPF have different row counts")
    rows = transit_rows(lc_time, period, epoch, duration)
    if not len(rows):
        raise ValueError("No expected pixel cadences in this sector")
    columns, offset = {}, 0
    for i in range(1, header["TFIELDS"] + 1):
        m = re.fullmatch(r"(\d*)([A-Z])", header[f"TFORM{i}"])
        if not m:
            raise ValueError("Unsupported variable-length TPF column")
        length, code = m.groups()
        n = int(length or 1)
        dtype = np.dtype({"D": ">f8", "E": ">f4", "J": ">i4", "I": ">i2", "B": "u1"}[code])
        columns[header[f"TTYPE{i}"]] = offset, dtype, n
        offset += n * dtype.itemsize
    if offset != width:
        raise ValueError("TPF column strides disagree with the FITS header")
    groups = np.split(rows, np.flatnonzero(np.diff(rows) > 80) + 1)
    chunks = {key: [] for key in ("TIME", "CADENCENO", "QUALITY", "FLUX", "FLUX_ERR")}
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        raw = read(start + first * width, start + (last + 1) * width - 1)
        for key, arrays in chunks.items():
            off, dt, n = columns[key]
            values = np.ndarray((last - first + 1, n), dt, raw, off, (width, dt.itemsize))
            arrays.append(values[group - first])
    arrays = {key: np.concatenate(parts) for key, parts in chunks.items()}
    time = _btjd(header, arrays["TIME"][:, 0])
    if not np.array_equal(arrays["CADENCENO"][:, 0], cadence[rows]) or not np.allclose(
        time, lc_time[rows], atol=5e-7, rtol=0
    ):
        raise ValueError("Remote TPF time or cadence does not match the cached light curve")
    shape = (-1, aperture["NAXIS2"], aperture["NAXIS1"])
    return TargetPixels(time, arrays["QUALITY"][:, 0], arrays["FLUX"].reshape(shape),
                        arrays["FLUX_ERR"].reshape(shape), _target_xy(primary, aperture))

def pixel_adjusted_score(base_score, evidence, policy):
    """Apply a validation-selected log-odds adjustment; unavailable pixels preserve the base score."""
    if not evidence or evidence.get("status", "measured") != "measured":
        return float(base_score)
    if not 0 <= base_score <= 1 or not np.isfinite(base_score):
        raise ValueError("Base score must be in [0, 1]")
    score = np.clip(base_score, 1e-8, 1 - 1e-8)
    log_odds = np.log(score / (1 - score))
    enough = evidence["pixel_event_count"] >= policy["min_events"]
    snr = evidence["pixel_snr"]
    offset = evidence["pixel_offset_pixels"]
    strength = evidence["pixel_off_target_significance"]
    fraction = evidence["pixel_repeat_fraction"]
    if (enough and snr >= 5 and offset >= policy["min_offset_pixels"]
            and strength >= policy["min_off_target_significance"] and fraction >= 0.66):
        log_odds -= policy["off_target_penalty"]
    elif enough and snr >= 7 and offset < 0.5:
        log_odds += policy["on_target_bonus"]
    elif enough and snr < 4:
        log_odds -= policy["weak_signal_penalty"]
    return float(1 / (1 + np.exp(-log_odds)))
