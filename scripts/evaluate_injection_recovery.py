"""Reproducible validation-only injections; never generate planet dispositions.

Run the production normalization and BLS search on unmasked injected data.
Paired before/after light curves isolate injected depth from native variability.
Known-ephemeris detrending is evaluated separately, never called blind recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astrovet.lightcurves.reader import read_tess_fits_lightcurve  # noqa: E402
from astrovet.lightcurves.quality import filter_quality_cadences  # noqa: E402
from astrovet.lightcurves.normalization import segment_and_normalize_lightcurve  # noqa: E402
from astrovet.views.periodogram import compute_bls_periodogram  # noqa: E402


def transit_shape(time, period, epoch, duration_hours):
    """Trapezoidal injected profile with 20% ingress/egress; one at full depth."""
    distance = np.abs((time - epoch + period / 2) % period - period / 2)
    half_duration = duration_hours / 48
    return np.clip((half_duration - distance) / (0.4 * half_duration), 0, 1)


def matches_injection(result, time, period, epoch, duration):
    if not result.get("is_available"):
        return False
    if abs(result["best_period_days"] / period - 1) > 0.01:
        return False
    actual = transit_shape(time, period, epoch, duration) > 0
    recovered = transit_shape(time, result["best_period_days"], result["best_t0_btjd"], result["best_duration_hours"]) > 0
    union = np.sum(actual | recovered)
    # Require matching observed transit windows, not just a nearby period.
    return bool(union and np.sum(actual & recovered) / union >= 0.3)


def summarize(rows):
    return {
        "trials": len(rows),
        "blind_bls_new_signal_recovery_fraction": float(np.mean([r["blind_recovered"] for r in rows])),
        "blind_mean_depth_retention": float(np.mean([r["blind_depth_retention"] for r in rows])),
        "protected_mean_depth_retention": float(np.mean([r["protected_depth_retention"] for r in rows])),
        "protected_median_depth_retention": float(np.median([r["protected_depth_retention"] for r in rows])),
        "native_signal_confounded_trials": sum(r["control_matches_injection"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raw = read_tess_fits_lightcurve(args.fits)
    t, f, fe, _ = filter_quality_cadences(raw.time, raw.flux, raw.flux_err, raw.quality)
    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]
    if len(t) < 500 or np.ptp(t) < 24:
        parser.error("Use a real baseline with >=500 valid cadences spanning >=24 days.")
    rng = np.random.default_rng(args.seed)
    controlled_t = np.arange(0, 27, 10 / 1440)
    controlled_t = controlled_t[(controlled_t < 13) | (controlled_t > 14)]
    baselines = {
        "observed_spoc": (t, f, fe),
        "controlled_white_noise": (controlled_t, 1 + rng.normal(0, 300e-6, len(controlled_t)), np.full(len(controlled_t), 300e-6)),
    }
    rows = []
    for regime, (time, base_flux, errors) in baselines.items():
        base = segment_and_normalize_lightcurve(time, base_flux, errors)
        control = compute_bls_periodogram(base.time, base.flux_detrended, base.flux_err_norm)
        for period, duration, depth in itertools.product((1.5, 3.5, 7., 12.), (1., 2.5, 4.), (200, 500, 1000, 2500, 5000)):
            epoch = float(time[0] + 0.37 * period)
            shape = transit_shape(time, period, epoch, duration)
            injected_flux = base_flux * (1 - depth * 1e-6 * shape)
            blind = segment_and_normalize_lightcurve(time, injected_flux, errors)
            ephemeris = dict(ephemeris_period_days=period, ephemeris_epoch_btjd=epoch, ephemeris_duration_hours=duration)
            protected_base = segment_and_normalize_lightcurve(time, base_flux, errors, **ephemeris)
            protected_injected = segment_and_normalize_lightcurve(time, injected_flux, errors, **ephemeris)
            denominator = np.dot(shape, shape) * depth * 1e-6
            recovered = compute_bls_periodogram(blind.time, blind.flux_detrended, blind.flux_err_norm)
            control_matches = matches_injection(control, time, period, epoch, duration)
            observed_events = len(np.unique(np.rint((time[shape > 0] - epoch) / period)))
            rows.append({
                "regime": regime, "is_validation_fixture": True,
                "period_days": period, "duration_hours": duration, "depth_ppm": depth, "epoch": epoch,
                "observed_transits": observed_events,
                "blind_depth_retention": float(np.dot(base.flux_detrended - blind.flux_detrended, shape) / denominator),
                "protected_depth_retention": float(np.dot(protected_base.flux_detrended - protected_injected.flux_detrended, shape) / denominator),
                "control_matches_injection": control_matches,
                "blind_recovered": bool(observed_events >= 2 and not control_matches and matches_injection(recovered, time, period, epoch, duration) and recovered.get("peak_snr", 0) >= 5),
                "bls": {k: recovered.get(k) for k in ("is_available", "reason", "best_period_days", "best_t0_btjd", "best_duration_hours", "peak_snr")},
            })
        print(f"Completed {regime}: {len(rows)} total injections", flush=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "scientific_status": "SYNTHETIC VALIDATION ONLY; no observed candidate classifications",
        "input_path": str(args.fits.resolve()), "input_sha256": hashlib.sha256(args.fits.read_bytes()).hexdigest(),
        "method": "Paired injected-minus-original detrending; blind search receives no injected ephemeris; protected detrending receives known ephemeris only for retention measurement.",
        "recovery_rule": "BLS peak significance >=5; fundamental period within1%; observed window IoU>=0.3; >=2 observed events; no matching un-injected control signal. Harmonics count as misses.",
        "limitations": ["One observed host and one white-noise baseline; not a population completeness estimate.", "BLS search only; TLS and final classifier recovery are not measured.", "Trapezoidal injections do not span all astrophysical transit shapes."],
        "overall": summarize(rows),
        "by_regime": {k: summarize([r for r in rows if r["regime"] == k]) for k in baselines},
        "by_depth": {str(k): summarize([r for r in rows if r["depth_ppm"] == k]) for k in (200, 500, 1000, 2500, 5000)},
        "trials": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
