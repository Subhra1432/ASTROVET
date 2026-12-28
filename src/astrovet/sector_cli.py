"""Verify a shortlisted multi-sector event with local light curves and target pixels."""
import json
from pathlib import Path

import click
import pandas as pd
from astropy.io import fits

from astrovet.ids import parse_candidate_string
from astrovet.lightcurves.stitching import stitch_spoc
from astrovet.models.pixel_vetting import (
    difference_image_checks, read_target_pixels, read_sparse_target_pixels, tpf_url,
)
from astrovet.models.sector_verification import verify_shortlist, corroborated_screen


def sector_paths(paths, tic):
    result = {}
    for path in paths:
        header = fits.getheader(path)
        sector = int(header["SECTOR"])
        if int(header["TICID"]) != tic or sector in result:
            raise ValueError("Unexpected star or duplicate sector")
        result[sector] = path
    return result


def verify_files(candidate, table, curves, pixels, gaia_table, fetch):
    tic, number, run = parse_candidate_string(candidate)
    start, stop = map(int, run.split("-"))
    if start >= stop or f"-s{start:04d}-s{stop:04d}_" not in table.name:
        raise ValueError("Use the original SPOC DV filename for this multi-sector run")
    rows = pd.read_csv(table, comment="#", dtype={"tce_sectors": str}, low_memory=False)
    match = rows.loc[(rows.ticid == tic) & (rows.tce_plnt_num == number)]
    if len(match) != 1:
        raise ValueError("Expected a unique TIC and signal number in the DV table")
    row = match.iloc[0].to_dict()
    expected = {i for i, bit in enumerate(row["tce_sectors"]) if bit == "1"}
    light = sector_paths(curves, tic)
    stamps = sector_paths(pixels, tic)
    if (len(expected) < 2 or min(expected) < start or max(expected) > stop
            or set(light) != expected or not set(stamps) <= expected):
        raise ValueError("Light curves must cover exactly the contributing sectors in SPOC")
    curve = stitch_spoc([light[s] for s in sorted(expected)], tic, row)
    gaia = None
    if gaia_table:
        catalog = pd.read_csv(gaia_table, index_col=0, dtype={"Source": str})
        if not catalog.index.is_unique:
            raise ValueError("Duplicate Gaia keys")
        gaia = catalog.loc[f"{tic}-{number}-S{start}-{stop}"].to_dict()
    args = row["tce_period"], row["tce_time0bt"], row["tce_duration"]/24
    evidence = []
    for sec in curve.sectors:
        if not sec["transit_points"]:
            continue
        s = sec["sector"]
        if s in stamps:
            data = read_target_pixels(stamps[s], tic, s)
        elif fetch:
            import requests
            with requests.Session() as session:
                data = read_sparse_target_pixels(session, tpf_url(light[s].name), light[s], tic, s, *args)
        else:
            raise ValueError(f"Provide target pixels for sector {s} or use --fetch-pixels")
        try:
            ev = dict(status="measured", **difference_image_checks(data, *args))
        except ValueError as exc:
            ev = dict(status="unavailable", reason=str(exc))
        evidence.append(dict(sector=s, **ev))
    result = verify_shortlist(evidence, curve.checks(row), row["tce_robstat"], gaia)
    result.update(corroborated_screen(result, curve.checks(row), row, gaia))
    return dict(candidate=candidate, gaia_supplied=gaia is not None, evidence=evidence, **result,
                interpretation="Experimental follow-up routing. Selection does not confirm a planet.")


FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.command("verify-sectors")
@click.option("--candidate-id", required=True)
@click.option("--spoc-dv-table", type=FILE, required=True)
@click.option("--light-curve", multiple=True, required=True, type=FILE)
@click.option("--target-pixels", multiple=True, type=FILE)
@click.option("--gaia-table", type=FILE)
@click.option("--fetch-pixels", is_flag=True, help="Download matching SPOC pixel cadences when needed.")
def verify_sectors(candidate_id, spoc_dv_table, light_curve, target_pixels, gaia_table, fetch_pixels):
    """Check a shortlisted multi-sector candidate. Repeat file options for each sector."""
    import requests
    try:
        result = verify_files(candidate_id, spoc_dv_table, light_curve, target_pixels, gaia_table, fetch_pixels)
        click.echo(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, requests.RequestException) as exc:
        raise click.ClickException(str(exc)) from exc

