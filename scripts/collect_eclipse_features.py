"""Rebuild the original event features and measure unresolved eclipse signatures."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from threadpoolctl import threadpool_limits

from astrovet.models.centroid import CENTROID_FEATURE_NAMES, centroid_features, dv_candidate_id
from astrovet.models.dv_vetting import DV_COLUMNS, vetting_features
from astrovet.models.eclipse import read_eclipse_features
from astrovet.models.vetting_checks import light_curve_checks


def load_data(root):
    features = root / "artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    with np.load(features / "planet_fusion_features.npz", allow_pickle=False) as archive:
        data = {field: archive[field] for field in ("X", "y", "hosts", "row_ids", "feature_names")}
    cohort = pd.read_csv(root / "labels/planet_cohort/planet_disposition_cohort.csv", low_memory=False)
    cohort = cohort.iloc[data["row_ids"]].reset_index(drop=True)
    np.testing.assert_array_equal(cohort.ticid, data["hosts"])
    np.testing.assert_array_equal(cohort.target, data["y"])
    np.testing.assert_array_equal(cohort.disposition.map({"CP": 1, "KP": 1, "FP": 0, "FA": 0}), data["y"])
    events = np.array([dv_candidate_id(row.ticid, row.tce_plnt_num, row.sectors)
                       for row in cohort.itertuples()])
    if len(events) != len(np.unique(events)):
        raise ValueError("Duplicate compound TCE identifiers")
    return data, cohort, events, features


def measure(args):
    path, tic, sector, row = args
    h = fits.getheader(path)
    coords = {key: h.get(key) for key in ("RA_OBJ", "DEC_OBJ", "PMRA", "PMDEC")}
    return {
        **coords,
        **dict(zip(CENTROID_FEATURE_NAMES, centroid_features(row))),
        **vetting_features(row, ("eclipse", "shape", "robustness")),
        **light_curve_checks(path, row),
        **read_eclipse_features(path, tic, sector, row),
    }


def main():
    from compare_centroid_catboost import CENTROIDS, verify_dv_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../ASTROVET_data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/reports/eclipse_vetting"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.data_root
    _, cohort, events, _ = load_data(root)
    columns = list(dict.fromkeys((*CENTROIDS, *DV_COLUMNS, "tce_time0bt", "tce_duration", "tce_depth", "tce_period")))
    dv = verify_dv_rows(cohort, root / "raw/mast_tce_single_sector", columns).to_dict("records")
    directory = root / "raw/planet_disposition_lc_batch"
    manifest = json.loads((directory / "download_manifest.json").read_text(encoding="utf-8"))
    files = {
        (int(row["tic_id"]), int(row["sector"])): directory / Path(row["path"]).name
        for row in manifest["files"] if row["status"] in ("DOWNLOADED", "CACHED")
    }
    tasks = []
    for item, row in zip(cohort.itertuples(), dv):
        tic, sector = int(item.ticid), int(item.sectors.split("-")[0][1:])
        tasks.append((files[tic, sector], tic, sector, row))
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        for idx, result in enumerate(pool.map(measure, tasks, chunksize=8), 1):
            results.append(result)
            if idx % 200 == 0:
                print(idx, "of", len(tasks), flush=True)
    table = pd.DataFrame(results, index=pd.Index(events, name="event"))
    table.to_csv(args.out / "measurements.csv", float_format="%.17g")
    print("Saved", table.shape, flush=True)


if __name__ == "__main__":
    main()
