"""Retrieve and cache pixel-level measurements for the matched benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from threading import local

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from compare_centroid_catboost import verify_nasa_scores
from astrovet.models.centroid import dv_candidate_id
from astrovet.models.pixel_vetting import difference_image_checks, read_sparse_target_pixels, tpf_url


def matched_rows(features, splits, cohort_file, reference):
    with np.load(features, allow_pickle=False) as archive:
        cohort = pd.read_csv(cohort_file, low_memory=False).iloc[archive["row_ids"]].reset_index(drop=True)
        row_ids = archive["row_ids"]
        np.testing.assert_array_equal(cohort.ticid, archive["hosts"])
        np.testing.assert_array_equal(cohort.target, archive["y"])
    keys = [dv_candidate_id(r.ticid, r.tce_plnt_num, r.sectors) for r in cohort.itertuples()]
    catalog, matched = verify_nasa_scores(cohort, keys, reference / "nasa_labeled.csv", reference / "nasa_unlabeled.csv")
    split = json.loads(splits.read_text(encoding="utf-8"))
    return cohort.assign(event=keys, matched=matched, row_id=row_ids, exominer=catalog.score,
                         validation=np.isin(row_ids, split["validation"]["row_ids"]),
                         test=np.isin(row_ids, split["test"]["row_ids"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "splits", "cohort", "reference", "fits-dir", "audit", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    rows = matched_rows(args.features, args.splits, args.cohort, args.reference)
    rows = rows[rows.matched & (rows.validation | rows.test)]
    audit = pd.read_csv(args.audit)
    priority = set(audit.loc[audit.new_alert_at_equal_recall, "event"])
    rows = rows.assign(priority=rows.event.isin(priority)).sort_values(["priority", "validation"], ascending=False)
    manifest = json.loads((args.fits_dir / "download_manifest.json").read_text(encoding="utf-8"))
    files = {(int(r["tic_id"]), int(r["sector"])): r for r in manifest["files"]
             if r["status"] in ("DOWNLOADED", "CACHED")}
    args.output.mkdir(parents=True, exist_ok=True)
    thread = local()

    def one(row):
        path = args.output / f"{row.event}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("status") == "measured":
                return cached
        result = {"event": row.event, "status": "unavailable"}
        try:
            sector = int(row.sectors.split("-")[0][1:])
            file = files[row.ticid, sector]
            url = tpf_url(file["product_filename"])
            result["source"] = url
            if not hasattr(thread, "session"):
                thread.session = requests.Session()
                policy = Retry(total=1, backoff_factor=0.2, status_forcelist=(429, 500, 502, 503, 504))
                thread.session.mount("https://", HTTPAdapter(max_retries=policy))
            params = row.tce_period, row.tce_time0bt, row.tce_duration / 24
            source = read_sparse_target_pixels(thread.session, url,
                                               args.fits_dir / Path(file["path"]).name,
                                               row.ticid, sector, *params)
            result.update(difference_image_checks(source, *params), status="measured")
        except (OSError, LookupError, ValueError, requests.RequestException) as exc:
            result["reason"] = f"{type(exc).__name__}: {exc}"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        tmp.replace(path)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, row) for row in rows.itertuples()]
        good = 0
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            good += result["status"] == "measured"
            if i % 25 == 0 or i == len(futures):
                print(f"{i}/{len(futures)} processed, {good} measured", flush=True)


if __name__ == "__main__":
    main()
