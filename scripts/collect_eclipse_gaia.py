"""Optional Gaia DR3 cross-match using only public TESS target coordinates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from astrovet.models.eclipse_gaia import query_gaia


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/reports/eclipse_vetting"))
    args = parser.parse_args()
    coords = pd.read_csv(args.out / "measurements.csv", index_col="event")[["RA_OBJ", "DEC_OBJ"]]
    # The velocity screen is a fixed rule, so only validation and test require queries.
    directory = args.out.parent / "pixel_vetting/measurements"
    coords = coords.loc[[event for event in coords.index if (directory / f"{event}.json").exists()]]
    if len(coords) != 447:
        raise ValueError("Expected 217 validation and 230 test pixel measurements")
    batches = [coords.iloc[start:start+20] for start in range(0, len(coords), 20)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = []
        for matched in executor.map(query_gaia, batches):
            results.append(matched)
            print(sum(map(len, results)), "of", len(coords), flush=True)
    pd.concat(results).to_csv(args.out / "gaia_dr3.csv")


if __name__ == "__main__":
    main()
