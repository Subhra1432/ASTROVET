"""Extract just the verified test rows used by the offline model check."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = json.loads((ROOT / "artifacts/reports/frozen_model_host_bootstrap_v3.json").read_text())
    source = ROOT.parent / "ASTROVET_data/artifacts/models/planet_disposition_prototype/ssl_physics_fusion"
    features = source / "planet_fusion_features.npz"
    splits = source / "astrovet_ssl_physics_fusion_splits.json"
    if not features.exists() or not splits.exists():
        if output.exists():
            raise RuntimeError("Cannot verify the existing test sample without the feature bundle.")
        print("No feature bundle. Desktop verification will check saved results only.")
        return
    for key, path in (("features", features), ("splits", splits),
                      ("model", ROOT / "artifacts/models/fusion_classifier.joblib")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][key]["sha256"]:
            raise ValueError(f"{key} does not match the saved test results")
    partitions = json.loads(splits.read_text())
    test = partitions["test"]
    for name, split in partitions.items():
        if name != "test" and set(test["hosts"]).intersection(split["hosts"]):
            raise ValueError(f"Test stars also present in {name}")
    with np.load(features, allow_pickle=False) as data:
        keep = np.isin(data["hosts"], test["hosts"])
        if not np.array_equal(keep, np.isin(data["row_ids"], test["row_ids"])):
            raise ValueError("Test stars and test row IDs disagree")
        stars = np.unique(data["hosts"][keep]).size
        if keep.sum() != report["test_events"] or stars != report["test_hosts"]:
            raise ValueError("Test sample size differs from the saved evaluation")
        output.parent.mkdir(parents=True, exist_ok=True)
        # No source IDs, training examples or original FITS files are needed.
        np.savez_compressed(output, X=data["X"][keep], y=data["y"][keep],
                            feature_names=data["feature_names"], test_hosts=stars)


if __name__ == "__main__":
    main()
