"""The classifier must reject SSL checkpoints with unverifiable host provenance."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_ssl_physics_fusion import verify_ssl_host_partition


def test_ssl_host_partition_rejects_mismatched_manifest_and_holdout_host(tmp_path):
    path = tmp_path / "split.json"
    path.write_text("split version 1", encoding="utf-8")
    split = {"train": [1], "validation": [2], "calibration": [3], "test": [4]}
    provenance = {
        "training_host_split_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "data_source": "REAL_TESS_FITS",
        "input_mode": "directory",
        "num_light_curve_files_used": 1,
        "files_metadata": [{"tic_id": 1, "views_extracted": 5}],
    }
    encoder = SimpleNamespace(provenance=provenance)
    verify_ssl_host_partition(encoder, path, split)
    encoder.provenance["files_metadata"][0]["tic_id"] = 4
    with pytest.raises(ValueError, match="non-training"):
        verify_ssl_host_partition(encoder, path, split)
    encoder.provenance["files_metadata"][0]["tic_id"] = 1
    path.write_text("split version 2", encoding="utf-8")
    with pytest.raises(ValueError, match="exact host split"):
        verify_ssl_host_partition(encoder, path, split)


def test_ssl_host_partition_rejects_overlap(tmp_path):
    path = tmp_path / "split.json"
    path.write_text("split", encoding="utf-8")
    split = {"train": [1], "validation": [1], "calibration": [3], "test": [4]}
    with pytest.raises(ValueError, match="Host overlap"):
        verify_ssl_host_partition(SimpleNamespace(provenance={}), path, split)
