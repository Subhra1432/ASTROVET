import csv
import json
from pathlib import Path

import pytest

from astrovet.explain.review_exports import prepare_exports, report_data
from astrovet.ui.run_history import save_run
from astrovet.ui.evaluation_api import build_reports_index


def example():
    return {
        "candidate_id": "99-1-S1", "run_id": "a"*32, "score_type": "archive_v5",
        "class_or_triage_state": "FALSE_POSITIVE_LIKE", "astrovet_raw_score": .4,
        "baseline_score": .63, "baseline_execution_mode": "CATALOG",
        "score_explanation": {
            "primary": {"score": .4, "threshold": .48, "selected": False,
                        "effects": [{"feature": "tce_depth", "contribution": -.5}]},
            "verification": {"status": "disagrees", "score": .88, "threshold": .645,
                             "selected": True, "profile": [None, .99]+[1.]*198},
        },
    }


def test_exports_share_run_and_scale(tmp_path):
    a = example()
    save_run(tmp_path, a)
    result = prepare_exports(a, tmp_path)
    files = {k: tmp_path/a["run_id"]/Path(v).name for k, v in result["files"].items()}
    assert all(f.is_file() for f in files.values())
    with files["csv"].open(encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    info = json.loads(files["json"].read_text())
    for field in ("primary_score", "primary_cutoff", "v7_score", "v7_cutoff", "exominer_score"):
        assert float(row[field]) == info[field]
    assert row["decision"] == "FALSE_POSITIVE_LIKE"
    assert row["v7_status"] == "disagrees"
    assert info["tree_shap_mean_raw"][0]["contribution"] == -.5
    with files["profile_csv"].open() as f:
        bins = list(csv.reader(f))
    assert len(bins) == 201 and bins[1][1] == "" and bins[2][1] == "0.99"
    for key in ("tree_shap", "profile"):
        assert files[key].read_bytes().startswith(b"\x89PNG")
    assert prepare_exports(a, tmp_path) == result


def test_repeated_candidates_remain_distinct(tmp_path):
    ids = set()
    for token in "ab":
        a = example()
        a["run_id"] = token*32
        ids.add(a["run_id"])
        a["score_explanation"] = {"verification": {"status": "skipped", "message": "Below gate."}}
        save_run(tmp_path, a)
        result = prepare_exports(a, tmp_path)
        assert set(result["files"]) == {"json", "csv"}
        assert a["run_id"] in result["files"]["json"]
        assert result["summary"]["v7_score"] is None
    assert {r["run_id"] for r in build_reports_index(tmp_path, tmp_path)["runs"]} == ids


def test_legacy_and_missing_values():
    data = report_data({"run_id": "c"*32, "candidate_id": "3-1-S2", "astrovet_raw_score": 0})
    assert data["primary_score"] == 0
    assert data["v7_status"] == "not_applicable"
    assert data["exominer_score"] is None
    assert not data["tree_shap_mean_raw"]


def test_invalid_run_id(tmp_path):
    with pytest.raises(ValueError):
        prepare_exports(dict(example(), run_id="../other"), tmp_path)
