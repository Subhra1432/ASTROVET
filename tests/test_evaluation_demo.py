"""Model test demo checks independent of a user's saved reports."""
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from astrovet.ui.evaluation_api import (
    build_evaluation_payload,
    evaluate_uploaded_dataset,
    render_live_eval_chart_png,
)


def test_desktop_benchmark_is_separate_from_saved_runs(tmp_path):
    reports = tmp_path / "history"
    reports.mkdir()
    bundle = tmp_path / "application"
    base = bundle / "artifacts/reports"
    (base / "research_figures").mkdir(parents=True)
    (bundle / "docs").mkdir()
    (bundle / "docs/ssl_ablation_comparison.json").write_text('{"test_events": 4}')
    (base / "research_figures/training_data_learning_curve.json").write_text('{"summary":[{}]}')
    (base / "training_evaluation_report.json").write_text('{"test_evaluation":{"ranking":{"roc_auc":0.9}}}')
    run = {"candidate_id": "demo", "astrovet_raw_score": 0.4, "transit_snr": 25}
    (reports / "_session_runs.json").write_text(json.dumps([run, dict(run, astrovet_raw_score=0.6)]))
    (reports / "frozen_model_host_bootstrap_v3.json").write_text('{"test_events":999}')
    (base / "frozen_model_host_bootstrap_v3.json").write_text(
        '{"test_events":4, "test_hosts":3, "host_partition_overlap":0}')
    with patch("sys.frozen", True, create=True):
        data = build_evaluation_payload(reports, bundle)
    assert data["recent_inputs"] == [dict(run, astrovet_raw_score=0.6)]
    assert data["ssl_ablation"]["test_events"] == 4
    fusion, legacy = data["models"]
    assert [r["split"] for r in fusion["runs"]] == ["held_out_test", "validation_and_training"]
    counts = fusion["runs"][0]["sample_counts"]
    assert (counts["events"], counts["hosts"], counts["host_overlap"]) == (4, 3, 0)
    assert legacy["runs"][0]["test_evaluation"]["ranking"]["roc_auc"] == 0.9


@pytest.mark.parametrize("chart", ["frozen_metrics_ci", "threshold_tradeoff", "learning_curve",
                                   "injection_depth", "injection_period_duration", "session_overview"])
def test_missing_data_does_not_render_empty_axes(tmp_path, chart):
    with pytest.raises(ValueError):
        render_live_eval_chart_png(chart, tmp_path, tmp_path)


def test_learning_curve_is_not_a_test_split(tmp_path):
    figures = tmp_path / "artifacts/reports/research_figures"
    figures.mkdir(parents=True)
    (figures / "training_data_learning_curve.json").write_text('{"summary":[{}]}')
    payload = build_evaluation_payload(tmp_path, tmp_path)
    assert [r["split"] for r in payload["models"][0]["runs"]] == ["validation_and_training"]
    assert payload["models"][1]["runs"] == []
    assert payload["recent_inputs"] == []


def test_dynamic_evaluation_consistent_across_formats(tmp_path):
    csv = b"label,score\nCP,0.91\nKP,0.67\nFP,0.59\nFA,0.06\n"
    buf = io.BytesIO()
    np.savez(buf, y=[1,1,0,0], y_score=[0.91,0.67,0.59,0.06])
    for name, contents in (("example.csv",csv),("example.npz",buf.getvalue())):
        result = evaluate_uploaded_dataset(contents, name, tmp_path, tmp_path, 0.6)
        assert result["confusion_matrix"] == [[2, 0], [0, 2]]
        assert result["metrics"]["accuracy"] == 1
        assert (tmp_path / Path(result["figure_url"]).name).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_uploaded_dataset(csv.replace(b"0.91", b"91"), "bad.csv", tmp_path, tmp_path)
    with pytest.raises(ValueError, match="threshold"):
        evaluate_uploaded_dataset(csv, "test.csv", tmp_path, tmp_path, float("nan"))
    np.savez(buf := io.BytesIO(), y=[1,0,0,1], y_score=[0.9])
    with pytest.raises(ValueError, match="one score"):
        evaluate_uploaded_dataset(buf.getvalue(), "bad.npz", tmp_path, tmp_path)
