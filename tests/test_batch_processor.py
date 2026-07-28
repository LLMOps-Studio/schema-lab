import json
from unittest.mock import MagicMock, patch

import pytest

from schema_lab.monitoring.batch_processor import SchemaBatchProcessor


@pytest.fixture
def processor(tmp_path):
    data_path = tmp_path / "synthetic_cvs.json"
    data_path.write_text(
        json.dumps(
            [
                {"id": 1, "text": "ok cv"},
                {"id": 2, "text": "missing field cv"},
                {"id": 3, "text": "wrong type cv"},
            ]
        )
    )
    with (
        patch("schema_lab.monitoring.batch_processor.CVExtractionAgent"),
        patch("schema_lab.monitoring.batch_processor.MLflowLogger"),
    ):
        yield SchemaBatchProcessor(data_path=data_path)


@pytest.mark.parametrize(
    "error_msg,expected",
    [
        ("1 validation error: field required (missing)", "MISSING_FIELD"),
        ("1 validation error: input should be a valid integer, type=int", "WRONG_TYPE"),
        ("1 validation error: something else entirely", "SCHEMA_MISMATCH"),
        ("connection refused", "EXTRACTION_FAILED"),
    ],
)
def test_classify_error(processor, error_msg, expected):
    assert processor._classify_error(error_msg) == expected


def test_load_data_missing_file_raises(tmp_path):
    with (
        patch("schema_lab.monitoring.batch_processor.CVExtractionAgent"),
        patch("schema_lab.monitoring.batch_processor.MLflowLogger"),
    ):
        missing_processor = SchemaBatchProcessor(data_path=tmp_path / "nope.json")
    with pytest.raises(FileNotFoundError):
        missing_processor.load_data()


def test_load_data_reads_json(processor):
    dataset = processor.load_data()
    assert len(dataset) == 3
    assert dataset[0]["text"] == "ok cv"


@patch("schema_lab.monitoring.batch_processor.mlflow")
def test_run_batch_tallies_results_and_logs_to_mlflow(mock_mlflow, processor):
    # item 1 succeeds; item 2 fails with a "missing field" style error;
    # item 3 fails with a "wrong type" style error.
    processor.agent.extract = MagicMock(
        side_effect=[
            {"ok": True},
            Exception("1 validation error: field required (missing)"),
            Exception("1 validation error: input should be a valid integer"),
        ]
    )

    results = processor.run_batch(run_name="test_run")

    assert results["total_processed"] == 3
    assert results["pass"] == 1
    assert results["missing_field"] == 1
    assert results["wrong_type"] == 1
    assert results["extraction_failed"] == 0

    processor.mlflow_logger.start_trace.assert_called_once_with(run_name="test_run")
    processor.mlflow_logger.end_trace.assert_called_once()
    mock_mlflow.log_param.assert_called_once_with("dataset_size", 3)
    logged_metrics = mock_mlflow.log_metrics.call_args[0][0]
    assert logged_metrics["pass_count"] == 1
    assert logged_metrics["success_rate"] == pytest.approx(1 / 3)
    # Wilson CI bounds should bracket the raw rate, not just repeat it.
    assert logged_metrics["success_rate_ci_lower"] < logged_metrics["success_rate"]
    assert logged_metrics["success_rate_ci_upper"] > logged_metrics["success_rate"]
