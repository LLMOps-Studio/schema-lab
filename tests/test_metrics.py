import pytest

from schema_lab.monitoring import metrics


@pytest.fixture(autouse=True)
def reset_totals():
    """Each test should see a clean rolling-rate counter, independent of
    Prometheus's own (monotonic, never-reset) Counter/Gauge state."""
    metrics._totals["processed"] = 0
    metrics._totals["success"] = 0
    yield


@pytest.mark.parametrize(
    "error_msg,expected",
    [
        ("1 validation error: field required (missing)", "MISSING_FIELD"),
        (
            "1 validation error: input should be a valid integer, type=int",
            "WRONG_TYPE",
        ),
        ("1 validation error: something else entirely", "SCHEMA_MISMATCH"),
        ("connection refused", "EXTRACTION_FAILED"),
    ],
)
def test_classify_error(error_msg, expected):
    assert metrics.classify_error(error_msg) == expected


def test_record_extraction_result_success_sets_full_rate():
    metrics.record_extraction_result(success=True)
    assert metrics._totals == {"processed": 1, "success": 1}
    assert metrics.EXTRACTION_SUCCESS_RATE._value.get() == 1.0


def test_record_extraction_result_mixed_updates_rolling_rate():
    metrics.record_extraction_result(success=True)
    metrics.record_extraction_result(
        success=False, error_msg="1 validation error: field required (missing)"
    )

    assert metrics._totals == {"processed": 2, "success": 1}
    assert metrics.EXTRACTION_SUCCESS_RATE._value.get() == pytest.approx(0.5)
