from prometheus_client import Counter, Gauge

# Same metric names/labels as the old simulator so evenbeam-platform's
# existing Grafana dashboard (moved to monitoring/grafana/dashboards/ there)
# keeps working unchanged, now fed by real traffic instead of a random loop.
EXTRACTION_SUCCESS_RATE = Gauge(
    "cv_extraction_success_rate",
    "Rolling success rate of structured-data extraction",
)
SCHEMA_ERROR_COUNTER = Counter(
    "cv_schema_error_count",
    "Total schema validation errors categorized by drift type",
    ["error_type"],
)
PROCESSED_CV_COUNTER = Counter(
    "cv_processed_total",
    "Total number of documents processed by the extraction pipeline",
)

_totals = {"processed": 0, "success": 0}


def classify_error(error_msg: str) -> str:
    """Parses an exception string to classify the type of schema drift.

    Matches against Pydantic's default validation error signatures.
    """
    error_msg = error_msg.lower()
    if "validation" in error_msg:
        if "field required" in error_msg or "missing" in error_msg:
            return "MISSING_FIELD"
        elif "type" in error_msg or "input should be" in error_msg:
            return "WRONG_TYPE"
        else:
            return "SCHEMA_MISMATCH"
    return "EXTRACTION_FAILED"


def record_extraction_result(success: bool, error_msg: str = "") -> None:
    """Updates the real Prometheus counters/gauge for one actual /extract call."""
    _totals["processed"] += 1
    PROCESSED_CV_COUNTER.inc()

    if success:
        _totals["success"] += 1
    else:
        error_type = classify_error(error_msg)
        SCHEMA_ERROR_COUNTER.labels(error_type=error_type).inc()

    EXTRACTION_SUCCESS_RATE.set(_totals["success"] / _totals["processed"])
