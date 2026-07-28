import json
from pathlib import Path
from typing import Any

import mlflow
from llmops_common.logging.mlflow_logger import MLflowLogger
from llmops_common.stats.proportions import (
    format_proportion_with_ci,
    wilson_score_interval,
)
from tqdm import tqdm

from schema_lab.extraction.agent import CVExtractionAgent


class SchemaBatchProcessor:
    """
    Orchestrates the batch processing of synthetic CVs.
    Validates outputs against the strict Pydantic schema and classifies schema drifts.
    Logs aggregate metrics to MLflow.
    """

    def __init__(self, data_path: Path | None = None):
        if data_path is None:
            # Resolves to data/synthetic/synthetic_cvs.json
            self.data_path = (
                Path(__file__).parent.parent.parent.parent
                / "data"
                / "synthetic"
                / "synthetic_cvs.json"
            )
        else:
            self.data_path = Path(data_path)

        self.agent = CVExtractionAgent()

        # Connect to central MLflow instance from llmops-common
        self.mlflow_logger = MLflowLogger(experiment_name="schema_lab")

    def load_data(self) -> list:
        """Loads the generated synthetic dataset."""
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Synthetic data not found at: {self.data_path}. Run generator.py first."
            )
        with open(self.data_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _classify_error(self, error_msg: str) -> str:
        """
        Parses the exception string to classify the type of schema drift.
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

    def run_batch(self, run_name: str = "synthetic_batch_v1") -> dict[str, Any]:
        """
        Iterates over the dataset, attempts extraction, and tallies success/failure rates.
        """
        dataset = self.load_data()

        # Start MLflow Tracking
        self.mlflow_logger.start_trace(run_name=run_name)
        mlflow.log_param("dataset_size", len(dataset))

        results = {
            "total_processed": len(dataset),
            "pass": 0,
            "missing_field": 0,
            "wrong_type": 0,
            "extraction_failed": 0,
        }

        print(f"🚀 Starting Batch Processing for {len(dataset)} CVs...")

        for item in tqdm(dataset, desc="Extracting JSON"):
            try:
                # LLM execution & strict Pydantic validation
                _ = self.agent.extract(item["text"])
                results["pass"] += 1
            # If Pydantic fails or parsing fails (any reason), classify the drift
            # rather than aborting the whole batch run on one bad item.
            except Exception as e:  # noqa: BLE001
                error_category = self._classify_error(str(e))
                if error_category == "MISSING_FIELD":
                    results["missing_field"] += 1
                elif error_category == "WRONG_TYPE":
                    results["wrong_type"] += 1
                else:
                    results["extraction_failed"] += 1

        # Calculate final metrics
        success_rate = results["pass"] / results["total_processed"]
        # Wilson interval, not a bare rate, since a single batch run is often
        # too small a sample for a raw percentage to mean much on its own.
        success_ci = wilson_score_interval(results["pass"], results["total_processed"])

        metrics = {
            "success_rate": success_rate,
            "success_rate_ci_lower": success_ci.lower,
            "success_rate_ci_upper": success_ci.upper,
            "pass_count": results["pass"],
            "missing_field_count": results["missing_field"],
            "wrong_type_count": results["wrong_type"],
            "critical_fail_count": results["extraction_failed"],
        }

        # Log to MLflow
        mlflow.log_metrics(metrics)
        self.mlflow_logger.end_trace()

        success_rate_display = format_proportion_with_ci(
            results["pass"], results["total_processed"]
        )
        print("\n✅ Batch Validation Completed!")
        print(f"📊 Extraction Success Rate: {success_rate_display}")
        print(
            f"📉 Schema Drift Breakdown: Missing Fields ({results['missing_field']}), "
            f"Wrong Types ({results['wrong_type']}), Failures ({results['extraction_failed']})"
        )
        print("🔗 Metrics successfully logged to MLflow.")

        return results


if __name__ == "__main__":
    # Execute the batch run when called directly
    processor = SchemaBatchProcessor()
    processor.run_batch()
