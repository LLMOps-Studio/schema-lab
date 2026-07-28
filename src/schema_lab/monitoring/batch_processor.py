import json
import time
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
from schema_lab.monitoring.latency import compute_latency_stats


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

    def _check_determinism(self, sample_text: str, n: int = 5) -> dict[str, Any]:
        """
        Re-runs extraction on the same input `n` times and measures how often
        the output is identical -- a check on how deterministic the model's
        structured output actually is in practice, independent of the
        temperature=0.0 setting already configured in CVExtractionAgent.

        Run once per batch (on one representative item), not once per
        dataset item -- an N-way re-run for every item would multiply the
        cost of the whole batch by N for little extra signal.
        """
        outputs = []
        for _ in range(n):
            try:
                result = self.agent.extract(sample_text)
                normalized = (
                    result.model_dump() if hasattr(result, "model_dump") else result
                )
            # A failed run is just not a match to anything -- it shouldn't
            # abort the determinism check itself.
            except Exception:  # noqa: BLE001
                normalized = None
            outputs.append(normalized)

        baseline = outputs[0]
        matches = sum(1 for output in outputs if output == baseline)
        ci = wilson_score_interval(matches, n)

        return {
            "determinism_matches": matches,
            "determinism_n": n,
            "determinism_rate": matches / n,
            "determinism_rate_ci_lower": ci.lower,
            "determinism_rate_ci_upper": ci.upper,
        }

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
        latencies_seconds: list[float] = []

        print(f"🚀 Starting Batch Processing for {len(dataset)} CVs...")

        for item in tqdm(dataset, desc="Extracting JSON"):
            start = time.perf_counter()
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
            finally:
                latencies_seconds.append(time.perf_counter() - start)

        # Calculate final metrics
        success_rate = results["pass"] / results["total_processed"]
        # Wilson interval, not a bare rate, since a single batch run is often
        # too small a sample for a raw percentage to mean much on its own.
        success_ci = wilson_score_interval(results["pass"], results["total_processed"])
        latency_stats = compute_latency_stats(latencies_seconds)
        determinism = self._check_determinism(dataset[0]["text"])

        metrics = {
            "success_rate": success_rate,
            "success_rate_ci_lower": success_ci.lower,
            "success_rate_ci_upper": success_ci.upper,
            "pass_count": results["pass"],
            "missing_field_count": results["missing_field"],
            "wrong_type_count": results["wrong_type"],
            "critical_fail_count": results["extraction_failed"],
            "latency_p50_seconds": latency_stats.p50,
            "latency_p95_seconds": latency_stats.p95,
            "latency_p99_seconds": latency_stats.p99,
            **determinism,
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
        print(
            f"⏱️  Latency: p50={latency_stats.p50:.2f}s p95={latency_stats.p95:.2f}s "
            f"p99={latency_stats.p99:.2f}s (n={latency_stats.n})"
        )
        print(
            f"🔁 Determinism: {format_proportion_with_ci(determinism['determinism_matches'], determinism['determinism_n'])}"
        )
        print("🔗 Metrics successfully logged to MLflow.")

        return results


if __name__ == "__main__":
    # Execute the batch run when called directly
    processor = SchemaBatchProcessor()
    processor.run_batch()
