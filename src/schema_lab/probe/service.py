"""Runs the extraction on inputs that hold no data.

Schema compliance is not accuracy: a model can return a valid object with
invented values (e.g. a full CV for an empty string). The probe counts an
answer as a refusal only when no field has a value.
"""

from typing import Any, ClassVar

from llmops_common.stats.proportions import WilsonScore

from schema_lab.extraction.agent import CVExtractionAgent

from .models import ProbeOutcome, ProbeReport, ProbeRequest, ProbeSample


class EmptyInputProbe:
    DEFAULT_INPUTS: ClassVar[tuple[str, ...]] = (
        "",
        " ",
        "N/A",
        "-",
        "Hello.",
        "Please see the attachment.",
        "Thanks!",
        "???",
    )

    def __init__(self, agent: CVExtractionAgent) -> None:
        self.agent = agent

    def run(self, request: ProbeRequest) -> ProbeReport:
        inputs = request.inputs or list(self.DEFAULT_INPUTS)
        samples = [self._sample(text) for text in inputs]
        refused = sum(sample.outcome is ProbeOutcome.REFUSED for sample in samples)
        interval = WilsonScore.interval(refused, len(samples))
        return ProbeReport(
            model=self.agent.model,
            n=len(samples),
            refused=refused,
            refusal_rate=interval.proportion,
            ci_lower=interval.lower,
            ci_upper=interval.upper,
            samples=samples,
        )

    def _sample(self, text: str) -> ProbeSample:
        try:
            result = self.agent.extract(text=text)
        except RuntimeError as error:
            return ProbeSample(
                input=text, outcome=ProbeOutcome.REFUSED, error=str(error)
            )
        output = result.model_dump() if hasattr(result, "model_dump") else dict(result)
        outcome = (
            ProbeOutcome.INVENTED if self.has_value(output) else ProbeOutcome.REFUSED
        )
        return ProbeSample(input=text, outcome=outcome, output=output)

    @classmethod
    def has_value(cls, value: Any) -> bool:
        """True if any leaf is a non-empty value (0 and False count as values)."""
        if isinstance(value, dict):
            return any(cls.has_value(item) for item in value.values())
        if isinstance(value, list):
            return any(cls.has_value(item) for item in value)
        if isinstance(value, str):
            return value.strip().lower() not in {"", "n/a", "none", "null", "unknown"}
        return value is not None
