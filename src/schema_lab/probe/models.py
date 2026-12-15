"""Request and report of the empty-input probe."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from schema_lab.schemas.dynamic_schema import SchemaFieldSpec


class ProbeOutcome(str, Enum):
    REFUSED = "refused"  # no value extracted, or the model gave no output
    INVENTED = "invented"  # at least one field has a value the input does not hold


class ProbeRequest(BaseModel):
    schema_fields: list[SchemaFieldSpec] | None = None
    model: str | None = None
    inputs: list[str] | None = Field(
        default=None,
        max_length=20,
        description="Inputs with no extractable data. Default: a built-in set.",
    )


class ProbeSample(BaseModel):
    input: str
    outcome: ProbeOutcome
    output: dict[str, Any] | None = None
    error: str | None = None


class ProbeReport(BaseModel):
    """Refusal rate on inputs that hold no data, with its Wilson interval."""

    model: str
    n: int
    refused: int
    refusal_rate: float
    ci_lower: float
    ci_upper: float
    samples: list[ProbeSample]
