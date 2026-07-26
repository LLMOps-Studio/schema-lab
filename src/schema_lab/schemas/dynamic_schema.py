"""Builds a Pydantic model at request time from a user-supplied field list.

The lab shipped with exactly one schema (CVSchema) hardcoded into
CVExtractionAgent -- there was no way to extract anything other than a
resume. This lets the caller (the React UI's Schema Lab tab) describe an
arbitrary schema and get LLM-structured-output extraction against it,
while CVSchema itself stays as the default/backward-compatible fallback
and untouched by this change (see tests/test_schema.py).
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, create_model


class FieldType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    STRING_LIST = "array"


_TYPE_MAP: dict[FieldType, Any] = {
    FieldType.STRING: str,
    FieldType.INTEGER: int,
    FieldType.NUMBER: float,
    FieldType.BOOLEAN: bool,
    FieldType.STRING_LIST: list[str],
}


class SchemaFieldSpec(BaseModel):
    """One field in a user-defined extraction schema."""

    name: str = Field(description="Python-safe field name, e.g. 'invoice_total'.")
    type: FieldType = Field(default=FieldType.STRING)
    description: str = Field(
        default="", description="Guides the LLM on what to extract for this field."
    )
    required: bool = True


def build_dynamic_schema(
    fields: list[SchemaFieldSpec], model_name: str = "DynamicExtractionSchema"
) -> type[BaseModel]:
    """Turns a list of field specs into a real Pydantic model class.

    Raises ValueError on an empty field list or duplicate field names --
    both would otherwise fail confusingly deep inside
    langchain's with_structured_output().
    """
    if not fields:
        raise ValueError("At least one schema field is required.")

    seen = set()
    field_defs: dict[str, Any] = {}
    for spec in fields:
        if spec.name in seen:
            raise ValueError(f"Duplicate field name in schema: '{spec.name}'")
        seen.add(spec.name)

        py_type = _TYPE_MAP[spec.type]
        default = ... if spec.required else None
        if not spec.required:
            py_type = py_type | None

        field_defs[spec.name] = (
            py_type,
            Field(default=default, description=spec.description),
        )

    return create_model(model_name, **field_defs)  # type: ignore[call-overload]
