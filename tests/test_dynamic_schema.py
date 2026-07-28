import pytest
from pydantic import ValidationError

from schema_lab.schemas.dynamic_schema import (
    FieldType,
    SchemaFieldSpec,
    build_dynamic_schema,
)


def test_builds_model_with_correct_fields_and_types():
    fields = [
        SchemaFieldSpec(name="invoice_number", type=FieldType.STRING),
        SchemaFieldSpec(name="total_amount", type=FieldType.NUMBER),
        SchemaFieldSpec(name="line_items", type=FieldType.STRING_LIST),
        SchemaFieldSpec(name="is_paid", type=FieldType.BOOLEAN, required=False),
    ]
    Model = build_dynamic_schema(fields, model_name="InvoiceSchema")

    instance = Model(
        invoice_number="INV-001", total_amount=125.5, line_items=["a", "b"]
    )
    assert instance.invoice_number == "INV-001"
    assert instance.total_amount == 125.5
    assert instance.line_items == ["a", "b"]
    assert instance.is_paid is None


def test_required_field_missing_raises_validation_error():
    Model = build_dynamic_schema(
        [SchemaFieldSpec(name="total_amount", type=FieldType.NUMBER)]
    )
    with pytest.raises(ValidationError):
        Model()


def test_optional_field_defaults_to_none():
    Model = build_dynamic_schema(
        [
            SchemaFieldSpec(name="required_field", type=FieldType.STRING),
            SchemaFieldSpec(
                name="optional_field", type=FieldType.STRING, required=False
            ),
        ]
    )
    instance = Model(required_field="x")
    assert instance.optional_field is None


def test_empty_field_list_raises_value_error():
    with pytest.raises(ValueError, match="At least one schema field"):
        build_dynamic_schema([])


def test_duplicate_field_names_raise_value_error():
    with pytest.raises(ValueError, match="Duplicate field name"):
        build_dynamic_schema(
            [
                SchemaFieldSpec(name="x", type=FieldType.STRING),
                SchemaFieldSpec(name="x", type=FieldType.INTEGER),
            ]
        )


def test_enum_field_accepts_an_allowed_value():
    Model = build_dynamic_schema(
        [
            SchemaFieldSpec(
                name="signal", type=FieldType.ENUM, enum_values=["BUY", "SELL", "HOLD"]
            )
        ]
    )
    instance = Model(signal="BUY")
    assert instance.signal == "BUY"


def test_enum_field_rejects_an_out_of_vocabulary_value():
    Model = build_dynamic_schema(
        [
            SchemaFieldSpec(
                name="signal", type=FieldType.ENUM, enum_values=["BUY", "SELL", "HOLD"]
            )
        ]
    )
    with pytest.raises(ValidationError):
        Model(signal="MAYBE")


def test_enum_field_without_enum_values_raises_value_error():
    with pytest.raises(ValidationError, match="enum_values is required"):
        SchemaFieldSpec(name="signal", type=FieldType.ENUM)


def test_non_enum_field_with_enum_values_raises_value_error():
    with pytest.raises(ValidationError, match="only valid for an ENUM field"):
        SchemaFieldSpec(
            name="signal", type=FieldType.STRING, enum_values=["BUY", "SELL"]
        )
