from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from schema_lab.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "schema-lab"}


@patch("schema_lab.api.CVExtractionAgent")
def test_extract_default_schema_success(mock_agent_cls):
    mock_agent = MagicMock()
    mock_agent.extract.return_value.model_dump.return_value = {
        "name": "Jane Doe",
        "years_of_experience": 5,
        "skills": ["Python", "SQL"],
    }
    mock_agent.model = "phi3:mini"
    mock_agent_cls.return_value = mock_agent

    response = client.post(
        "/extract", json={"raw_text": "Jane Doe, 5 years...", "model": "phi3:mini"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["extracted_data"]["name"] == "Jane Doe"
    assert data["model"] == "phi3:mini"
    assert data["latency_s"] >= 0
    # No schema_fields supplied -> falls back to the built-in default schema.
    mock_agent_cls.assert_called_once_with(model="phi3:mini")
    mock_agent.extract.assert_called_once_with(text="Jane Doe, 5 years...")


@patch("schema_lab.api.CVExtractionAgent")
def test_extract_with_custom_schema_fields_success(mock_agent_cls):
    mock_agent = MagicMock()
    mock_agent.extract.return_value.model_dump.return_value = {
        "invoice_number": "INV-42"
    }
    mock_agent_cls.return_value = mock_agent

    payload = {
        "raw_text": "Invoice #INV-42, total $100",
        "schema_fields": [
            {"name": "invoice_number", "type": "string", "required": True}
        ],
    }
    response = client.post("/extract", json=payload)

    assert response.status_code == 200
    assert response.json()["extracted_data"]["invoice_number"] == "INV-42"
    # A dynamically-built schema class should have been passed through.
    _, kwargs = mock_agent_cls.call_args
    assert "schema" in kwargs
    assert kwargs["schema"].__name__ == "DynamicExtractionSchema"


@patch("schema_lab.api.CVExtractionAgent")
def test_extract_with_enum_schema_field_success(mock_agent_cls):
    mock_agent = MagicMock()
    mock_agent.extract.return_value.model_dump.return_value = {"signal": "BUY"}
    mock_agent_cls.return_value = mock_agent

    payload = {
        "raw_text": "Strong buy recommendation",
        "schema_fields": [
            {
                "name": "signal",
                "type": "enum",
                "enum_values": ["BUY", "SELL", "HOLD"],
            }
        ],
    }
    response = client.post("/extract", json=payload)

    assert response.status_code == 200
    assert response.json()["extracted_data"]["signal"] == "BUY"


def test_extract_enum_schema_field_without_enum_values_returns_422():
    payload = {
        "raw_text": "irrelevant",
        "schema_fields": [{"name": "signal", "type": "enum"}],
    }
    response = client.post("/extract", json=payload)

    # Caught by SchemaFieldSpec's own model_validator, at request-parsing
    # time -- never reaches build_dynamic_schema.
    assert response.status_code == 422
    assert "enum_values is required" in response.text


def test_extract_invalid_schema_fields_returns_422():
    payload = {
        "raw_text": "irrelevant",
        "schema_fields": [
            {"name": "x", "type": "string"},
            {"name": "x", "type": "integer"},
        ],
    }
    response = client.post("/extract", json=payload)

    assert response.status_code == 422
    assert "Duplicate field name" in response.json()["detail"]


@patch("schema_lab.api.CVExtractionAgent")
def test_extract_llm_failure_returns_500(mock_agent_cls):
    mock_agent = MagicMock()
    mock_agent.extract.side_effect = RuntimeError("Extraction failed or schema drift")
    mock_agent_cls.return_value = mock_agent

    response = client.post("/extract", json={"raw_text": "garbled input"})

    assert response.status_code == 500
    assert "Extraction failed or schema drift" in response.json()["detail"]


@patch("schema_lab.api.CVExtractionAgent")
def test_extract_handles_raw_dict_result(mock_agent_cls):
    """Some result types (e.g. a plain dict) don't have model_dump(); the
    endpoint should pass them through as-is rather than crashing."""
    mock_agent = MagicMock()
    mock_agent.extract.return_value = {"already": "a dict"}
    mock_agent_cls.return_value = mock_agent

    response = client.post("/extract", json={"raw_text": "x"})

    assert response.status_code == 200
    assert response.json()["extracted_data"] == {"already": "a dict"}


@patch("schema_lab.api.CVExtractionAgent")
def test_empty_input_probe_reports_refusals(mock_agent_cls):
    mock_agent = MagicMock()
    mock_agent.model = "phi3:mini"
    mock_agent.extract.return_value.model_dump.return_value = {"name": "John Doe"}
    mock_agent_cls.return_value = mock_agent

    response = client.post("/probe/empty-input", json={"inputs": ["", "N/A"]})

    assert response.status_code == 200
    report = response.json()
    assert (report["n"], report["refused"]) == (2, 0)
    assert {s["outcome"] for s in report["samples"]} == {"invented"}
