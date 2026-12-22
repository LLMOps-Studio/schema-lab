import os
import time
from typing import Any

from evenbeam_sdk.observability.instrumentation import instrument_app
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Assuming this is your core agent for extraction
from schema_lab.extraction.agent import CVExtractionAgent
from schema_lab.monitoring.metrics import record_extraction_result
from schema_lab.probe import EmptyInputProbe, ProbeReport, ProbeRequest
from schema_lab.schemas.dynamic_schema import SchemaFieldSpec, build_dynamic_schema

app = FastAPI(
    title="Schema Lab API",
    description="Evenbeam laboratory for structured data extraction and schema validation.",
    version="1.0.0",
)
instrument_app(app)

# Enable CORS for the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractionRequest(BaseModel):
    raw_text: str
    # Optional -- when omitted, extraction falls back to the built-in
    # CVSchema exactly as before (backward compatible). When provided, the
    # LLM is constrained to this schema instead.
    schema_fields: list[SchemaFieldSpec] | None = None
    # A model name of the gateway; default OLLAMA_DEFAULT_MODEL.
    model: str | None = None


@app.get("/health")
def health_check():
    """Confirms the laboratory API is up and running."""
    return {"status": "healthy", "service": "schema-lab"}


@app.post("/extract", summary="Extract structured data from raw text")
def extract_data(request: ExtractionRequest) -> dict[str, Any]:
    """Runs the LLM extraction agent to parse raw text into a validated JSON schema.

    If request.schema_fields is supplied, extraction is constrained to that
    user-defined schema instead of the built-in CV schema.
    """
    try:
        if request.schema_fields is not None:
            try:
                dynamic_schema = build_dynamic_schema(request.schema_fields)
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))
            agent = CVExtractionAgent(schema=dynamic_schema, model=request.model)
        else:
            agent = CVExtractionAgent(model=request.model)

        started = time.perf_counter()
        results = agent.extract(text=request.raw_text)
        latency_s = time.perf_counter() - started

        # Handle both Pydantic models and raw dicts gracefully
        parsed_results = (
            results.model_dump() if hasattr(results, "model_dump") else results
        )

        record_extraction_result(success=True)
        return {
            "status": "success",
            "extracted_data": parsed_results,
            "model": agent.model,
            "latency_s": round(latency_s, 3),
        }
    except HTTPException:
        # An invalid schema_fields definition (422) never reached a real
        # extraction attempt, so it isn't counted as a processed document.
        raise
    # Any other failure (LLM error, schema validation, etc.) should be a clean
    # 500 with the reason, not an unhandled exception crashing the request.
    except Exception as e:  # noqa: BLE001
        record_extraction_result(success=False, error_msg=str(e))
        raise HTTPException(status_code=500, detail=f"Schema extraction failed: {e!s}")


@app.post(
    "/probe/empty-input",
    summary="Check if the model refuses inputs with no data or invents values",
)
def probe_empty_input(request: ProbeRequest) -> ProbeReport:
    """Runs the extraction on inputs that hold no data (empty text, "N/A",
    a greeting) and reports the refusal rate with its Wilson interval."""
    try:
        schema = (
            build_dynamic_schema(request.schema_fields)
            if request.schema_fields is not None
            else None
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    agent = CVExtractionAgent(schema=schema, model=request.model)
    return EmptyInputProbe(agent).run(request)
