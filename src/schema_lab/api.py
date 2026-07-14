import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any

# Assuming this is your core agent for extraction
from schema_lab.extraction.agent import CVExtractionAgent 

app = FastAPI(
    title="Schema Lab API",
    description="LLMOps laboratory for structured data extraction and schema validation.",
    version="0.1.0"
)

# Enable CORS for the Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://localhost:3000"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ExtractionRequest(BaseModel):
    raw_text: str

@app.get("/health")
def health_check():
    """Confirms the laboratory API is up and running."""
    return {"status": "healthy", "service": "schema-lab"}

@app.post("/extract", summary="Extract structured data from raw text")
def extract_data(request: ExtractionRequest) -> Dict[str, Any]:
    """Runs the LLM extraction agent to parse raw text into a validated JSON schema."""
    try:
        agent = CVExtractionAgent()
        results = agent.extract(text=request.raw_text)
        
        # Handle both Pydantic models and raw dicts gracefully
        parsed_results = results.model_dump() if hasattr(results, 'model_dump') else results
        
        return {
            "status": "success",
            "extracted_data": parsed_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Schema extraction failed: {str(e)}")