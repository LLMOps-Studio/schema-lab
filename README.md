<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-schema

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

![Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-LangChain_%7C_Pydantic_%7C_Ollama-purple)

> Standalone laboratory for testing strict structured-output extraction from unstructured text.

## Problem & Goal

LLMs are unreliable at producing valid structured output on their own — free-form JSON generation drifts, drops fields, or hallucinates types under load. Schema Lab tests whether a given local model, driven through LangChain's structured-output binding, can reliably extract a fixed Pydantic schema (currently a CV/resume schema: name, role, years of experience, skills, ...) from raw unstructured text, and surfaces validation failures explicitly instead of silently coercing bad output.

## Architecture

```mermaid
flowchart LR
    Req["POST /extract<br/>{raw_text}"] --> Agent["CVExtractionAgent"]
    Agent --> Prompt["ChatPromptTemplate<br/>extraction instructions"]
    Prompt --> LLM["ChatOllama<br/>.with_structured_output(CVSchema)"]
    LLM --> Validate{"Pydantic<br/>validation"}
    Validate -->|pass| JSON["validated CVSchema JSON"]
    Validate -->|fail| Error["ValidationError<br/>surfaced to caller"]
```

`with_structured_output` constrains generation to the target schema at the LangChain level, but Schema Lab's whole point is to *not* trust that blindly — validation failures are propagated as errors rather than swallowed, so drift is visible.

## Concrete Metrics

| Metric | Description |
|---|---|
| Extraction success rate | % of inputs that produce a schema-valid response without raising `ValidationError` |
| Field completeness | % of schema fields populated (vs. left null/inferred) per extraction |

Run `/extract` against a batch of representative CVs to build these numbers for your target model — they're highly dependent on model choice and prompt phrasing.

## Extension Points

- **Schema**: `schema_lab/schemas/cv_schema.py` defines the target Pydantic model — swap it for any other extraction target (invoices, support tickets, ...).
- **LLM Provider**: `settings.OLLAMA_HOST` / `settings.OLLAMA_DEFAULT_MODEL` come from `evenbeam_sdk.config.settings`, shared across all labs.

## Setup

```bash
cd ../evenbeam-platform && docker compose up -d ollama

cd ../evenbeam-schema
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -e .
uvicorn schema_lab.api:app --reload --port 8004
```

Or via the full stack (`docker compose up --build` from `evenbeam-platform`), and interact through the **Schema Lab** tab in the [Studio UI](../evenbeam-ui).

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
