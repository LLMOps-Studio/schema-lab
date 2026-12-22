<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-schema

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**Tests if a model extracts valid structured data from text, and if it refuses text that has no data.**

> This README uses ASD-STE100 Simplified Technical English.

## How it works

The lab asks the model for output in a Pydantic schema (LangChain structured output) and validates the answer. An answer that does not validate is an error, not a partial result. The default schema is a CV (name, role, years of experience, skills). A request can send its own fields (`schema_fields`).

## API

| Method and path | Function |
|---|---|
| `POST /extract` | `raw_text`, optional `schema_fields` and `model`. Gives `extracted_data`, the model and the latency. An invalid `schema_fields` gets 422. |
| `POST /probe/empty-input` | Runs the extraction on inputs with no data (empty text, "N/A", a greeting). Gives the refusal rate with its Wilson 95% interval. An invented value counts as a failure. |
| `GET /health`, `GET /metrics` | Liveness, Prometheus metrics (extraction success and failure counts). |

## In Evenbeam

The Schema page of evenbeam-ui has a schema builder and the empty-input probe. The Workflow Studio nodes are `schema_extract` and `schema_probe`.

## Run alone

```bash
pip install -e ".[dev]"
export OLLAMA_HOST=http://localhost:8080 LLM_API_KEY=<gateway key>
uvicorn schema_lab.api:app --reload --port 8004
```

All model calls go through [evenbeam-gateway](https://github.com/evenbeam/evenbeam-gateway). In the platform stack, the compose profile `lab-schema` starts the lab (`make up STACK="core ollama lab-schema"`). The API docs are at `http://localhost:8004/docs`.

## Tests

```bash
pytest -q
```

The tests use fakes for the model and the stores. They need no GPU and no model server.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
