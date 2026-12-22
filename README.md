# LLM Automation Gateway — Resilient Multi-Provider Structured Extraction

Production-ready **Python 3.12 + FastAPI + Pydantic v2** gateway for integrating LLMs reliably into automated workflows. Solves the real engineering failure modes of LLM APIs: **provider outages/429s, malformed JSON hallucinations, duplicate token spend, and runaway costs**.

---

## Architecture

```mermaid
flowchart LR
    A["Client / Workflow"] -->|"POST /v1/extract"| B["FastAPI Gateway"]
    B -->|"1. Check Cap"| C["Per-Tenant USD Budget Guard"]
    B -->|"2. SHA-256 Lookup"| D[("Redis / In-Memory Cache")]
    B -->|"3. Cache Miss"| E["Multi-Provider Router"]
    E -->|"Primary (OpenAI)"| F["Provider Adapters (OpenAI / Anthropic / DeepSeek)"]
    E -->|"Failover on 429/5xx"| F
    F -->|"Raw JSON"| G["Pydantic v2 Validator + Auto-Repair Loop"]
    G -->|"Valid JSON + Telemetry"| B
    B -->|"GET /metrics"| H["Prometheus Metrics"]
```

---

## Key Features

* **Multi-Provider Failover (`src/llm_gateway/router.py`):** Chains **OpenAI → Anthropic → DeepSeek** (plus deterministic Mock/Chaos providers for CI) with automatic failover on `408`, `429`, `5xx`, or network timeouts.
* **Strict Structured Outputs & Auto-Repair:** Validates every LLM response against **Pydantic v2** schemas (`IncidentTriageSchema`, `LeadQualificationSchema`). On malformed JSON or enum/type hallucinations, feeds the exact Pydantic validation error back to the model for automatic repair before failing over.
* **Exact-Match Response Caching (`src/llm_gateway/cache.py`):** Redis-backed SHA-256 cache over `(schema_name, input_text)` returning repeated extractions with **$0.00** token cost.
* **Per-Tenant Cost Budget Guard (`src/llm_gateway/budget.py`):** Tracks prompt/completion tokens and estimated USD spend per tenant, returning `429 Too Many Requests` when daily limits are reached (`GET /v1/budget/{tenant_id}`).
* **Observability & Golden Eval Suite:** Exposes Prometheus `/metrics` (`llmgw_requests_total`, `llmgw_failovers_total`, `llmgw_schema_repairs_total`, `llmgw_cache_hits_total`, `llmgw_request_duration_seconds`) and includes an automated CI golden evaluation script (`evals/run_evals.py`).

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests evals
pytest -v
python evals/run_evals.py
```

Run the API server locally (uses deterministic mock mode automatically if no API keys are set):

```bash
uvicorn llm_gateway.app:create_default_app --factory --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`
