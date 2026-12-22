from typing import Any, Literal

from pydantic import BaseModel, Field


class IncidentTriageSchema(BaseModel):
    """Structured output contract for automated IT/support incident triage."""

    severity: Literal["low", "medium", "high", "critical"]
    category: Literal["auth", "network", "database", "hardware", "billing", "other"]
    summary: str = Field(..., min_length=5, max_length=240)
    action_items: list[str] = Field(..., min_length=1, max_length=5)
    confidence: float = Field(..., ge=0.0, le=1.0)


class LeadQualificationSchema(BaseModel):
    """Structured output contract for inbound customer enquiry triage."""

    intent: Literal["sales", "support", "partnership", "spam"]
    urgency: Literal["low", "medium", "high"]
    company_name: str | None = None
    next_step: str = Field(..., min_length=5, max_length=200)


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "incident_triage": IncidentTriageSchema,
    "lead_qualification": LeadQualificationSchema,
}


class ExtractRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1, max_length=128)
    schema_name: Literal["incident_triage", "lead_qualification"] = "incident_triage"
    input_text: str = Field(..., min_length=5, max_length=8000)
    bypass_cache: bool = False


class ExtractResponse(BaseModel):
    schema_name: str
    data: dict[str, Any]
    provider: str
    model: str
    cached: bool
    repair_attempts: int
    failover_count: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float
