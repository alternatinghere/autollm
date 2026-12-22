import json
import time
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram
from pydantic import BaseModel, ValidationError

from llm_gateway.budget import BudgetGuard
from llm_gateway.cache import ResponseCache, make_cache_key
from llm_gateway.providers import LLMProvider, ProviderTransientError
from llm_gateway.schemas import SCHEMA_REGISTRY, ExtractRequest, ExtractResponse


class GatewayExhaustedError(Exception):
    """Raised when all configured providers fail to produce a valid structured response."""


class GatewayMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests_total = Counter(
            "llmgw_requests_total",
            "Total extraction requests by provider and status",
            ["provider", "status"],
            registry=self.registry,
        )
        self.cache_hits = Counter(
            "llmgw_cache_hits_total",
            "Total exact-match cache hits",
            registry=self.registry,
        )
        self.failovers = Counter(
            "llmgw_failovers_total",
            "Total provider failovers triggered",
            ["from_provider"],
            registry=self.registry,
        )
        self.repairs = Counter(
            "llmgw_schema_repairs_total",
            "Total automatic schema-repair retries executed",
            ["provider"],
            registry=self.registry,
        )
        self.latency_seconds = Histogram(
            "llmgw_request_duration_seconds",
            "End-to-end extraction latency in seconds",
            buckets=[0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
            registry=self.registry,
        )


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return cleaned


def validate_json_output(raw_text: str, schema_cls: type[BaseModel]) -> dict[str, Any]:
    cleaned = _strip_code_fences(raw_text)
    parsed = json.loads(cleaned)
    validated = schema_cls.model_validate(parsed)
    return validated.model_dump()


class MultiProviderRouter:
    """Routes structured extraction across providers with failover, auto-repair, caching & budgets."""

    def __init__(
        self,
        providers: list[LLMProvider],
        cache: ResponseCache,
        budget: BudgetGuard,
        metrics: GatewayMetrics | None = None,
        max_repair_attempts: int = 2,
    ) -> None:
        if not providers:
            raise ValueError("At least one LLMProvider must be configured")
        self.providers = providers
        self.cache = cache
        self.budget = budget
        self.metrics = metrics or GatewayMetrics()
        self.max_repair_attempts = max_repair_attempts

    async def extract(self, req: ExtractRequest) -> ExtractResponse:
        started = time.perf_counter()
        self.budget.check_allowed(req.tenant_id)

        schema_cls = SCHEMA_REGISTRY[req.schema_name]
        cache_key = make_cache_key(req.schema_name, req.input_text)

        if not req.bypass_cache:
            cached = await self.cache.get(cache_key)
            if cached is not None:
                self.metrics.cache_hits.inc()
                self.metrics.requests_total.labels(provider="cache", status="hit").inc()
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return ExtractResponse(
                    schema_name=req.schema_name,
                    data=cached["data"],
                    provider=cached["provider"],
                    model=cached["model"],
                    cached=True,
                    repair_attempts=0,
                    failover_count=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    latency_ms=elapsed_ms,
                )

        schema_json = json.dumps(schema_cls.model_json_schema())
        system_prompt = (
            "Return ONLY valid JSON conforming strictly to this JSON Schema. "
            f"Do not include prose or markdown fences.\nSchema: {schema_json}"
        )

        failover_count = 0
        total_repairs = 0
        last_error = "No providers attempted"

        for idx, provider in enumerate(self.providers):
            prompt = req.input_text
            for attempt in range(self.max_repair_attempts + 1):
                try:
                    completion = await provider.complete(system_prompt, prompt)
                except ProviderTransientError as exc:
                    last_error = str(exc)
                    self.metrics.requests_total.labels(provider=provider.name, status="transient_error").inc()
                    break  # Fail over immediately to next provider

                self.budget.record(
                    req.tenant_id,
                    completion.prompt_tokens,
                    completion.completion_tokens,
                    completion.estimated_cost_usd,
                )

                try:
                    validated = validate_json_output(completion.raw_text, schema_cls)
                    await self.cache.set(
                        cache_key,
                        {
                            "data": validated,
                            "provider": completion.provider,
                            "model": completion.model,
                        },
                    )
                    elapsed_sec = time.perf_counter() - started
                    self.metrics.latency_seconds.observe(elapsed_sec)
                    self.metrics.requests_total.labels(provider=provider.name, status="ok").inc()
                    return ExtractResponse(
                        schema_name=req.schema_name,
                        data=validated,
                        provider=completion.provider,
                        model=completion.model,
                        cached=False,
                        repair_attempts=total_repairs,
                        failover_count=failover_count,
                        prompt_tokens=completion.prompt_tokens,
                        completion_tokens=completion.completion_tokens,
                        estimated_cost_usd=completion.estimated_cost_usd,
                        latency_ms=round(elapsed_sec * 1000.0, 2),
                    )
                except (json.JSONDecodeError, ValidationError) as exc:
                    last_error = str(exc)
                    if attempt < self.max_repair_attempts:
                        total_repairs += 1
                        self.metrics.repairs.labels(provider=provider.name).inc()
                        prompt = (
                            f"Your previous output failed JSON schema validation:\n{exc}\n\n"
                            f"Fix the output for this input and return ONLY valid JSON:\n{req.input_text}"
                        )
                    else:
                        self.metrics.requests_total.labels(provider=provider.name, status="schema_failed").inc()

            if idx < len(self.providers) - 1:
                failover_count += 1
                self.metrics.failovers.labels(from_provider=provider.name).inc()

        raise GatewayExhaustedError(f"All providers failed. Last error: {last_error}")
