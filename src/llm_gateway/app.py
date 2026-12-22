import os
from dataclasses import asdict

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from llm_gateway.budget import BudgetExceededError, BudgetGuard
from llm_gateway.cache import InMemoryCache, RedisCache, ResponseCache
from llm_gateway.providers import (
    AnthropicProvider,
    DeepSeekProvider,
    LLMProvider,
    MockProvider,
    OpenAIProvider,
    heuristic_triage_json,
)
from llm_gateway.router import GatewayExhaustedError, GatewayMetrics, MultiProviderRouter
from llm_gateway.schemas import ExtractRequest, ExtractResponse


def create_app(router: MultiProviderRouter) -> FastAPI:
    app = FastAPI(
        title="LLM Automation Gateway",
        version="0.1.0",
        description="Resilient multi-provider LLM structured extraction gateway.",
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "llm-gateway"}

    @app.get("/metrics")
    async def metrics() -> Response:
        data = generate_latest(router.metrics.registry)
        return Response(content=data, media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/budget/{tenant_id}")
    async def get_budget(tenant_id: str) -> dict[str, object]:
        return asdict(router.budget.get_usage(tenant_id))

    @app.post("/v1/extract", response_model=ExtractResponse)
    async def extract(req: ExtractRequest) -> ExtractResponse:
        try:
            return await router.extract(req)
        except BudgetExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GatewayExhaustedError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


def create_default_app() -> FastAPI:
    providers: list[LLMProvider] = []
    if key := os.getenv("OPENAI_API_KEY"):
        providers.append(OpenAIProvider(api_key=key))
    if key := os.getenv("ANTHROPIC_API_KEY"):
        providers.append(AnthropicProvider(api_key=key))
    if key := os.getenv("DEEPSEEK_API_KEY"):
        providers.append(DeepSeekProvider(api_key=key))

    if not providers:
        providers.append(
            MockProvider(
                name="mock-primary",
                model="heuristic-v1",
                handler=lambda _sys, user, _n: heuristic_triage_json(user),
            )
        )

    redis_url = os.getenv("REDIS_URL")
    cache: ResponseCache = RedisCache(redis.from_url(redis_url)) if redis_url else InMemoryCache()
    budget = BudgetGuard(default_limit_usd=float(os.getenv("DEFAULT_TENANT_DAILY_BUDGET_USD", "5.0")))
    router = MultiProviderRouter(providers=providers, cache=cache, budget=budget, metrics=GatewayMetrics())
    return create_app(router)
