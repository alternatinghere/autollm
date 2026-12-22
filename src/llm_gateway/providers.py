import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import httpx


class ProviderTransientError(Exception):
    """Raised on 429 rate limits, 5xx errors, or timeouts that should trigger failover."""

    def __init__(self, provider: str, message: str, status_code: int | None = None):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.status_code = status_code


@dataclass
class ProviderCompletion:
    raw_text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class LLMProvider(ABC):
    name: str
    model: str
    cost_per_1k_input: float
    cost_per_1k_output: float

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return round(
            (prompt_tokens / 1000.0) * self.cost_per_1k_input
            + (completion_tokens / 1000.0) * self.cost_per_1k_output,
            6,
        )

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str) -> ProviderCompletion:
        """Execute an async completion request and return raw text + token telemetry."""


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1"):
        self.name = "openai"
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.cost_per_1k_input = 0.00015
        self.cost_per_1k_output = 0.00060

    async def complete(self, system_prompt: str, user_prompt: str) -> ProviderCompletion:
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                res = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
            except httpx.HTTPError as exc:
                raise ProviderTransientError(self.name, str(exc)) from exc

        if res.status_code in (408, 429) or res.status_code >= 500:
            raise ProviderTransientError(self.name, f"HTTP {res.status_code}", res.status_code)
        res.raise_for_status()
        body = res.json()
        usage = body.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        return ProviderCompletion(
            raw_text=body["choices"][0]["message"]["content"],
            provider=self.name,
            model=self.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=self.estimate_cost(pt, ct),
        )


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest"):
        self.name = "anthropic"
        self.model = model
        self.api_key = api_key
        self.cost_per_1k_input = 0.00080
        self.cost_per_1k_output = 0.00400

    async def complete(self, system_prompt: str, user_prompt: str) -> ProviderCompletion:
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                res = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": self.model,
                        "max_tokens": 1024,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                    },
                )
            except httpx.HTTPError as exc:
                raise ProviderTransientError(self.name, str(exc)) from exc

        if res.status_code in (408, 429) or res.status_code >= 500:
            raise ProviderTransientError(self.name, f"HTTP {res.status_code}", res.status_code)
        res.raise_for_status()
        body = res.json()
        usage = body.get("usage", {})
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        return ProviderCompletion(
            raw_text=body["content"][0]["text"],
            provider=self.name,
            model=self.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=self.estimate_cost(pt, ct),
        )


class DeepSeekProvider(OpenAIProvider):
    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        super().__init__(api_key=api_key, model=model, base_url="https://api.deepseek.com/v1")
        self.name = "deepseek"
        self.cost_per_1k_input = 0.00014
        self.cost_per_1k_output = 0.00028


class MockProvider(LLMProvider):
    """Deterministic mock/chaos provider for CI tests, local demos, and evals."""

    def __init__(
        self,
        name: str,
        model: str,
        handler: Callable[[str, str, int], str],
        cost_per_1k_input: float = 0.0002,
        cost_per_1k_output: float = 0.0006,
    ):
        self.name = name
        self.model = model
        self._handler = handler
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self.call_count = 0

    async def complete(self, system_prompt: str, user_prompt: str) -> ProviderCompletion:
        self.call_count += 1
        raw_text = self._handler(system_prompt, user_prompt, self.call_count)
        pt = max(10, len(user_prompt.split()) * 2)
        ct = max(10, len(raw_text.split()) * 2)
        return ProviderCompletion(
            raw_text=raw_text,
            provider=self.name,
            model=self.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            estimated_cost_usd=self.estimate_cost(pt, ct),
        )


def heuristic_triage_json(user_prompt: str) -> str:
    """Rule-based deterministic responder used by default mock mode when no API keys are set."""
    lower = user_prompt.lower()
    if any(k in lower for k in ("down", "outage", "cannot login", "locked out", "ransomware")):
        severity = "critical"
    elif any(k in lower for k in ("error", "timeout", "503", "failed")):
        severity = "high"
    elif any(k in lower for k in ("slow", "intermittent", "printer")):
        severity = "medium"
    else:
        severity = "low"

    if any(k in lower for k in ("password", "mfa", "entra", "login", "sso")):
        category = "auth"
    elif any(k in lower for k in ("vpn", "wifi", "dns", "network")):
        category = "network"
    elif any(k in lower for k in ("postgres", "mysql", "sql", "database")):
        category = "database"
    elif any(k in lower for k in ("laptop", "printer", "device")):
        category = "hardware"
    elif any(k in lower for k in ("invoice", "payment", "billing")):
        category = "billing"
    else:
        category = "other"

    return json.dumps(
        {
            "severity": severity,
            "category": category,
            "summary": f"Automated triage for {category} issue ({severity} severity).",
            "action_items": [f"Assign to {category} team", "Verify impact and notify reporter"],
            "confidence": 0.91,
        }
    )
