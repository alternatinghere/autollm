#!/usr/bin/env python3
"""Automated golden eval suite verifying schema compliance, accuracy, failover, and auto-repair."""

import asyncio
import json
import sys
from pathlib import Path

from llm_gateway.budget import BudgetGuard
from llm_gateway.cache import InMemoryCache
from llm_gateway.providers import MockProvider, ProviderTransientError, heuristic_triage_json
from llm_gateway.router import MultiProviderRouter
from llm_gateway.schemas import ExtractRequest


async def main() -> int:
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    # Simulate realistic production chaos:
    # - Primary provider fails with 429 on every 3rd call (tests automatic failover)
    # - Secondary provider returns malformed JSON on its 1st attempt of a call (tests auto-repair)
    repaired_once: set[str] = set()

    def primary_handler(_sys: str, user: str, n: int) -> str:
        if n % 3 == 0:
            raise ProviderTransientError("openai", "HTTP 429 rate limit", 429)
        return heuristic_triage_json(user)

    def fallback_handler(_sys: str, user: str, _n: int) -> str:
        if "Fix the output" not in user and user not in repaired_once:
            repaired_once.add(user)
            return '{"severity": "INVALID_ENUM", "summary": "bad"}'  # Triggers Pydantic auto-repair
        original_input = user.split("ONLY valid JSON:\n")[-1]
        return heuristic_triage_json(original_input)

    router = MultiProviderRouter(
        providers=[
            MockProvider("openai", "gpt-4o-mini", primary_handler),
            MockProvider("anthropic", "claude-3-5-haiku-latest", fallback_handler),
        ],
        cache=InMemoryCache(),
        budget=BudgetGuard(default_limit_usd=10.0),
    )

    passed = 0
    total_failovers = 0
    total_repairs = 0

    for case in cases:
        res = await router.extract(
            ExtractRequest(
                tenant_id="eval-suite",
                schema_name="incident_triage",
                input_text=case["input_text"],
                bypass_cache=True,
            )
        )
        total_failovers += res.failover_count
        total_repairs += res.repair_attempts
        ok = (
            res.data["severity"] == case["expected_severity"]
            and res.data["category"] == case["expected_category"]
        )
        if ok:
            passed += 1
        print(
            f"[{case['id']}] {'PASS' if ok else 'FAIL'} | provider={res.provider} "
            f"| failovers={res.failover_count} | repairs={res.repair_attempts}"
        )

    accuracy = (passed / len(cases)) * 100.0
    print(
        f"\nEval Summary: {passed}/{len(cases)} passed ({accuracy:.1f}% accuracy), "
        f"failovers_recovered={total_failovers}, schema_repairs={total_repairs}"
    )
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
