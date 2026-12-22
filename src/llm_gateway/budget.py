from dataclasses import dataclass


class BudgetExceededError(Exception):
    def __init__(self, tenant_id: str, spent_usd: float, limit_usd: float):
        super().__init__(
            f"Tenant '{tenant_id}' exceeded daily LLM budget (${spent_usd:.4f} / ${limit_usd:.4f})"
        )
        self.tenant_id = tenant_id
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


@dataclass
class TenantUsage:
    tenant_id: str
    limit_usd: float
    spent_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    requests_count: int = 0


class BudgetGuard:
    """Tracks per-tenant token consumption and enforces USD spend caps."""

    def __init__(self, default_limit_usd: float = 5.0) -> None:
        self.default_limit_usd = default_limit_usd
        self._usage: dict[str, TenantUsage] = {}

    def set_limit(self, tenant_id: str, limit_usd: float) -> None:
        usage = self.get_usage(tenant_id)
        usage.limit_usd = limit_usd

    def get_usage(self, tenant_id: str) -> TenantUsage:
        if tenant_id not in self._usage:
            self._usage[tenant_id] = TenantUsage(
                tenant_id=tenant_id, limit_usd=self.default_limit_usd
            )
        return self._usage[tenant_id]

    def check_allowed(self, tenant_id: str) -> None:
        usage = self.get_usage(tenant_id)
        if usage.spent_usd >= usage.limit_usd:
            raise BudgetExceededError(tenant_id, usage.spent_usd, usage.limit_usd)

    def record(self, tenant_id: str, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        usage = self.get_usage(tenant_id)
        usage.spent_usd = round(usage.spent_usd + cost_usd, 6)
        usage.total_prompt_tokens += prompt_tokens
        usage.total_completion_tokens += completion_tokens
        usage.requests_count += 1
