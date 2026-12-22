import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

import redis.asyncio as redis


def make_cache_key(schema_name: str, input_text: str) -> str:
    digest = hashlib.sha256(f"{schema_name}::{input_text.strip()}".encode()).hexdigest()
    return f"llmgw:cache:{digest}"


class ResponseCache(ABC):
    @abstractmethod
    async def get(self, key: str) -> dict[str, Any] | None: ...

    @abstractmethod
    async def set(self, key: str, value: dict[str, Any], ttl_seconds: int = 3600) -> None: ...


class InMemoryCache(ResponseCache):
    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    async def get(self, key: str) -> dict[str, Any] | None:
        return self._store.get(key)

    async def set(self, key: str, value: dict[str, Any], ttl_seconds: int = 3600) -> None:
        self._store[key] = value


class RedisCache(ResponseCache):
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    async def get(self, key: str) -> dict[str, Any] | None:
        raw = await self._client.get(key)
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: dict[str, Any], ttl_seconds: int = 3600) -> None:
        await self._client.set(key, json.dumps(value), ex=ttl_seconds)
