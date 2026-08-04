"""KeyResolver — obtiene la API key descifrada del provider via endpoint Laravel.

A年版 2026-07-30: Multi-tenant. El agente Python hace JOIN con llm_models/llm_providers
para resolver el provider, y luego llama a Laravel para obtener la API key descifrada
(sin exponer APP_KEY).

Cache en memoria (TTL 5 min) para evitar un HTTP request por cada /chat.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 300  # 5 minutos


class KeyResolver:
    """Cache LRU de API keys por provider_id."""

    def __init__(self, laravel_api_url: str, agent_token: str) -> None:
        self.base_url = laravel_api_url.rstrip("/")
        self.token = agent_token
        self._cache: dict[int, tuple[float, dict[str, Any]]] = {}

    async def resolve(
        self,
        provider_id: int | None,
        http_client: httpx.AsyncClient,
    ) -> dict[str, Any] | None:
        """Devuelve {api_key, config, is_active, provider} o None si hay error.

        Para providers sin provider_id (legacy path), retorna None — el caller
        debe usar el fallback de settings.gemini_api_key.
        """
        if provider_id is None:
            return None

        now = time.time()
        cached = self._cache.get(provider_id)
        if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
            return cached[1]

        try:
            response = await http_client.get(
                f"{self.base_url}/internal/provider-key/{provider_id}",
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            logger.warning("KeyResolver: failed to fetch provider %s: %s", provider_id, exc)
            return None

        self._cache[provider_id] = (now, data)
        return data

    def invalidate(self, provider_id: int | None = None) -> None:
        """Invalida la cache de un provider especifico o todo."""
        if provider_id is None:
            self._cache.clear()
        else:
            self._cache.pop(provider_id, None)
