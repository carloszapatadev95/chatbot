from __future__ import annotations

import logging
from typing import AsyncGenerator

import httpx
import psycopg
from psycopg.rows import dict_row

from .config import Settings

logger = logging.getLogger(__name__)

_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


async def get_pg_pool() -> AsyncGenerator[psycopg.AsyncConnection, None]:
    settings = get_settings()
    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, row_factory=dict_row, autocommit=True, connect_timeout=5
    ) as conn:
        yield conn


def _normalize_tool_base_url(raw: str) -> str:
    """Garantiza que la base URL del anfitrión incluya el prefijo ``/api/v1``.

    En producción es fácil que la variable de entorno quede como
    ``https://host`` (sin el sufijo) y el agente pegue un 404 en cada tool
    (el catálogo se veía vacío). Se normaliza aquí, de forma idempotente,
    para que funcione tanto con el valor correcto como sin el sufijo.
    """
    base = (raw or "").strip().rstrip("/")
    if not base:
        return base
    if not base.endswith("/api/v1"):
        base = f"{base}/api/v1"
    return base


async def get_http_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    settings = get_settings()
    async with httpx.AsyncClient(
        base_url=_normalize_tool_base_url(settings.tool_base_url),
        headers={"Authorization": f"Bearer {settings.agent_api_token}"},
        timeout=settings.tool_timeout_seconds,
    ) as client:
        yield client
