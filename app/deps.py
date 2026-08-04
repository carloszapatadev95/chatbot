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


async def get_http_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    settings = get_settings()
    async with httpx.AsyncClient(
        base_url=settings.laravel_api_url,
        headers={"Authorization": f"Bearer {settings.agent_api_token}"},
        timeout=15.0,
    ) as client:
        yield client
