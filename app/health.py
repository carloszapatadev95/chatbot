from __future__ import annotations

import logging
from datetime import datetime, timezone

import psycopg

from .config import Settings

logger = logging.getLogger(__name__)


async def check_health(settings: Settings) -> dict:
    components: dict[str, str] = {}

    components["agent_token"] = "ok" if settings.agent_api_token else "missing"

    try:
        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn, connect_timeout=3
        ) as conn:
            await conn.execute("SELECT 1")
            components["postgres"] = "ok"

            cur = await conn.execute(
                "SELECT extname FROM pg_extension WHERE extname = 'vector'"
            )
            row = await cur.fetchone()
            components["pgvector"] = "ok" if row else "down"
    except Exception:
        logger.exception("Health check postgres failed")
        components["postgres"] = "down"
        components["pgvector"] = "down"

    if settings.gemini_api_key:
        try:
            import google.generativeai as genai

            genai.configure(api_key=settings.gemini_api_key)
            for _ in genai.list_models():
                pass
            components["gemini"] = "ok"
        except Exception:
            logger.warning("Health check gemini failed (key present but API unreachable)")
            components["gemini"] = "down"
    else:
        components["gemini"] = "down"

    statuses = list(components.values())
    if all(s == "ok" for s in statuses):
        overall = "ok"
    elif all(s in ("ok", "missing") for s in statuses):
        overall = "degraded"
    else:
        overall = "degraded" if components.get("postgres") == "ok" else "down"

    return {
        "status": overall,
        "components": components,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0",
    }
