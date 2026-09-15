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
            import httpx

            from .key_resolver import KeyResolver

            async with httpx.AsyncClient(timeout=15) as client:
                resolver = KeyResolver(settings.laravel_api_url, settings.agent_api_token)
                key_info = await resolver.resolve(1, client)
                api_key = (key_info or {}).get("api_key") or settings.gemini_api_key

                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent",
                    params={"key": api_key},
                    headers={"x-goog-api-client": "whashat-health"},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": "ping."}]}],
                        "generationConfig": {"maxOutputTokens": 1},
                    },
                )

            if resp.status_code == 200:
                components["gemini"] = "ok"
            elif resp.status_code == 429:
                components["gemini"] = "quota"
            elif resp.status_code in (401, 403):
                components["gemini"] = "auth"
            elif resp.status_code == 404:
                components["gemini"] = "model"
            else:
                components["gemini"] = "down"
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
