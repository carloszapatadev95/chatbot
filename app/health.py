from __future__ import annotations

import logging
from datetime import datetime, timezone

import psycopg

from .config import Settings

logger = logging.getLogger(__name__)


async def _active_provider_key(settings: Settings) -> tuple[str | None, str | None]:
    """Devuelve (nombre_del_proveedor, api_key) desde el registro PROPIO.

    Fase 4b: las claves salen de la base del Agent Kit (o del fallback legacy
    GEMINI_API_KEY del entorno). Nunca del anfitrión.
    """
    from .provider_keys import resolve_provider_key

    try:
        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn, connect_timeout=settings.db_connect_timeout
        ) as conn:
            cur = await conn.execute(
                "SELECT id FROM llm_providers "
                "WHERE is_active = true AND api_key_encrypted IS NOT NULL "
                "ORDER BY id LIMIT 1"
            )
            row = await cur.fetchone()
            if row:
                payload = await resolve_provider_key(conn, int(row[0]), settings, use_cache=False)
                if payload and payload.get("api_key"):
                    return payload.get("provider"), payload["api_key"]
    except Exception:
        logger.warning("No se pudo leer el registro de providers propio", exc_info=True)

    if settings.gemini_api_key:
        return "gemini", settings.gemini_api_key
    return None, None


async def check_health(settings: Settings) -> dict:
    components: dict[str, str] = {}

    components["agent_token"] = "ok" if settings.agent_api_token else "missing"

    # BD propia del Agent Kit (database-per-service).
    try:
        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn, connect_timeout=settings.db_connect_timeout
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

    provider_name, api_key = await _active_provider_key(settings)
    if not api_key:
        components["llm"] = "missing"
    elif provider_name != "gemini":
        # Solo se sonda el proveedor con probe directo (Gemini). El resto se
        # reporta como configurado: validarlos requeriría consumir cuota.
        components["llm"] = "configured"
    else:
        try:
            import httpx

            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{settings.gemini_model}:generateContent",
                    params={"key": api_key},
                    headers={"x-goog-api-client": "agent-kit-health"},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": "ping."}]}],
                        "generationConfig": {"maxOutputTokens": 1},
                    },
                )

            if resp.status_code == 200:
                components["llm"] = "ok"
            elif resp.status_code == 429:
                components["llm"] = "quota"
            elif resp.status_code in (401, 403):
                components["llm"] = "auth"
            elif resp.status_code == 404:
                components["llm"] = "model"
            else:
                components["llm"] = "down"
        except Exception:
            logger.warning("Health check gemini failed (key present but API unreachable)")
            components["llm"] = "down"

    # Degradación legible: caída de la BD = "down"; todo lo demás degrada a
    # "degraded"; solo estado completo = "ok".
    degrading = {"down", "auth", "model", "quota", "missing"}
    if components.get("postgres") == "down":
        overall = "down"
    elif any(s in degrading for s in components.values()):
        overall = "degraded"
    else:
        overall = "ok"

    return {
        "status": overall,
        "components": components,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0",
    }
