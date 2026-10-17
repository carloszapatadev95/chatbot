from __future__ import annotations

import logging
from datetime import datetime, timezone

import psycopg

from .config import Settings

logger = logging.getLogger(__name__)


async def _active_provider_key(
    settings: Settings,
) -> tuple[str | None, str | None, dict]:
    """Devuelve (nombre_del_proveedor, api_key, config) desde el registro PROPIO.

    Fase 4b: las claves salen de la base del Agent Kit (o del fallback legacy
    GEMINI_API_KEY del entorno). Nunca del anfitrión.

    Selección del proveedor a sondear: se prioriza el que los tenants REALMENTE
    usan (el más referenciado por ``ai_agent_configs`` → ``llm_models`` →
    ``llm_providers``). Sondear el "primer provider activo" por id daba un falso
    negativo en producción: reportaba `quota` por el provider #1 (gemini) aunque
    TODOS los tenants usaran openrouter, que estaba sano.
    """
    from psycopg.rows import dict_row

    from .provider_keys import resolve_provider_key

    try:
        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn,
            connect_timeout=settings.db_connect_timeout,
            row_factory=dict_row,
        ) as conn:
            # 1) Provider más usado por la config del agente de los tenants.
            cur = await conn.execute(
                """
                SELECT lp.id AS id
                FROM ai_agent_configs ac
                JOIN llm_models lm ON lm.id = ac.llm_model_id
                JOIN llm_providers lp ON lp.id = lm.provider_id
                WHERE lp.is_active = true AND lp.api_key_encrypted IS NOT NULL
                GROUP BY lp.id
                ORDER BY count(*) DESC, lp.id
                LIMIT 1
                """
            )
            row = await cur.fetchone()

            # 2) Fallback: primer provider activo con clave.
            if not row:
                cur = await conn.execute(
                    "SELECT id FROM llm_providers "
                    "WHERE is_active = true AND api_key_encrypted IS NOT NULL "
                    "ORDER BY id LIMIT 1"
                )
                row = await cur.fetchone()

            if row:
                payload = await resolve_provider_key(conn, int(row["id"]), settings, use_cache=False)
                if payload and payload.get("api_key"):
                    return (
                        payload.get("provider"),
                        payload["api_key"],
                        payload.get("config") or {},
                    )
    except Exception:
        logger.warning("No se pudo leer el registro de providers propio", exc_info=True)

    if settings.gemini_api_key:
        return "gemini", settings.gemini_api_key, {}
    return None, None, {}


async def _probe_llm(
    provider_name: str | None,
    api_key: str,
    config: dict,
    settings: Settings,
) -> str:
    """Valida la clave del provider ACTIVO con un endpoint gratuito (sin tokens).

    - gemini: generateContent con maxOutputTokens=1 (probe funcional real).
    - openai/openrouter: GET /models (no consume tokens).
    - anthropic: GET /v1/models (no consume tokens).
    - resto (cohere/ollama/...): no se puede validar sin gasto → 'configured'.
    """
    import httpx

    try:
        timeout = httpx.Timeout(15.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            if provider_name == "gemini":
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
            elif provider_name in ("openai", "openrouter"):
                base = (config.get("base_url") or "https://api.openai.com/v1").rstrip("/")
                resp = await client.get(
                    f"{base}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
            elif provider_name == "anthropic":
                resp = await client.get(
                    "https://api.anthropic.com/v1/models",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                    },
                )
            else:
                # Proveedor sin endpoint de validación libre (p.ej. ollama local).
                return "configured"
    except Exception:
        logger.warning("Health check %s failed (key present but API unreachable)", provider_name)
        return "down"

    if resp.status_code == 200:
        return "ok"
    if resp.status_code == 429:
        return "quota"
    if resp.status_code in (401, 403):
        return "auth"
    if resp.status_code == 404:
        return "model"
    return "down"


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

    provider_name, api_key, provider_config = await _active_provider_key(settings)
    if not api_key:
        components["llm"] = "missing"
    else:
        components["llm"] = await _probe_llm(
            provider_name, api_key, provider_config, settings
        )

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
