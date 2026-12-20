from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

# Logging global a nivel INFO: sin esto, los logs custom del agente (app.*)
# caen en el lastResort de Python que solo imprime WARNING+, por lo que
# "Tool call: ..." y demás trazas INFO se perdían en `docker compose logs agent`.
logging.basicConfig(level=logging.INFO)

# Persistencia rotativa de TODAS las trazas del agente (INFO+) en
# agent-python/logs/agent.log — sin esto, `docker compose logs agent` solo
# muestra lo que quedó en el buffer del Docker daemon y se pierde al reiniciar
# el contenedor (esto enterraba el marcador AHORRO_TOKEN que cuantifica cuántas
# veces evitamos llamar al LLM con un atajo determinista).
try:
    import os
    from logging.handlers import RotatingFileHandler
    _log_dir = os.path.join(os.path.dirname(__file__), os.pardir, "logs")
    os.makedirs(_log_dir, exist_ok=True)
    _rfh = RotatingFileHandler(
        os.path.join(_log_dir, "agent.log"),
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    _rfh.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
    )
    logging.getLogger().addHandler(_rfh)
except Exception:
    # Nunca impedir el arranque por un problema de logging.
    logging.getLogger(__name__).exception("RotatingFileHandler no disponible")


import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .agent import process as agent_process
from .config import Settings
from .deps import get_http_client, get_pg_pool, get_settings
from .embeddings import generate_embedding
from .health import check_health
from .memory import insert_message, retrieve_top_k
from .provider_keys import (
    encrypt_secret,
    invalidate_key_cache,
    mask_secret,
    resolve_provider_key,
    set_provider_key,
)
from .security import verify_agent_token
from .tools import execute_tool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Vitrina pública del tenant
# ---------------------------------------------------------------------------
def _get_tenant_landing_url(central_domain: str, slug: str) -> str:
    """URL pública de la vitrina web del tenant (prompt Nivel A/B).

    - central_domain puede traer puerto ('localhost:8082'): se respeta tal cual.
    - Esquema: http:// para hosts locales (dev/túnel), https:// para dominios
      reales. El commit original hardcodeaba https://, roto en local.
    """
    domain = (central_domain or "").strip().rstrip("/")
    if not domain or not slug:
        return ""
    # Ya trae esquema completo (http(s)://...): no reescribir.
    if domain.startswith(("http://", "https://")):
        return f"{domain}/t/{slug}"
    local = (
        "localhost" in domain
        or domain.startswith(("127.", "0.0.0.0"))
        or domain.endswith(".local")
    )
    scheme = "http" if local else "https"
    return f"{scheme}://{domain}/t/{slug}"


app = FastAPI(
    title="Agent Kit API",
    description=(
        "Agent Kit — microservicio autónomo de agente conversacional de IA. "
        "Multi-provider LLM + Function Calling + memoria vectorial (pgvector). "
        "Agnóstico del backend anfitrión: se integra vía el contrato de tools."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatContextItem(BaseModel):
    role: str
    content: str
    similarity: float | None = None
    created_at: str | None = None


class TenantContext(BaseModel):
    """Contexto del tenant provisto por el anfitrión en cada request.

    El Agent Kit es autónomo y NO lee la base del anfitrión; por eso estos datos
    (que antes se leían de `tenants`/`products`) viajan en el request. El
    anfitrión es la fuente de verdad de su propio dominio.
    """

    timezone: str = "UTC"
    business_model: str | None = Field(default=None, max_length=20)
    slug: str | None = Field(default=None, max_length=100)
    catalog_landing_url: str | None = None
    active_products_count: int | None = Field(default=None, ge=0)
    # Costo de envío (informativo; el anfitrión lo recalcula al crear la orden).
    delivery_fee: float | None = Field(default=None, ge=0)
    free_delivery_from: float | None = Field(default=None, ge=0)


class ChatRequest(BaseModel):
    tenant_id: str = Field(max_length=50)
    customer_id: str | None = None
    customer_phone: str | None = None
    message: str = Field(max_length=4000)
    conversation_id: str | None = None
    context: list[ChatContextItem] = []
    reminder_pending: bool = False
    reminder_appointment_id: str | None = None
    tenant: TenantContext | None = Field(
        default=None,
        description=(
            "Contexto del tenant (timezone, business_model, slug, catálogo). "
            "Recomendado: el anfitrión lo envía en cada request para que el "
            "agente no dependa de ninguna BD ajena."
        ),
    )
    business_model: str | None = Field(
        default=None,
        max_length=20,
        description=(
            "Modelo de negocio del tenant ('services' | 'retail' | 'hybrid'). "
            "El agente filtra sus tools según este valor. Si se omite, se usa "
            "`tenant.business_model` y, en última instancia, 'services'."
        ),
    )


class ToolCallTrace(BaseModel):
    tool: str
    arguments: dict = {}
    result: dict | None = None
    duration_ms: int = 0


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCallTrace] = []
    assistant_embedding: list[float] | None = None
    conversation_id: str | None = None
    urgency_level: str = "NORMAL"
    provider_error: str | None = None
    empty_response: bool = False
    reminder_action: str | None = None
    booking_success: bool = False


class EmbedRequest(BaseModel):
    text: str = Field(max_length=8000)
    task_type: str = "RETRIEVAL_DOCUMENT"


class EmbedResponse(BaseModel):
    embedding: list[float]
    model: str


class AgentConfig(BaseModel):
    tenant_id: str
    agent_name: str = "Asistente"
    tone: str = "profesional y amable"
    # El default debe seguir al modelo VIGENTE del stack (antes gemini-2.0-flash-exp,
    # retirado de la API → cualquier caída a este default era 404 invisible).
    model_name: str = "gemini-3.6-flash"
    llm_model_id: int | None = None
    temperature: float = 0.7
    max_output_tokens: int = 1024
    top_p: float = 0.95
    embedding_model: str = "gemini-embedding-2"
    system_prompt_override: str | None = None
    updated_at: str | None = None

    model_config = {"protected_namespaces": ()}


class AgentConfigUpdate(BaseModel):
    agent_name: str | None = None
    tone: str | None = None
    model_name: str | None = None
    llm_model_id: int | None = Field(
        default=None,
        description="Modelo del registro propio (/admin/llm/models) a usar.",
    )
    temperature: float | None = Field(None, ge=0, le=1)
    max_output_tokens: int | None = Field(None, ge=256, le=4096)
    top_p: float | None = Field(None, ge=0.1, le=1.0)
    embedding_model: str | None = None
    system_prompt_override: str | None = Field(None, max_length=4000)

    model_config = {"protected_namespaces": ()}


class HealthStatus(BaseModel):
    status: str
    components: dict[str, str]
    timestamp: str | None = None
    version: str = "1.0.0"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/metrics/token-savings", tags=["Metrics"])
async def get_token_savings(
    _token: str = Depends(verify_agent_token),
):
    """Mide el AHORRO REAL de tokens del agente (super-admin ONLY — lo llama Laravel con este token).

    Fuente honesta: el MISMO agent.log rotativo que el RotatingFileHandler ya escribe
    (agent-python/logs/agent.log). El medidor NO inventa tablas ni contadores: cuenta
    los marcadores `AHORRO_TOKEN` que agent.py deja en cada atajo determinista
    (clean_greeting / direct_manage / pending_product / checkout_confirmation /
    direct_cart_selection / ...) y agrega:
      - sin_LLM=True  → una llamada al modelo EVITADA (tokens que el LLM no gastó)
      - tokens_saved = N (cuando agent.py midió el ahorro concreto del shortcut)
    Si HOY no hay marcadores en runtime, devuelve totales en 0 con `log_lines_seen: 0`
    honesto — el panel lo muestra como "en arranque", no como un número inventado.
    """
    import os
    import re
    from glob import glob

    _log_dir = os.path.join(os.path.dirname(__file__), os.pardir, "logs")
    _log_file = os.path.join(_log_dir, "agent.log")

    entries = []
    for path in sorted(glob(_log_file), reverse=True):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if "AHORRO_TOKEN" not in line:
                        continue
                    m = re.search(
                        r"AHORRO_TOKEN\s+"
                        r"(?:route=(?P<route>\S+))?\s*"
                        r"(?:tenant=(?P<tenant>\S+))?\s*"
                        r"(?:conv=(?P<conv>\S+))?\s*"
                        r"(?:sin_LLM=(?P<sin_llm>\w+))?\s*"
                        r"(?:tokens=(?P<tokens>[0-9]+(?:\.[0-9]+)?))?",
                        line,
                    )
                    if not m:
                        continue
                    d = m.groupdict()
                    if not d.get("route"):
                        continue
                    entries.append(
                        {
                            "route": d["route"] or "unknown",
                            "tenant": d["tenant"] or "unknown",
                            "conv": d["conv"] or "unknown",
                            "sin_llm": d["sin_llm"] == "True",
                            "tokens_saved": float(d["tokens"] or 0),
                            "raw": line.rstrip(),
                        }
                    )
        except OSError:
            continue

    by_route = {}
    by_tenant = {}
    for e in entries:
        by_route[e["route"]] = by_route.get(e["route"], 0) + 1
        by_tenant[e["tenant"]] = by_tenant.get(e["tenant"], 0) + 1

    return {
        "log_file": _log_file,
        "log_lines_seen": len(entries),
        "calls_avoided": sum(1 for e in entries if e["sin_llm"]),
        "total_tokens_saved": round(sum(e["tokens_saved"] for e in entries), 2),
                "by_route": {
                    "total": by_route,
                },
        "by_tenant": {
            "total": by_tenant,
        },
        "last_entry_raw": entries[-1]["raw"] if entries else None,
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )


@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "message": "Agent Kit v1.0.0", "docs": "/docs"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health", response_model=HealthStatus, tags=["Health"])
async def health(settings: Settings = Depends(get_settings)):
    return await check_health(settings)


class LlmProviderPayload(BaseModel):
    """Proveedor LLM del host para replicar en el catálogo propio del agente."""

    id: int
    name: str = Field(max_length=50)
    is_active: bool = True
    base_url: str | None = None
    # Llave en claro por el canal interno (HTTPS + Bearer AGENT_API_TOKEN);
    # el agente la re-cifra con AGENT_ENCRYPTION_KEY (agent:v1:) antes de
    # guardar. Si no viene, se conserva la ya almacenada.
    api_key_plain: str | None = None


class LlmModelPayload(BaseModel):
    """Modelo LLM del host para replicar en el catálogo propio del agente."""

    id: int
    name: str = Field(max_length=100)
    provider_id: int
    is_whitelisted: bool = True


class AgentConfigPayload(BaseModel):
    """Config del agente que el panel del host empuja (solo lo que el admin edita)."""

    agent_name: str | None = Field(default=None, max_length=50)
    tone: str | None = Field(default=None, max_length=100)
    model_name: str | None = Field(default=None, max_length=100)
    embedding_model: str | None = Field(default=None, max_length=100)
    system_prompt_override: str | None = None
    # Parámetros de generación (sync 20-dic: sin esto los truncados a 1024
    # tokens persistían aunque el panel los subiera).
    max_output_tokens: int | None = Field(default=None, ge=256, le=8192)
    temperature: float | None = Field(default=None, ge=0, le=1)
    top_p: float | None = Field(default=None, ge=0.1, le=1)
    # Catálogo (ids compartidos con el host): sin esto, un modelo creado nuevo
    # en el panel no existe en la BD del agente, el JOIN de /chat devuelve NULL
    # y el tenant cae al fallback Gemini sin key ("GeminiProvider requires
    # api_key" — bug de sync detectado con cz-studio, 19-dic).
    llm_model_id: int | None = None
    llm_model_name: str | None = Field(default=None, max_length=100)
    llm_provider: LlmProviderPayload | None = None


@app.put("/internal/agent-config/{tenant_id}", tags=["Internal"])
async def upsert_agent_config(
    tenant_id: str,
    payload: AgentConfigPayload,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    """Sincroniza la config del agente desde el panel del host (Bearer token).

    Solo ESCRIBE los campos que lleguen no nulos; el resto se conserva.
    Idempotente: si no existe la fila, la crea con los defaults del entorno.
    """
    async with await psycopg.AsyncConnection.connect(settings.db_dsn, autocommit=True) as conn:
        cur = await conn.execute(
            "SELECT tenant_id FROM ai_agent_configs WHERE tenant_id = %s", (tenant_id,)
        )
        exists = await cur.fetchone()

        # Réplica del CATÁLOGO de proveedores/modelos (hallazgo 19-dic: el sync
        # solo escribía ai_agent_configs; un modelo creado nuevo en el panel no
        # existía en la BD del agente, el JOIN de /chat devolvía NULL y el
        # tenant caía al fallback Gemini sin key).
        #
        # El upsert va POR NAME (clave natural, unique en ambas tablas): los
        # ids del host NO se replican (chocarían con los propios del agente y
        # no se usan para la resolución local).
        prov_id: int | None = None
        if payload.llm_provider is not None:
            prov = payload.llm_provider
            enc_key = encrypt_secret(prov.api_key_plain, settings) if prov.api_key_plain else None
            cfg_json = json.dumps({"base_url": prov.base_url} if prov.base_url else {})

            cur = await conn.execute(
                "SELECT id FROM llm_providers WHERE name = %s", (prov.name,)
            )
            prow = await cur.fetchone()

            if prow:
                await conn.execute(
                    """
                    UPDATE llm_providers
                       SET is_active = %s,
                           config = %s::jsonb,
                           api_key_encrypted = COALESCE(%s, api_key_encrypted)
                     WHERE id = %s
                    """,
                    (prov.is_active, cfg_json, enc_key, prow[0]),
                )
                prov_id = prow[0]
            else:
                cur = await conn.execute(
                    """
                    INSERT INTO llm_providers (name, display_name, is_active, config, api_key_encrypted)
                    VALUES (%s, %s, %s, %s::jsonb, %s)
                    RETURNING id
                    """,
                    (prov.name, prov.name, prov.is_active, cfg_json, enc_key),
                )
                prov_id = (await cur.fetchone())[0]

            # Invalida el cache de keys (TTL 5 min): la nueva key debe valer YA.
            invalidate_key_cache(prov_id)

        model_id: int | None = None
        if payload.llm_model_name and prov_id is not None:
            cur = await conn.execute(
                "SELECT id FROM llm_models WHERE name = %s AND provider_id = %s",
                (payload.llm_model_name, prov_id),
            )
            mrow = await cur.fetchone()

            if mrow:
                model_id = mrow[0]
                await conn.execute(
                    "UPDATE llm_models SET is_whitelisted = %s WHERE id = %s",
                    (True, model_id),
                )
            else:
                cur = await conn.execute(
                    """
                    INSERT INTO llm_models (provider_id, name, is_whitelisted)
                    VALUES (%s, %s, %s)
                    RETURNING id
                    """,
                    (prov_id, payload.llm_model_name, True),
                )
                model_id = (await cur.fetchone())[0]

        if exists:
            await conn.execute(
                """
                UPDATE ai_agent_configs
                   SET agent_name = COALESCE(%s, agent_name),
                       tone = COALESCE(%s, tone),
                       model_name = COALESCE(%s, model_name),
                       embedding_model = COALESCE(%s, embedding_model),
                       system_prompt_override = COALESCE(%s, system_prompt_override),
                       llm_model_id = COALESCE(%s, llm_model_id),
                       max_output_tokens = COALESCE(%s, max_output_tokens),
                       temperature = COALESCE(%s, temperature),
                       top_p = COALESCE(%s, top_p),
                       updated_at = now()
                 WHERE tenant_id = %s
                """,
                (
                    payload.agent_name,
                    payload.tone,
                    payload.model_name,
                    payload.embedding_model,
                    payload.system_prompt_override,
                    model_id,
                    payload.max_output_tokens,
                    payload.temperature,
                    payload.top_p,
                    tenant_id,
                ),
            )
        else:
            await conn.execute(
                """
                INSERT INTO ai_agent_configs
                    (tenant_id, agent_name, tone, model_name, embedding_model,
                     system_prompt_override, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, now())
                """,
                (
                    tenant_id,
                    payload.agent_name or "Asistente",
                    payload.tone or "Profesional",
                    payload.model_name or settings.gemini_model,
                    payload.embedding_model or settings.gemini_embedding_model,
                    payload.system_prompt_override,
                ),
            )

        cur = await conn.execute(
            "SELECT tenant_id, agent_name, tone, model_name FROM ai_agent_configs WHERE tenant_id = %s",
            (tenant_id,),
        )
        row = await cur.fetchone()

    return {"status": "ok", "config": row}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def post_chat(
    request: ChatRequest,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
    http_client=Depends(get_http_client),
):
    try:
        from psycopg.rows import dict_row

        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn, row_factory=dict_row, autocommit=True
        ) as conn:
            cur = await conn.execute(
                """
                SELECT ac.*,
                       lm.id  AS llm_model_id_join,
                       lm.name AS llm_model_name,
                       lp.id  AS llm_provider_id,
                       lp.name AS provider_name_join,
                       lp.config AS provider_config_join,
                       lp.is_active AS provider_is_active
                FROM ai_agent_configs ac
                LEFT JOIN llm_models lm ON lm.id = ac.llm_model_id
                LEFT JOIN llm_providers lp ON lp.id = lm.provider_id
                WHERE ac.tenant_id = %s
                """,
                (request.tenant_id,),
            )
            config_row = await cur.fetchone()

            # Tenant NUEVO sin configuracion: el panel crea la fila en la BD del
    # host, pero el agente lee la SUYA. Sin esto, todo tenant recien creado
    # queda mudo. Se inserta una config por defecto (idempotente) y se lee.
            if config_row is None:
                _default_name = "Asistente"
                try:
                    _bp = (request.tenant.business_profile or {}) if request.tenant else {}
                    _default_name = str(_bp.get("business_name") or _default_name)
                except Exception:
                    pass

                await cur.execute(
                    """
                    INSERT INTO ai_agent_configs
                        (tenant_id, agent_name, tone, model_name, embedding_model,
                         temperature, max_output_tokens, top_p, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (tenant_id) DO NOTHING
                    RETURNING tenant_id
                    """,
                    (
                        request.tenant_id,
                        _default_name,
                        "Profesional",
                        settings.gemini_model,
                        settings.gemini_embedding_model,
                        0.7,
                        1024,
                        0.95,
                    ),
                )
                config_row = await cur.fetchone()
                if config_row is None:
                    logger.warning("No se pudo crear la config por defecto de %s", request.tenant_id)

            config = dict(config_row) if config_row else {}

            # Contexto del tenant: lo envía el anfitrión (fuente de verdad de su
            # propio dominio). ANTES se leía de las tablas `tenants` y `products`
            # del anfitrión; hoy el Agent Kit no lee ninguna BD ajena.
            ctx = request.tenant or TenantContext()
            config["tenant_timezone"] = (ctx.timezone or "UTC").strip() or "UTC"

            # Fresh Start: modelo de negocio (services/retail/hybrid).
            # Autoridad 1: `business_model` de compatibilidad (lo resuelve el
            # anfitrión). Autoridad 2: `tenant.business_model`. Fallback
            # 'services' (defensivo, la migración default).
            config["business_model"] = (
                (request.business_model or "").strip()
                or ((ctx.business_model or "").strip())
                or "services"
            )

            # URL pública de la vitrina del tenant + umbral de catálogo grande.
            if ctx.catalog_landing_url:
                config["catalog_landing_url"] = ctx.catalog_landing_url
            elif ctx.slug:
                config["catalog_landing_url"] = _get_tenant_landing_url(
                    settings.central_domain, ctx.slug
                )
            config["catalog_large_threshold"] = settings.catalog_large_threshold
            config["active_products_count"] = int(ctx.active_products_count or 0)
            # Costo de envío (informativo; el anfitrión lo recalcula al crear la
            # orden). Solo se pasa si el host lo reporta.
            if ctx.delivery_fee is not None:
                config["delivery_fee"] = float(ctx.delivery_fee)
            if ctx.free_delivery_from is not None:
                config["free_delivery_from"] = float(ctx.free_delivery_from)

            # Multi-Provider LLM (ADR-09): provider y modelo salen del registro
            # PROPIO del Agent Kit; la API key se descifra desde SU propia BD
            # (Fase 4b) — sin HTTP al anfitrión.
            provider_id = config.get("llm_provider_id")
            if provider_id is not None:
                config["provider_name"] = config.get("provider_name_join") or "gemini"
                config["model_name"] = config.get("llm_model_name") or config.get("model_name") or "gemini-3.6-flash"
                # psycopg devuelve las columnas JSONB como str: decodificar a dict.
                from .agent import _normalize_provider_config
                config["provider_config"] = _normalize_provider_config(
                    config.get("provider_config_join") or config.get("provider_config") or {}
                )
                key_info = await resolve_provider_key(conn, provider_id, settings)
                if key_info and key_info.get("api_key"):
                    config["resolved_api_key"] = key_info["api_key"]
            # Legacy: si llm_model_id es NULL, agent.py hace fallback a "gemini"
            # + settings.gemini_api_key. Las columnas provider_name/provider_config
            # de Phase 1 se respetan.

            # Ahorro de tokens: el historial que manda Laravel (últimas 20) puede
            # pesar decenas de miles de caracteres en conversaciones largas y
            # domina el coste por mensaje. _cap_context recorta a una ventana fija
            # de turnos y limita el largo de cada mensaje (los flujos
            # deterministas viven en caches, no en este historial).
            from .agent import _cap_context
            context_items = _cap_context([
                {"role": c.role, "content": c.content}
                for c in request.context
            ])

            # UC-09 — RAG: retrieve semantically similar past messages (long-term memory).
            # Cuando ya viene historial lineal reciente (context), la RAG se omite para
            # no desordenar la cronología de la conversación (mezclaba mensajes antiguos
            # antes de los recientes y causaba pérdida de contexto).
            if not context_items:
                memory_context = []
                try:
                    query_embedding = await generate_embedding(
                        request.message,
                        settings,
                        task_type="RETRIEVAL_QUERY",
                        embedding_model=config.get("embedding_model"),
                    )
                    rows = await retrieve_top_k(
                        conn,
                        tenant_id=request.tenant_id,
                        customer_id=request.customer_id,
                        query_embedding=query_embedding,
                        k=5,
                    )
                    for row in rows:
                        similarity = float(row.get("similarity", 0))
                        if similarity >= 0.4:
                            memory_context.append({
                                "role": row["role"],
                                "content": row["content"],
                                "similarity": similarity,
                                "created_at": row["created_at"].isoformat() if row.get("created_at") else None,
                            })
                except Exception:
                    logger.warning("Failed to retrieve memory context (RAG)")

                context_items = memory_context + context_items

            result = await agent_process(
                message=request.message,
                tenant_id=request.tenant_id,
                customer_id=request.customer_id,
                customer_phone=request.customer_phone,
                context=context_items,
                conversation_id=request.conversation_id,
                reminder_pending=request.reminder_pending,
                config=config,
                settings=settings,
                http_client=http_client,
                reminder_appointment_id=request.reminder_appointment_id,
            )

            try:
                user_embedding = await generate_embedding(
                    request.message,
                    settings,
                    task_type="RETRIEVAL_QUERY",
                    embedding_model=config.get("embedding_model"),
                )
                await insert_message(
                    conn,
                    tenant_id=request.tenant_id,
                    customer_id=request.customer_id,
                    message_id=None,
                    role="user",
                    content=request.message,
                    embedding=user_embedding,
                )
            except Exception:
                logger.warning("Failed to persist user message embedding")

            if result.get("assistant_embedding"):
                try:
                    await insert_message(
                        conn,
                        tenant_id=request.tenant_id,
                        customer_id=request.customer_id,
                        message_id=None,
                        role="assistant",
                        content=result["reply"],
                        embedding=result["assistant_embedding"],
                    )
                except Exception:
                    logger.warning("Failed to persist assistant embedding")

    except Exception as e:
        logger.exception("Error in /chat")
        if "API key not valid" in str(e) or "API_KEY_INVALID" in str(e):
            raise HTTPException(status_code=503, detail="Gemini API unavailable")
        raise HTTPException(status_code=503, detail=f"Service unavailable: {e}")

    return ChatResponse(**result)


@app.post("/embed", response_model=EmbedResponse, tags=["Embeddings"])
async def post_embed(
    request: EmbedRequest,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    try:
        embedding = await generate_embedding(request.text, settings, request.task_type)
    except Exception as e:
        logger.exception("Embedding generation failed")
        if "API key not valid" in str(e) or "API_KEY_INVALID" in str(e):
            raise HTTPException(status_code=503, detail="Gemini API unavailable")
        raise HTTPException(status_code=503, detail=f"Embedding service unavailable: {e}")
    return EmbedResponse(
        embedding=embedding,
        model=settings.gemini_embedding_model,
    )


@app.get("/config/{tenant_id}", response_model=AgentConfig, tags=["Config"])
async def get_agent_config(
    tenant_id: str,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True
    ) as conn:
        cur = await conn.execute(
            "SELECT tenant_id, agent_name, tone, model_name, llm_model_id, "
            "temperature, max_output_tokens, top_p, embedding_model, "
            "system_prompt_override, updated_at "
            "FROM ai_agent_configs WHERE tenant_id = %s",
            (tenant_id,),
        )
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Agent config not found")

        cols = [d.name for d in cur.description]
        data = dict(zip(cols, row))
        if data.get("updated_at"):
            data["updated_at"] = data["updated_at"].isoformat()

    return AgentConfig(**data)


@app.put("/config/{tenant_id}", response_model=AgentConfig, tags=["Config"])
async def update_agent_config(
    tenant_id: str,
    update: AgentConfigUpdate,
    request: Request,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    x_source = request.headers.get("x-source")
    if x_source not in ("laravel-admin", "agent-kit-admin"):
        raise HTTPException(
            status_code=403,
            detail="X-Source: agent-kit-admin header required",
        )

    updates = update.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=422, detail="No fields to update")

    set_clauses = ", ".join(f"{k} = %({k})s" for k in updates)
    updates["tenant_id"] = tenant_id

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True
    ) as conn:
        await conn.execute(
            f"UPDATE ai_agent_configs SET {set_clauses}, updated_at = now() "
            "WHERE tenant_id = %(tenant_id)s",
            updates,
        )

        cur = await conn.execute(
            "SELECT tenant_id, agent_name, tone, model_name, llm_model_id, "
            "temperature, max_output_tokens, top_p, embedding_model, "
            "system_prompt_override, updated_at "
            "FROM ai_agent_configs WHERE tenant_id = %s",
            (tenant_id,),
        )
        row = await cur.fetchone()
        if not row:
            # Alta implícita: la configuración del agente es propiedad del
            # Agent Kit, por lo que un tenant nuevo no depende de que el
            # anfitrión haya insertado la fila previamente.
            keys = ["tenant_id"] + [k for k in updates if k != "tenant_id"]
            cols_sql = ", ".join(keys)
            vals_sql = ", ".join(f"%({k})s" for k in keys)
            await conn.execute(
                f"INSERT INTO ai_agent_configs ({cols_sql}) VALUES ({vals_sql}) "
                "ON CONFLICT (tenant_id) DO NOTHING",
                updates,
            )

            cur = await conn.execute(
                "SELECT tenant_id, agent_name, tone, model_name, llm_model_id, "
                "temperature, max_output_tokens, top_p, embedding_model, "
                "system_prompt_override, updated_at "
                "FROM ai_agent_configs WHERE tenant_id = %s",
                (tenant_id,),
            )
            row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Agent config not found")

        cols = [d.name for d in cur.description]
        data = dict(zip(cols, row))
        if data.get("updated_at"):
            data["updated_at"] = data["updated_at"].isoformat()

    return AgentConfig(**data)


# ---------------------------------------------------------------------------
# Admin — registro de proveedores y modelos LLM (propiedad del Agent Kit)
#
# Fase 4b: las API keys viven en la BD del agente, cifradas con la clave propia
# (AGENT_ENCRYPTION_KEY). El anfitrión ya no sirve claves vía
# /internal/provider-key: administra el registro AQUÍ. El secreto jamás sale
# del agente; solo se expone una máscara.
# ---------------------------------------------------------------------------

class LlmProviderOut(BaseModel):
    id: int
    name: str
    display_name: str
    config: dict | None = None
    is_active: bool = True
    default_model_id: int | None = None
    api_key_masked: str = ""

    model_config = {"protected_namespaces": ()}


class LlmProviderCreate(BaseModel):
    name: str = Field(
        max_length=50,
        pattern="^(gemini|anthropic|openai|cohere|ollama|openrouter|open_source|custom)$",
    )
    display_name: str = Field(max_length=100)
    config: dict | None = None
    is_active: bool = True
    api_key: str | None = Field(
        default=None,
        description="Solo escritura: se cifra en reposo con AGENT_ENCRYPTION_KEY.",
    )

    model_config = {"protected_namespaces": ()}


class LlmProviderUpdate(BaseModel):
    display_name: str | None = Field(default=None, max_length=100)
    config: dict | None = None
    is_active: bool | None = None
    default_model_id: int | None = None
    api_key: str | None = Field(
        default=None,
        description="Actualiza la clave; cadena vacía la elimina. Nunca se devuelve.",
    )

    model_config = {"protected_namespaces": ()}


class LlmModelOut(BaseModel):
    id: int
    provider_id: int
    name: str
    family: str | None = None
    max_input_tokens: int | None = None
    supports_tools: bool = True
    supports_vision: bool = False
    is_whitelisted: bool = False
    cost_per_1k_in: float | None = None
    cost_per_1k_out: float | None = None

    model_config = {"protected_namespaces": ()}


class LlmModelCreate(BaseModel):
    provider_id: int
    name: str = Field(max_length=100)
    family: str | None = Field(default=None, max_length=50)
    max_input_tokens: int | None = None
    supports_tools: bool = True
    supports_vision: bool = False
    is_whitelisted: bool = False
    cost_per_1k_in: float | None = None
    cost_per_1k_out: float | None = None

    model_config = {"protected_namespaces": ()}


def _require_unique(exc: Exception) -> None:
    if getattr(exc, "sqlstate", None) == "23505":  # unique_violation
        raise HTTPException(status_code=409, detail="Registra duplicada")
    raise


@app.get("/admin/llm/providers", response_model=list[LlmProviderOut], tags=["Admin LLM"])
async def list_llm_providers(
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.rows import dict_row

    from .provider_keys import decrypt_secret

    async with await psycopg.AsyncConnection.connect(settings.db_dsn) as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, name, display_name, config, is_active, default_model_id, "
                "api_key_encrypted FROM llm_providers ORDER BY id"
            )
            rows = await cur.fetchall()

    return [
        LlmProviderOut(
            id=row["id"],
            name=row["name"],
            display_name=row["display_name"],
            config=row.get("config"),
            is_active=row.get("is_active", True),
            default_model_id=row.get("default_model_id"),
            api_key_masked=mask_secret(decrypt_secret(row.get("api_key_encrypted"), settings)),
        )
        for row in rows
    ]


@app.get(
    "/admin/llm/providers/{provider_id}",
    response_model=LlmProviderOut,
    tags=["Admin LLM"],
)
async def get_llm_provider(
    provider_id: int,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.rows import dict_row

    from .provider_keys import decrypt_secret

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, row_factory=dict_row
    ) as conn:
        row = await (
            await conn.execute(
                "SELECT id, name, display_name, config, is_active, default_model_id, "
                "api_key_encrypted FROM llm_providers WHERE id = %s",
                (provider_id,),
            )
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Provider not found")

    return LlmProviderOut(
        id=row["id"],
        name=row["name"],
        display_name=row["display_name"],
        config=row.get("config"),
        is_active=row.get("is_active", True),
        default_model_id=row.get("default_model_id"),
        api_key_masked=mask_secret(decrypt_secret(row.get("api_key_encrypted"), settings)),
    )


@app.post("/admin/llm/providers", response_model=LlmProviderOut, status_code=201, tags=["Admin LLM"])
async def create_llm_provider(
    payload: LlmProviderCreate,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.types.json import Jsonb

    from .provider_keys import decrypt_secret, encrypt_secret

    encrypted = encrypt_secret(payload.api_key, settings) if payload.api_key else None
    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True, row_factory=dict_row
    ) as conn:
        try:
            cur = await conn.execute(
                "INSERT INTO llm_providers (name, display_name, config, is_active, api_key_encrypted) "
                "VALUES (%s, %s, %s, %s, %s) "
                "RETURNING id, name, display_name, config, is_active, default_model_id",
                (
                    payload.name,
                    payload.display_name,
                    Jsonb(payload.config) if payload.config is not None else None,
                    payload.is_active,
                    encrypted,
                ),
            )
            row = await cur.fetchone()
        except Exception as exc:
            _require_unique(exc)

    invalidate_key_cache(int(row["id"]))
    return LlmProviderOut(
        id=row["id"],
        name=row["name"],
        display_name=row["display_name"],
        config=row.get("config"),
        is_active=row.get("is_active", True),
        default_model_id=row.get("default_model_id"),
        api_key_masked=mask_secret(
            decrypt_secret(encrypted, settings) if encrypted else None
        ),
    )


@app.put("/admin/llm/providers/{provider_id}", response_model=LlmProviderOut, tags=["Admin LLM"])
async def update_llm_provider(
    provider_id: int,
    payload: LlmProviderUpdate,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.types.json import Jsonb

    from .provider_keys import decrypt_secret, encrypt_secret

    updates = payload.model_dump(exclude_none=True)
    api_key = updates.pop("api_key", None)
    if not updates and api_key is None:
        raise HTTPException(status_code=422, detail="No fields to update")

    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True, row_factory=dict_row
    ) as conn:
        if updates:
            set_clauses = ", ".join(f"{k} = %({k})s" for k in updates)
            if "config" in updates:
                updates["config"] = Jsonb(updates["config"])
            updates["id"] = provider_id
            try:
                await conn.execute(
                    f"UPDATE llm_providers SET {set_clauses} WHERE id = %(id)s",
                    updates,
                )
            except Exception as exc:
                _require_unique(exc)

        if api_key is not None:
            if api_key == "":
                await conn.execute(
                    "UPDATE llm_providers SET api_key_encrypted = NULL WHERE id = %s",
                    (provider_id,),
                )
            elif not await set_provider_key(conn, provider_id, api_key, settings):
                raise HTTPException(status_code=404, detail="Provider not found")

        cur = await conn.execute(
            "SELECT id, name, display_name, config, is_active, default_model_id, "
            "api_key_encrypted FROM llm_providers WHERE id = %s",
            (provider_id,),
        )
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Provider not found")

    invalidate_key_cache(provider_id)
    return LlmProviderOut(
        id=row["id"],
        name=row["name"],
        display_name=row["display_name"],
        config=row.get("config"),
        is_active=row.get("is_active", True),
        default_model_id=row.get("default_model_id"),
        api_key_masked=mask_secret(
            decrypt_secret(row.get("api_key_encrypted"), settings)
        ),
    )


@app.delete("/admin/llm/providers/{provider_id}", status_code=204, tags=["Admin LLM"])
async def delete_llm_provider(
    provider_id: int,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    async with await psycopg.AsyncConnection.connect(settings.db_dsn, autocommit=True) as conn:
        cur = await conn.execute(
            "DELETE FROM llm_providers WHERE id = %s RETURNING id", (provider_id,)
        )
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="Provider not found")
    invalidate_key_cache(provider_id)


@app.get("/admin/llm/models", response_model=list[LlmModelOut], tags=["Admin LLM"])
async def list_llm_models(
    provider_id: int | None = None,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(settings.db_dsn) as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            if provider_id is not None:
                await cur.execute(
                    "SELECT id, provider_id, name, family, max_input_tokens, "
                    "supports_tools, supports_vision, is_whitelisted, "
                    "cost_per_1k_in, cost_per_1k_out FROM llm_models "
                    "WHERE provider_id = %s ORDER BY id",
                    (provider_id,),
                )
            else:
                await cur.execute(
                    "SELECT id, provider_id, name, family, max_input_tokens, "
                    "supports_tools, supports_vision, is_whitelisted, "
                    "cost_per_1k_in, cost_per_1k_out FROM llm_models ORDER BY id"
                )
            rows = await cur.fetchall()
    return [LlmModelOut(**row) for row in rows]


@app.post("/admin/llm/models", response_model=LlmModelOut, status_code=201, tags=["Admin LLM"])
async def create_llm_model(
    payload: LlmModelCreate,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True, row_factory=dict_row
    ) as conn:
        try:
            cur = await conn.execute(
                "INSERT INTO llm_models (provider_id, name, family, max_input_tokens, "
                "supports_tools, supports_vision, is_whitelisted, cost_per_1k_in, cost_per_1k_out) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "RETURNING id, provider_id, name, family, max_input_tokens, "
                "supports_tools, supports_vision, is_whitelisted, cost_per_1k_in, cost_per_1k_out",
                (
                    payload.provider_id,
                    payload.name,
                    payload.family,
                    payload.max_input_tokens,
                    payload.supports_tools,
                    payload.supports_vision,
                    payload.is_whitelisted,
                    payload.cost_per_1k_in,
                    payload.cost_per_1k_out,
                ),
            )
            row = await cur.fetchone()
        except Exception as exc:
            if getattr(exc, "sqlstate", None) == "23503":  # foreign_key_violation
                raise HTTPException(status_code=404, detail="Provider not found")
            _require_unique(exc)
    return LlmModelOut(**row)


@app.delete("/admin/llm/models/{model_id}", status_code=204, tags=["Admin LLM"])
async def delete_llm_model(
    model_id: int,
    _token: str = Depends(verify_agent_token),
    settings: Settings = Depends(get_settings),
):
    async with await psycopg.AsyncConnection.connect(settings.db_dsn, autocommit=True) as conn:
        cur = await conn.execute(
            "DELETE FROM llm_models WHERE id = %s RETURNING id", (model_id,)
        )
        if await cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="Model not found")
