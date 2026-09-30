from __future__ import annotations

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
from .key_resolver import KeyResolver
from .memory import insert_message, retrieve_top_k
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
    title="chatbot-whashat Agent API",
    description=(
        "Agente IA para chatbot WhatsApp multi-rubro. "
        "Gemini 2.0 Flash + Function Calling + pgvector."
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


class ChatRequest(BaseModel):
    tenant_id: str = Field(max_length=50)
    customer_id: str | None = None
    customer_phone: str | None = None
    message: str = Field(max_length=4000)
    conversation_id: str | None = None
    context: list[ChatContextItem] = []
    reminder_pending: bool = False
    reminder_appointment_id: str | None = None
    business_model: str | None = Field(
        default=None,
        max_length=20,
        description=(
            "Modelo de negocio del tenant ('services' | 'retail' | 'hybrid'). "
            "El agente filtra sus tools según este valor. Si se omite, se lee "
            "de la columna tenants.business_model (fallback 'services')."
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
    return {"status": "ok", "message": "chatbot-whashat agent v1.0.0", "docs": "/docs"}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health", response_model=HealthStatus, tags=["Health"])
async def health(settings: Settings = Depends(get_settings)):
    return await check_health(settings)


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
            config = dict(config_row) if config_row else {}

            # Timezone del negocio (tenant) para que el agente convierta horas
            # locales (ej: "5:00 pm") a UTC al elegir slots.
            tz_cur = await conn.execute(
                """
                SELECT config->'business_profile'->>'timezone' AS tz,
                       business_model AS business_model,
                       slug AS slug
                FROM tenants WHERE id = %s
                """,
                (request.tenant_id,),
            )
            tz_row = await tz_cur.fetchone()
            config["tenant_timezone"] = (tz_row or {}).get("tz") or "UTC"

            # Fresh Start: resultado de negocio del tenant (services/retail/hybrid).
            # Autoridad 1: business_model que envía Laravel (AgentClient, ya
            # resuelto desde tenants.business_model). Autoridad 2: BD. Fallback
            # 'services' (defensivo, la migración default).
            config["business_model"] = (
                (request.business_model or "").strip()
                or ((tz_row or {}).get("business_model") or "")
                or "services"
            )

            # Catálogo grande: URL pública de la vitrina web + conteo de
            # productos activos para decidir si el catálogo supera el umbral.
            slug = (tz_row or {}).get("slug")
            if slug:
                config["catalog_landing_url"] = _get_tenant_landing_url(
                    settings.central_domain, slug
                )
            config["catalog_large_threshold"] = settings.catalog_large_threshold

            try:
                cnt_cur = await conn.execute(
                    "SELECT count(*) AS n FROM products "
                    "WHERE tenant_id = %s AND is_active = true",
                    (request.tenant_id,),
                )
                cnt_row = await cnt_cur.fetchone()
                config["active_products_count"] = int(
                    (cnt_row or {}).get("n") or 0
                )
            except Exception:
                logger.warning("Failed to count active products")
                config["active_products_count"] = 0

            # Phase 4 (Multi-Provider LLM ADR-09): resolver provider/model/key
            # desde el JOIN. El provider_name/model_name del JOIN son la fuente
            # de verdad cuando hay llm_model_id (evita mismatches como
            # provider_name="ollama" + model="claude-3-5-haiku").
            provider_id = config.get("llm_provider_id")
            if provider_id is not None:
                config["provider_name"] = config.get("provider_name_join") or "gemini"
                config["model_name"] = config.get("llm_model_name") or config.get("model_name") or "gemini-3.6-flash"
                # psycopg devuelve las columnas JSONB como str: decodificar a dict.
                from .agent import _normalize_provider_config
                config["provider_config"] = _normalize_provider_config(
                    config.get("provider_config_join") or config.get("provider_config") or {}
                )
                # Resolver API key via endpoint interno Laravel (cacheado 5 min).
                resolver = KeyResolver(settings.laravel_api_url, settings.agent_api_token)
                key_info = await resolver.resolve(provider_id, http_client)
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
            "SELECT tenant_id, agent_name, tone, model_name, "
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
    if x_source != "laravel-admin":
        raise HTTPException(status_code=403, detail="X-Source: laravel-admin header required")

    updates = update.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=422, detail="No fields to update")

    set_clauses = ", ".join(f"{k} = %({k})s" for k in updates)
    updates["tenant_id"] = tenant_id

    async with await psycopg.AsyncConnection.connect(
        settings.db_dsn, autocommit=True
    ) as conn:
        await conn.execute(
            f"UPDATE ai_agent_configs SET {set_clauses} WHERE tenant_id = %(tenant_id)s",
            updates,
        )

        cur = await conn.execute(
            "SELECT tenant_id, agent_name, tone, model_name, "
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
