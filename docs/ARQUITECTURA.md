# Arquitectura — Agent Kit (agente IA autónomo)

> Repo: `/c/chat-bot` · Estado: **Fase 4a + 4b implementadas**: base de datos propia,
> API keys propias y contrato OpenAPI v1. El host ya no es dependencia de datos
> (sigue pendiente Fase 4c y la integración con los anfitriones) — ver
> [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) y [`TAREAS-REFACTOR.md`](./TAREAS-REFACTOR.md).

## 1. Descripción

Microservicio **Agent Kit** de agente conversacional de IA (FastAPI + Gemini/Anthropic/
OpenAI/Cohere/Ollama) con memoria vectorial (`pgvector`, `vector(768)` + HNSW) y soporte
multi-tenant (`tenant_id`). Gestiona conversaciones de WhatsApp para negocios de
servicios (turnos) y retail (catálogo, carrito, pedidos), ejecutando *function
calling* contra el **adaptador de tools** del backend anfitrión.

Extraído del monolito `chatbot-whashat` (Laravel) preservando historial git
(31 commits). Objetivo cumplido en su primera etapa: microservicio autónomo
*Plug-and-Play* reutilizable por cualquier backend.

**Stack:** Python 3.12 · FastAPI · Uvicorn · httpx · psycopg (async) · pydantic-settings ·
PostgreSQL 17 + pgvector · Docker.

## 2. Estructura de carpetas

```
/c/chat-bot
├── app/
│   ├── main.py           # /chat /embed /config /admin/llm/* /health /metrics
│   ├── agent.py          # Motor conversacional (prompt, routing, FAQ RAG, shortcuts)
│   ├── tools.py          # Function calling: dispatch + 13 tools (HTTP al adaptador)
│   ├── providers/        # Multi-provider LLM (base, factory, gemini, anthropic, openai, cohere, ollama)
│   ├── embeddings.py     # Embeddings (vector 768)
│   ├── memory.py         # Memoria conversacional (message_embeddings)
│   ├── provider_keys.py  # 🔑 Cifrado/resolución de API keys en la BD propia (agent:v1:)
│   ├── llm_crypto.py     # Descifrado de claves legadas del anfitrión (migración)
│   ├── security.py       # verify_agent_token (Bearer / AGENT_API_TOKEN)
│   ├── deps.py           # Settings, pool PG, http_client del adaptador
│   ├── config.py         # Settings (pydantic-settings) — AGENT_DB_DSN, AGENT_TOOL_BASE_URL
│   ├── health.py         # /health: agent_token, postgres, pgvector, llm
│   ├── migrations/       # Esquema propio (SQL versionado)
│   ├── migrate.py        # Runner idempotente (schema_migrations)
│   ├── calendar_client.py, net_ipv6.py
│   └── ...
├── tests/                # pytest
├── docs/                 # Documentación + contratos OpenAPI (docs/api/)
├── Dockerfile · docker-entrypoint.sh · docker-compose.yml · requirements.txt
└── .env.example · README.md · .gitignore
```

## 3. Diagrama de arquitectura (estado actual: autónomo)

```mermaid
flowchart LR
    subgraph STACK[Stack autónomo agent-kit-net]
        AG[agent-kit<br/>FastAPI :8000] --> PG[(agent-kit-db<br/>postgres 17 + pgvector)]
        AG -.-> |migraciones en el arranque| PG
    end
    W[WhatsApp] --> BOT[Backend anfitrión<br/>chatbot-whashat · web-aceite]
    BOT -->|POST /chat · Bearer| AG
    AG -->|AGENT_TOOL_BASE_URL · Bearer| BOT
    AG -->|API| LLM[Proveedores LLM]
```

**Sin dependencias de datos del host:** el contexto del tenant (`timezone`,
`business_model`, `slug`, conteo de catálogo) viaja en el request y las API keys
viven cifradas en `agent-kit-db`.

**Arquitectura objetivo (fases restantes):** ver
[`PLAN-DESACOPLE.md` §3](./PLAN-DESACOPLE.md#3-arquitectura-objetivo).

## 4. Diagrama de secuencia (flujo principal `/chat`)

```mermaid
sequenceDiagram
    participant L as Backend (host)
    participant A as Agent Kit
    participant P as agent-kit-db (propia)
    participant T as Adaptador de tools
    participant G as LLM

    L->>A: POST /chat (Bearer, tenant_id, TenantContext)
    A->>P: JOIN ai_agent_configs + llm_models + llm_providers (BD propia)
    A->>P: resolve_provider_key → descifra API key (agent:v1:)
    A->>P: FAQ RAG (faq_embeddings, similitud coseno)
    alt FAQ sim >= 0.85
        A-->>L: respuesta directa (sin_LLM)
    else
        A->>G: prompt + tools
        G-->>A: tool_call
        A->>T: /tenants/{id}/… (availability, appointments, cart, orders…)
        T-->>A: 200 / problem+json
        A->>P: persistir turno (message_embeddings)
        A-->>L: ChatResponse
    end
```

## 5. Dependencias clave

- **Runtime:** FastAPI, Uvicorn, httpx (async), psycopg[binary] async, pydantic.
- **Datos:** PostgreSQL 17 + extensión `vector` (pgvector) — **BD propia**.
- **Externos:** Google Gemini (LLM + embeddings), y opcionalmente Anthropic, OpenAI,
  Cohere, Ollama (claves registradas en `/admin/llm/providers`).
- **Anfitrión (solo HTTP, ya no datos):** `AGENT_TOOL_BASE_URL` (tools, `Bearer`).
  `DB_DSN` y `GET /internal/provider-key/{id}` **retirados** del código. Guía para
  implementar el adaptador: [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md).

## 6. Decisiones técnicas (ADR)

- **ADR-A · Extracción as-is con historial:** preservar los 31 commits que tocaron el
  agente evita perder trazabilidad; el desacople se hace en commits posteriores.
- **ADR-B · Multi-tenant por columna `tenant_id`:** consistente con el ecosistema; se
  habilita RLS para una futura separación física (ver Decisión Abierta §8 del plan).
- **ADR-C · `vector(768)` + HNSW se preservan:** cambiar dimensión o índice invalidaría
  los embeddings existentes; se mantiene el contrato semántico.
- **ADR-D · Contrato por rol, no por framework:** las tools se fijan en
  `openapi-agent-tools.yaml` con rutas por recurso/rol (`/tenants/{tenant_id}/…`) y
  base configurable (`AGENT_TOOL_BASE_URL`); el host implementa ese mismo shape en su
  adaptador. Es la forma que el agente ya llama **y** que Laravel ya expone, así que
  ni el agente ni el anfitrión reescriben semántica.
- **ADR-E · Errores RFC 7807 con `code` de dominio:** preserva `booking-conflict`,
  `duplicate-reference`, etc., sin acoplar el texto al host.
- **ADR-F · `Authorization: Bearer` (RFC 6750):** los proxies modernos enmascaran la
  cabecera en logs y es el estándar de industria; `X-Agent-Token` queda deprecado.
- **ADR-G · Una BD central del agente, multi-tenant por `tenant_id`** (*silo-ready,
  pool-deployed*): evita la explosión de pools y no cambia el modelo de aislamiento.
  Sin FK hacia el host: `tenant_id` es lógico, lo que permite *split* futuro sin
  rediseño (RLS como palanca).
- **ADR-H · Keys propias cifradas (`agent:v1:` + Fernet):** `AGENT_ENCRYPTION_KEY`
  cifra en reposo; el secreto nunca sale por API (solo `api_key_masked`), ni por logs.

## 7. Cómo ejecutarlo

```bash
# Stack autónomo (agente + SU PostgreSQL 17 con pgvector)
docker compose -f /c/chat-bot/docker-compose.yml up -d --build

# Reiniciar (uvicorn corre sin --reload; las migraciones corren de nuevo por ser idempotentes)
docker compose -f /c/chat-bot/docker-compose.yml restart

# Tests (742 passed)
docker compose -f /c/chat-bot/docker-compose.yml exec -T agent pytest -q

# Health (postgres/pgvector/llm son los del AGENTE, no del host)
curl -s http://127.0.0.1:8001/health | jq

# Logs con persistencia rotativa
docker compose -f /c/chat-bot/docker-compose.yml logs -f agent
```

> Requiere `.env` con `AGENT_API_TOKEN` y `AGENT_ENCRYPTION_KEY` (ver `.env.example`).
> `.env` **no** se versiona (`.gitignore` activo).
> La BD queda solo en loopback del host (`127.0.0.1:5439`).
