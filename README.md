# Agent Kit

**Microservicio autónomo de agente conversacional de IA.** Multi-provider LLM +
Function Calling + memoria vectorial (`pgvector`), pensado como producto
*plug-and-play*: cualquier backend puede consumirlo sin importar su lenguaje ni
su framework.

- **Bases de datos propias** (PostgreSQL 17 + `pgvector`, *database-per-service*),
  multi-tenant por columna `tenant_id` (*silo-ready, pool-deployed*).
- **Contrato HTTP agnóstico** en OpenAPI: [`docs/api/openapi-agent-tools.yaml`](docs/api/openapi-agent-tools.yaml)
  (lo que el agente llama) y [`docs/api/openapi-agent.yaml`](docs/api/openapi-agent.yaml)
  (lo que el agente expone).
- **API keys de proveedores propias y cifradas en reposo** (`agent:v1:` + Fernet).
- **Stack desplegable con un solo comando** (Docker Compose autocontenido).

---

## Quickstart

```bash
cp .env.example .env            # completar AGENT_API_TOKEN y AGENT_ENCRYPTION_KEY
docker compose up -d --build
curl -s http://127.0.0.1:8001/health | jq
```

La base se crea y se migra sola en el arranque (`docker-entrypoint.sh` →
`python -m app.migrate`). Nada más: no hay red externa, no hay BD de terceros.

Generar secretos:

```bash
echo "AGENT_API_TOKEN=$(openssl rand -hex 32)"
python -c "import base64,os;print('AGENT_ENCRYPTION_KEY='+base64.urlsafe_b64encode(os.urandom(32)).decode())"
```

### Registro de proveedores (una sola vez)

```bash
TOKEN=$(grep '^AGENT_API_TOKEN=' .env | cut -d= -f2-)

# 1) proveedor + API key (se cifra en reposo; nunca se devuelve)
curl -s -X POST http://127.0.0.1:8001/admin/llm/providers \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"gemini","display_name":"Google Gemini","api_key":"AIza..."}'

# 2) modelo
curl -s -X POST http://127.0.0.1:8001/admin/llm/models \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"provider_id":1,"name":"gemini-3.6-flash","family":"gemini"}'

# 3) configuración del agente para un tenant (alta implícita)
curl -s -X PUT http://127.0.0.1:8001/config/mi-tenant \
  -H "Authorization: Bearer $TOKEN" -H 'X-Source: agent-kit-admin' \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"Valeria","llm_model_id":1}'
```

### Conversación

```bash
curl -s -X POST http://127.0.0.1:8001/chat \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
    "tenant_id": "mi-tenant",
    "message": "Hola, ¿cómo agendo una cita?",
    "tenant": {
      "timezone": "America/Bogota",
      "business_model": "services",
      "slug": "mi-tenant",
      "active_products_count": 0
    }
  }'
```

> El bloque `tenant` es el **contexto que provee el anfitrión**: el Agent Kit no
> lee ninguna base ajena, así que el dueño de `timezone`/`business_model`/catálogo
> es quien hace la petición.

---

## Variables de entorno

| Variable | Descripción | Default |
|----------|-------------|---------|
| `AGENT_API_TOKEN` | Token `Authorization: Bearer` (RFC 6750) del agente | — |
| `AGENT_DB_DSN` | DSN de la BD **propia** del Agent Kit | `postgresql://agentkit:agentkit@db:5432/agentkit` |
| `AGENT_ENCRYPTION_KEY` | Clave Fernet para cifrar API keys en reposo | — |
| `AGENT_TOOL_BASE_URL` | URL base del adaptador de tools del anfitrión | `http://localhost:8080/api/v1` |
| `AGENT_HTTP_PORT` / `AGENT_DB_PORT` | Puertos publicados por Compose | `8001` / `5439` |
| `GEMINI_API_KEY` | Fallback legado; lo recomendado es registrar las claves en `/admin/llm/providers` | — |
| `GEMINI_MODEL` / `GEMINI_EMBEDDING_MODEL` | Modelo por defecto y de embeddings | `gemini-3.6-flash` / `gemini-embedding-2` |
| `CENTRAL_DOMAIN` | Dominio para derivar la vitrina de un tenant | `localhost:8082` |

Compatibilidad: `DB_DSN` y `LARAVEL_API_URL` se aceptan como alias heredados.
`X-Agent-Token` está **deprecado** en favor de `Authorization: Bearer`.

---

## Superficie de API

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` · `/health` | Banner y salud (`agent_token`, `postgres`, `pgvector`, `llm`) |
| POST | `/chat` | Turno conversacional (tools + memoria + RAG de FAQ) |
| POST | `/embed` | Vectoriza un texto (`vector(768)`) |
| GET/PUT | `/config/{tenant_id}` | Configuración del agente por tenant (`PUT` requiere `X-Source`) |
| GET/POST | `/admin/llm/providers` | Proveedores LLM (la key es *write-only*; solo sale `api_key_masked`) |
| PUT/DELETE | `/admin/llm/providers/{id}` | Actualiza/borra proveedor y su key |
| GET/POST | `/admin/llm/models` | Modelos del registro propio |
| DELETE | `/admin/llm/models/{id}` | Borra modelo |
| GET | `/metrics/token-savings` | Ahorro de tokens por atajos deterministas |

Docs interactivas: `http://127.0.0.1:8001/docs`.

---

## Inspeccionar la base de datos

La BD propia se inspecciona de tres formas, sin instalar nada en el host:

**1. GUI web (pgweb) — recomendada.** Perfil opcional de Compose:

```bash
docker compose --profile tools up -d pgweb   # luego abre http://127.0.0.1:8081
```

Sirve la GUI en **loopback** (`127.0.0.1:8081`), ya conectada a la BD del agente
(sin login). Detenerla: `docker compose --profile tools stop pgweb`.

**2. CLI (`psql` en el contenedor):**

```bash
./db-shell.sh                     # sesión interactiva
./db-shell.sh --tables            # listar tablas
./db-shell.sh --counts            # filas por tabla
./db-shell.sh -c "SELECT * FROM llm_providers;"
./db-shell.sh --dump > dump.sql   # pg_dump completo
```

**3. Cliente externo (DBeaver, psql, etc.):** conecta a
`127.0.0.1:5439`, base/usuario/password `agentkit` (solo loopback del host).

---

## Arquitectura

```
┌──────────────────────────── agent-kit-net ────────────────────────────┐
│  agent-kit (FastAPI :8000)                 agent-kit-db (pg17)        │
│  ├─ /chat, /embed, /config, /admin/llm     ├─ ai_agent_configs        │
│  ├─ tools  ────────► AGENT_TOOL_BASE_URL   ├─ llm_providers (keys 🔒) │
│  └─ key store 🔑  ──► llm_providers        ├─ llm_models              │
│                                            ├─ message_embeddings      │
│                                            └─ faq_entries/embeddings  │
└────────────────────────────────────────────────────────────────────────┘
                 ▲                          (vector(768) + HNSW)
                 │ Bearer
        cualquier backend anfitrión
   (chatbot-whashat · web-aceite · el que venga)
```

El anfitrión expone el **adaptador de tools** definido en
`docs/api/openapi-agent-tools.yaml`; el agente lo consume con `Bearer` y timeouts
configurables. Si el anfitrión cae, el agente degrada *fail-open* (KB, caches,
saludos deterministas) en vez de romper el turno.

---

## Tests

```bash
docker compose exec -T agent pytest -q     # 743 passed
```

Los tests son la barrera de regresión del desacople: entre ellos están
`test_tenant_isolation.py` (el agente jamás consulta tablas ajenas),
`test_provider_keys.py` y `test_admin_llm.py` (los secretos nunca salen en claro).

---

## Estado del producto

| Bloque | Estado |
|--------|--------|
| Fase 4a · base de datos propia | ✅ |
| Fase 4b · API keys propias cifradas | ✅ |
| Contrato OpenAPI v1 (cierre de drift) | ✅ |
| Stack portable autónomo (Compose) | ✅ |
| Fase 4c · caches → Redis, backfill, lint en CI | ⬜ |
| Fase 2 · `chatbot-whashat` consume el agente | ⬜ *(no tocado a propósito)* |
| Fase 3 · `web-aceite` como segundo anfitrión | ⬜ |

Detalle y criterios de aceptación en [`docs/TAREAS-REFACTOR.md`](docs/TAREAS-REFACTOR.md)
y [`docs/PLAN-DESACOPLE.md`](docs/PLAN-DESACOPLE.md).
