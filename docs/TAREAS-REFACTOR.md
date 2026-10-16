# Tareas de refactorización — Agent Kit (ejecución por bloques verificables)

> Regla de oro aplicada a cada bloque: **tests verdes + E2E por HTTP verificado**
> antes de dar por cerrado. Nada se mergea a `master` sin esa doble evidencia.
> Fuentes de verdad: [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) (decisiones),
> [`ARQUITECTURA.md`](./ARQUITECTURA.md) (estado del código),
> [`api/openapi-agent-tools.yaml`](./api/openapi-agent-tools.yaml) + [`api/openapi-agent.yaml`](./api/openapi-agent.yaml) (contratos).

## Estado global

| Bloque | Contenido | Estado | Evidencia |
|--------|-----------|--------|-----------|
| B0 — Identidad y repositorio | Nombre "Agent Kit", `.gitignore`, env vars `AGENT_*` | ✅ | ver abajo |
| B1 — Fase 4a: BD propia | `agent-kit-db`, migraciones, corte de lecturas al host | ✅ | `/health` ok, 742 tests |
| B2 — Fase 4b: keys propias | cifrado en reposo + CRUD `/admin/llm/*` | ✅ | E2E HTTP, `agent:v1:` en BD |
| B3 — Contrato OpenAPI v1 | cierra el drift (N1) de las 8 rutas ocultas | 🔄 | en revisión |
| B4 — Docs y portable | README, docs, compose autónomo | ✅ | este commit |
| B5 — Fase 4c: limpieza | caches→Redis, backfill, schemathesis, fallback legacy | ⬜ | planificado |
| B6 — Fase 2: re-cablear bot | consume el agente externo (no tocado todavía) | ⬜ | planificado |
| B7 — Fase 3: `web-aceite` | adaptador de tools + webhook | ⬜ | planificado |

---

## B0 — Identidad del servicio y saneamiento del repo ✅

**Objetivo:** el microservicio se llama formalmente **Agent Kit** en todas partes y el
repo deja de tener secretos versionables.

| Cambio | Archivos |
|--------|----------|
| `.gitignore` nuevo (`.env`, `logs/`, `__pycache__/`, `.venv/`, `*.pyc`) | `.gitignore` |
| Título/descripción de la API → "Agent Kit API" | `app/main.py` |
| `docker-compose.yml`: `name: agent-kit`, contenedores `agent-kit` / `agent-kit-db` | `docker-compose.yml` |
| Variables de entorno con prefijo `AGENT_` (+ alias legacy `DB_DSN`, `LARAVEL_API_URL`) | `app/config.py`, `.env.example`, `.env` |
| `laravel_api_url` → `tool_base_url` (el agente habla un *tool adapter*, no "Laravel") | `app/config.py`, `app/deps.py`, `app/health.py`, `app/main.py`, tests |
| Renombre de campo `laravel_api_url` en toda la suite | `tests/*.py` (6 archivos) |

**DoD:** `python -m py_compile` ok, `pytest -q` verde, `.env` fuera de git.

## B1 — Fase 4a: base de datos propia (database-per-service) ✅

**Objetivo:** el agente es dueño de su PostgreSQL 17 + `pgvector` y **no lee ninguna BD ajena**.

| Cambio | Archivos |
|--------|----------|
| Stack autónomo: `db` (pgvector/pgvector:pg17) + `agent`, sin red externa, puerto solo en loopback (`127.0.0.1:5439`) | `docker-compose.yml` |
| Esquema propio: `ai_agent_configs`, `llm_providers`, `llm_models`, `message_embeddings`, `faq_entries`, `faq_embeddings` — `vector(768)` + HNSW **preservados**, **sin FK a `tenants`** | `app/migrations/0001_agent_kit_init.sql` |
| Runner idempotente de migraciones (`schema_migrations`) ejecutado en cada arranque | `app/migrate.py`, `docker-entrypoint.sh`, `Dockerfile` |
| Contexto del tenant **en el request** en lugar de leer `tenants`/`products` | `app/main.py` (`TenantContext`), `app/config.py` |
| Toda consulta apunta a tablas propias (grep verificado: cero `FROM tenants` / `FROM products`) | `app/main.py`, `app/agent.py`, `app/memory.py` |
| `GET/PUT /config/{tenant_id}`: alta implícita de la config del agente (no depende de una fila del anfitrión) + `llm_model_id` | `app/main.py` |
| `health` mide la **BD propia** (`postgres`, `pgvector`, `llm`, `agent_token`); fuera `provider_id=1` hardcodeado | `app/health.py` |

**Tests nuevos:** `tests/test_tenant_isolation.py` (aislamiento de SQL, contexto del
tenant, alto/no-alta de config, esquema estático).

**E2E:** `docker compose up -d --build` → migraciones aplicadas → `GET /health`
`{"status":"ok","components":{"postgres":"ok","pgvector":"ok","llm":"ok","agent_token":"ok"}}`.

## B2 — Fase 4b: API keys propias y cifrado en reposo ✅

**Objetivo:** el agente no pide claves a nadie: las guarda, cifra y sirve.

| Cambio | Archivos |
|--------|----------|
| Cifrado propio `agent:v1:<Fernet>` con `AGENT_ENCRYPTION_KEY`; compatibilidad con claves legadas del anfitrión para la migración; máscara de 4 últimos caracteres | `app/provider_keys.py` |
| Resolución de key desde `llm_providers` de su BD (cache TTL 300 s, fail-open) | `app/provider_keys.py`, `app/main.py` |
| CRUD admin: `GET/POST /admin/llm/providers`, `PUT/DELETE /admin/llm/providers/{id}`, `GET/POST /admin/llm/models`, `DELETE /admin/llm/models/{id}` — `api_key` **write-only** | `app/main.py` |
| Retirado `app/key_resolver.py` y toda llamada a `GET /internal/provider-key/{id}` | eliminado |
| El helper antes huérfano `llm_crypto.py` queda como descifrador de claves legadas | `app/llm_crypto.py` |

**Tests nuevos:** `tests/test_provider_keys.py` (roundtrip, fail-open, máscara),
`tests/test_admin_llm.py` (401 sin token, cifrado antes de persistir, sin secreto en
respuesta, 404 por FK).

**E2E HTTP:** `POST /admin/llm/providers` con key → en BD queda
`agent:v1:gAAAA…` (nunca el secreto); `GET` devuelve `••••E4PQ`; sin token → 401;
`PUT /config/e2e-demo` da de alta el tenant → `POST /chat` responde **usando la key
descifrada desde la BD del agente** (sin HTTP al anfitrión).

## B3 — Contrato OpenAPI v1 (cierre del drift N1) 🔄

| Entregable | Archivo |
|------------|---------|
| Contrato de tools (rutas que llama el agente): services, staff, availability, appointments, customer appointments, **catalog/search, orders, orders/{n}, orders/{n}/cancel, customers/me/orders, cart, payments/confirm, payment-methods**, agent-config | `docs/api/openapi-agent-tools.yaml` |
| Contrato de la API pública del Agent Kit (`/chat`, `/embed`, `/config`, `/admin/llm/*`, `/metrics`) | `docs/api/openapi-agent.yaml` |
| Guía: versionado, `Bearer` (RFC 6750), `problem+json` con `code` estable, `Idempotency-Key` | `docs/api/OPENAPI-README.md` |

## B4 — Paquete portable y documentación ✅

- `README.md` (raíz): qué es, quickstart, variables, superficie de API, seguridad.
- `docs/PLAN-DESACOPLE.md`: decisiones validadas (§10) y estado por fase.
- `docs/ARQUITECTURA.md`, `docs/CASOS-USO.md`: arquitectura objetivo y flujos.
- `docker-compose.yml` autocontenido (sin red ni BD de terceros) + `.env.example`.

## B5 — Fase 4c: limpieza (pendiente)

1. Caches en memoria → Redis (`memory.py`, `tools.py`): habilita réplicas horizontales (**N4**).
2. Script de **backfill** host → agente (§4.3) + ventana de doble escritura.
   *Nota de topología:* el Postgres del bot corre *loopback* dentro de `chatbot-app`;
   el volcado sale por `docker exec chatbot-app pg_dump | docker exec -i agent-kit-db psql`.
3. Retirar el fallback legacy `settings.gemini_api_key` cuando todo vaya por `/admin/llm`.
4. `schemathesis`/`redocly lint` en CI sobre ambos `openapi-*.yaml` (anti-drift).
5. Reintentos con backoff+jitter y circuit breaker por (host, tenant) en `tools.py`.

## B6/B7 — Integraciones (NO ejecutar todavía, por decisión)

- **Fase 2:** `chatbot-whashat` pasa a consumir el agente externo (feature flag + rollback
  a `pre-split-agente`). DoD: pytest del agente **y** Laravel 449 **y** E2E WhatsApp.
- **Fase 3:** `web-aceite` implementa el adaptador conforme al contrato v1. DoD: conversación
  end-to-end **sin tocar código del agente** (esa es la prueba real del desacople).

---

## Comandos de verificación

```bash
# Stack autónomo
docker compose -f docker-compose.yml up -d --build
curl -s http://127.0.0.1:8001/health | jq

# Tests (en el contenedor, siempre verdes antes de cerrar)
docker compose -f docker-compose.yml exec -T agent pytest -q

# E2E con token (AGENT_API_TOKEN de .env)
curl -s http://127.0.0.1:8001/admin/llm/providers -H "Authorization: Bearer $AGENT_API_TOKEN"
curl -s -X POST http://127.0.0.1:8001/chat -H "Authorization: Bearer $AGENT_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id":"e2e-demo","message":"hola","tenant":{"timezone":"America/Bogota","business_model":"services"}}'
```
