# Plan de Desacople — Agente IA como microservicio autónomo ("Agent Kit")

> **Estado:** PROPUESTA PARA VALIDACIÓN (no se ha modificado código).
> **Fecha:** 2026-10-16
> **Alcance:** convertir el agente extraído en `/c/chat-bot` en un microservicio
> *Plug-and-Play*, agnóstico del anfitrión (lenguaje/framework) y con su propio
> almacenamiento (database-per-service).

---

## 1. Resumen ejecutivo

El agente ya está **físicamente** separado (repo propio + 31 commits de historial),
pero sigue **lógicamente acoplado** al Laravel de `chatbot-whashat` por tres vías:

1. **Base de datos compartida** (`DB_DSN` → Postgres del host): lee y escribe tablas
   que no son suyas (`faq_entries`, `ai_agent_configs`, `llm_providers`, `tenants`,
   `products`).
2. **HTTP al host monolítico** (`LARAVEL_API_URL`): 13 rutas `/tenants/{id}/…` +
   `/internal/provider-key/{id}` + `/tenants/{id}/payment-methods`.
3. **Token de autenticación y convenciones compartidas** (`AGENT_API_TOKEN`,
   `tenant_id`, `business_model`, códigos de error de dominio).

El desacople real no es "mover la carpeta": es **invertir la dependencia**. El agente
deja de conocer al host y pasa a exponer/consumir **contratos versionados**; cada host
implementa un **adaptador**. Este plan estructura esa inversión en 5 fases con
criterios de aceptación verificables (tests + E2E HTTP), respetando las reglas del
usuario: nada se cierra sin pruebas verdes.

---

## 2. Inventario de acoplamientos (auditado sobre el código)

Hallazgos verificados en `/c/chat-bot` (no son supuestos del traspaso; hay evidencia
`archivo:línea`). Se listan los 4 del traspaso **más 4 nuevos** detectados en la
lectura.

| # | Acoplamiento | Evidencia | Impacto |
|---|--------------|-----------|---------|
| **C1** | Postgres del host como almacén propio (`DB_DSN`) | `app/config.py:20`, `app/deps.py:28`, `app/main.py:307/524/565`, `app/health.py:19` | Bloqueante para database-per-service |
| **C2** | 13 tools son rutas `/tenants/{id}/…` del Laravel | `app/tools.py` (`_dispatch`, L1095-1147) | El agente asume host monolítico |
| **C3** | KB de FAQs leída **directo** de `faq_entries` + `faq_embeddings` | `app/agent.py:4205,4228` | Datos del tenant leídos sin contrato |
| **C4** | Config del tenant leída de `ai_agent_configs` + JOIN `llm_models`/`llm_providers` | `app/main.py:319-345` | Config de IA vive en el host |
| **C5** | Datos de negocio leídos de `tenants` y `products` | `app/main.py:336,364` | Acoplamiento de esquema ajeno |
| **C6** | API keys de LLM vía `GET /internal/provider-key/{id}` | `app/key_resolver.py:51`, `app/health.py:42`, `app/main.py:390` | Endpoint interno no documentado |
| **C7** | Ruta fuera del dispatch de tools: `GET /tenants/{id}/payment-methods` | `app/agent.py:4150` | Acoplamiento oculto (no está en `tools.py`) |
| **C8** | Auth con token **compartido** | `app/deps.py:35` (Bearer), `app/security.py` | Un token para dos roles; rotación acoplada |
| **N1** | **Drift de contrato**: `openapi-laravel-tools.yaml` documenta 12 endpoints, pero el agente llama a 6 rutas que **no** están en la spec (`catalog/search`, `orders`, `orders/{n}`, `orders/{n}/cancel`, `cart`, `payments/confirm`, `payment-methods`, `internal/provider-key`) | `grep` sobre ambos | El "contrato es fuente de verdad" hoy **no se cumple** |
| **N2** | **Inconsistencia de header**: docs dicen `X-Agent-Token`, el código usa `Authorization: Bearer` | `docs/RESUMEN-TECNICO-ESTADO.md:30` vs `app/deps.py:35` | Ambigüedad de contrato entre hosts |
| **N3** | `app/llm_crypto.py` (115 líneas) **sin uso** en el árbol extraído | `grep -rn` → 0 referencias | Pieza muerta; relevante para Fase 4 (keys propias) |
| **N4** | Caches de conversación **en memoria del proceso** (slots, carrito, checkout, catálogo) | `app/tools.py:505-1045` | Con >1 réplica (K8s) se rompe el estado; hoy funciona solo por ser 1 contenedor |

> **Consecuencia de N4:** "K8s-ready" (Pilar 3) exige o bien *sticky sessions*, o mover
> esas caches a almacén compartido (Redis) o a la BD del agente. Se decide en Fase 4.

---

## 3. Arquitectura objetivo

### 3.1 Diagrama de componentes

```mermaid
flowchart LR
    subgraph Host[Anfitrión: cualquier backend]
        H[API del negocio]
        AD[Adaptador Agent-Tools<br/>implementa el contrato]
        H --- AD
    end

    subgraph Agent[Microservicio Agent Kit]
        API[FastAPI<br/>/chat /embed /health]
        TOOLC[Tool Client<br/>contrato v1]
        LLM[LLM Router<br/>providers: gemini/anthropic/openai/...]
        EMB[Embeddings<br/>vector 768]
        CE[Circuit Breaker + Retry]
        API --> TOOLC
        API --> LLM
        API --> EMB
        TOOLC --> CE
    end

    subgraph DB[Aldea de datos del agente]
        PGV[(Postgres + pgvector<br/>memoria, config IA, KB vectors)]
    end

    LLM -->|API externa| LP[Proveedores LLM]
    TOOLC -->|HTTPS contrato v1| AD
    API --> PGV
    EMB --> PGV
```

### 3.2 Fronteras de datos (quién es dueño de qué)

| Dato | Hoy | Dueño correcto | Mecanismo |
|------|-----|----------------|-----------|
| Memoria conversacional (`message_embeddings`) | Host DB | **Agente** | `agent-db` (Fase 4a) |
| Config del agente por tenant (`ai_agent_configs`) | Host DB | **Agente** | `agent-db` (Fase 4a) |
| Proveedores/modelos LLM + API keys (`llm_providers`, `llm_models`) | Host DB | **Agente** | `agent-db` + cifrado (Fase 4b) |
| Vectores de la KB (`faq_embeddings`) | Host DB | **Agente** (los vectores) | sync desde host (Fase 4a) |
| Texto canónico de FAQs (`faq_entries`) | Host DB | **Host** (panel admin) | push al agente al cambiar |
| `tenants`, `products`, `services`, `staff`, `appointments`, `orders` | Host DB | **Host** | contrato de tools |
| Métodos de pago (`tenants.config.payment_methods`) | Host DB | **Host** | contrato de tools |

**Regla de oro del desacople:** el agente **posee todo lo vectorial y su
configuración de IA**; el host **posee las entidades de negocio**. Ninguno lee la BD
del otro.

### 3.3 Diagrama de secuencia objetivo (turno `/chat`)

```mermaid
sequenceDiagram
    participant Host as Host (Laravel/otro)
    participant Agent as Agente
    participant DB as agent-db
    participant Tools as Adaptador del host
    participant LLM as Proveedor LLM

    Host->>Agent: POST /chat (Authorization: Bearer, tenant_id)
    Agent->>DB: recuperar memoria (top-k por tenant)
    Agent->>DB: buscar KB (similitud coseno)
    alt FAQ hit alto
        Agent-->>Host: respuesta directa (sin_LLM, ahorro token)
    else flujo normal
        Agent->>LLM: prompt + contexto + tools
        LLM-->>Agent: tool_call
        Agent->>Tools: POST contrato v1 (Authorization: Bearer, Idempotency-Key)
        Tools-->>Agent: 200 / problem+json
        Agent->>DB: persistir turno (+embedding)
        Agent-->>Host: ChatResponse
    end
```

---

## 4. Pilar 1 — Aislamiento total (Bounded Context + Database-per-Service)

### 4.1 Modelo — ✅ IMPLEMENTADO (Fase 4a)
- El agente corre con **su propio Postgres 17 + pgvector** (`agent-kit-db`) en su stack.
- Esquema **multi-tenant por columna `tenant_id`** (patrón *silo-ready, pool-deployed*) y
  **`vector(768)` + índice HNSW** preservados exactamente (`app/migrations/0001_agent_kit_init.sql`).
- Migraciones propias y **idempotentes** (`app/migrate.py`, runner de `app/migrations/*.sql`
  ejecutado por `docker-entrypoint.sh` en cada arranque, controladas por `schema_migrations`).
- **Sin claves foráneas hacia el host**: `tenant_id` es lógico (string), no FK a `tenants`.
- El host mantiene **su** BD intacta; `DB_DSN` ya no apunta al host (alias legacy aceptado).

### 4.2 Aprovisionamiento de la configuración de IA — ✅ IMPLEMENTADO (Fase 4b)
Dos niveles:
1. **Bootstrap (env):** `AGENT_DB_DSN`, `AGENT_API_TOKEN`, `AGENT_ENCRYPTION_KEY`,
   `GEMINI_API_KEY` (fallback legado), `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`.
2. **Runtime (BD del agente):** por tenant → proveedor, modelo, parámetros, key
   **cifrada en reposo** (`agent:v1:<Fernet>`, `app/provider_keys.py`; el helper huérfano
   `llm_crypto.py` queda para descifrar claves legadas del anfitrión durante la migración).
   CRUD expuesto por endpoints `/admin/llm/providers` y `/admin/llm/models` del propio
   agente (los hosts, si quieren panel, consumen esa API en lugar de servirla ellos).
   El secreto **jamás** se devuelve: solo `api_key_masked`.
- **Retirado** el endpoint del anfitrión `GET /internal/provider-key/{id}` del código
  del agente (resolución 100% desde la BD propia, con cache TTL 300 s).

### 4.3 Migración de datos (sin downtime del bot) — pendiente, es Fase 2
1. Desplegar `agent-db` y migraciones del agente. ✅ hecho.
2. **Backfill** de `message_embeddings`, `ai_agent_configs`, `llm_providers`,
   `llm_models`, `faq_entries`/`faq_embeddings` (script idempotente por `tenant_id`).
   ⚠️ Requiere que la fuente sea alcanzable: hoy el Postgres del bot corre *loopback*
   dentro de `chatbot-app` (no publicado), así que el volcado sale por
   `docker exec chatbot-app pg_dump | docker exec -i agent-kit-db psql`.
3. Ventana de **doble escritura** (agente escribe en ambas) hasta validar paridad.
4. Corte de lectura al `agent-db`; retirar `DB_DSN` (verificación: health ya no
   reporta `postgres` del host).

**Criterio de salida:** `/health` verde con `agent-db`; `grep db_dsn` sin rutas al
host; pytest verde; E2E `/chat` contra `chatbot-whashat` **y** un host de prueba.

**Estado:** ✅ aislamiento verificado end-to-end: con el stack propio levantado,
migraciones aplicadas, `/health` → `status: ok` (postgres/pgvector/llm propios) y
`/chat` respondiendo con la API key resuelta desde la BD del agente.

---

## 5. Pilar 2 — Contrato agnóstico entre microservicios

### 5.1 Entregable: `docs/api/openapi-agent-tools.yaml` (v1) — ✅ EN ESTE REPO
Especifica lo que el agente **ya** llama, más el cierre del drift (**N1**: `catalog/search`,
`orders*`, `cart`, `payments/confirm`, `payment-methods`, `internal/provider-key`).
Junto a él vive `docs/api/openapi-agent.yaml` (la API pública del Agent Kit).
Ambos son la **única fuente de verdad** antes de cualquier integración futura.

- **Neutralidad de anfitrión (decisión de implementación):** el contrato fija el
  **shape** de rutas por rol, p. ej. `/tenants/{tenant_id}/availability`,
  `/tenants/{tenant_id}/catalog/search`. Es la forma **exacta que el agente ya llama**
  y que además Laravel ya expone, de modo que el anfitrión cumple el contrato sin
  reescribir nada. Un host nuevo solo implementa ese mismo shape en su
  `AGENT_TOOL_BASE_URL` (adaptador fino). Cero cambios de semántica en las tools.
  Ruta-base = `AGENT_TOOL_BASE_URL` (variable), por lo que el contrato es agnóstico
  del lenguaje/framework del anfitrión.
- **Contrato, no convención:** nombres de campos, tipos y errores fijados en la spec.
- **Auth (decidido ✅): `Authorization: Bearer` (RFC 6750)** con `AGENT_API_TOKEN`.
  Los proxies/observabilidad modernos enmascaran `Authorization` en logs, y es el
  estándar de la industria: cualquier backend futuro conecta sin fricción.
  `X-Agent-Token` queda **DEPRECADO** (se acepta por compatibilidad, no es el contrato).
  Rotación de tokens y token distinto por dirección (host→agente vs agente→host)
  se resuelven con una lista de tokens válidos en `AGENT_API_TOKEN`.
- **Errores:** `application/problem+json` (RFC 7807, ya adoptado) **preservando los
  códigos de dominio** (`booking-conflict`, `duplicate-reference`, …) en un campo
  `code` estable → el agente mantiene sus mensajes amigables.
- **Idempotencia:** `Idempotency-Key` obligatorio en `create_appointment`,
  `checkout_order`, orden y pago (evita duplicados por reintentos).
- **Validación:** `redocly lint` + **schemathesis** en CI, y un **adaptador mock**
  de referencia para desarrollo/E2E sin host real.

### 5.2 Herramienta de conformidad (opcional, alto valor)
Un *conformance test* reutilizable que cualquier host corre contra su adaptador:
"¿cumples el contrato de tools v1?". Es el mecanismo que hace realidad el
"Plug-and-Play" (Fase 3).

---

## 6. Pilar 3 — Despliegue y orquestación

### 6.1 Stack propio (Docker Compose → K8s)
```mermaid
flowchart TB
    subgraph stack[Stack del agente]
        A[agent<br/>FastAPI :8000] --> D[(agent-db<br/>postgres17+pgvector)]
        A -.-> R[(redis opcional<br/>caches compartidas)]
    end
    H1[chatbot-whashat] -->|red del host| A
    H2[web-aceite] -->|red del host| A
```
- Contenedor **stateless** (resuelve **N4**: caches → Redis o BD del agente) para poder
  escalar horizontalmente. ⚠️ **Pendiente (Fase 4c):** las caches de conversación
  (`memory.py`, `tools.py`) siguen en memoria del proceso.
- `healthcheck` real (ya existe `health.py`; el `provider_id=1` hardcodeado fue
  eliminado en Fase 4b → ahora toma el primer proveedor activo con key de la **BD propia**
  y reporta el componente `postgres/pgvector/llm/agent_token` del agente).
- Config 100% por variables con prefijo `AGENT_`: `AGENT_TOOL_BASE_URL`,
  `AGENT_API_TOKEN`, `AGENT_DB_DSN`, `AGENT_ENCRYPTION_KEY`, `AGENT_HTTP_PORT`,
  `GEMINI_*` (cierra el "cómo se conecta a la red").

### 6.2 Seguridad entre servicios
- **Opción recomendada (corto plazo):** token compartido por `Authorization: Bearer`
  (RFC 6750) + TLS en tránsito. Suficiente, simple, ya probado (`AGENT_API_TOKEN`).
  `X-Agent-Token` queda **deprecado** (ADR-F).
- **mTLS** como endurecimiento (K8s/Istio o certs montados) si el despliegue lo pide.
- Secretos: **nunca** en `.env` versionado (agregar `.gitignore` ya, ver §9).

### 6.3 Resiliencia
- Timeouts explícitos (ya hay 12–20 s).
- **Retry con backoff exponencial + jitter** solo en operaciones idempotentes
  (GET; POST con `Idempotency-Key`).
- **Circuit breaker** por (host, tenant): corta el host caído sin degradar a otros.
- **Bulkhead**: límite de concurrencia por host.
- **Degradación fail-open** ya existente (KB, caches): preservarla y testearla.

---

## 7. Plan por fases

> Cada fase: **alcance**, **entregables**, **criterio de aceptación (DoD)** y
> **rollback**. Regla transversal: rama + merge solo con tests + E2E verdes.

### Fase 0 — Asegurado ✅
- Push a `origin/master` + tag `pre-split-agente` (verificado: el tag existe).
- **Rollback disponible** para todo lo que sigue.

### Fase 1 — Extracción as-is ✅ (+ 1 pendiente)
**Hecho:** repo `/c/chat-bot` con historial de 31 commits, contenido en raíz,
entorno dev operativo (ahora **stack autónomo** `agent-kit` :8001 + `agent-kit-db` :5439).
**Cerrado en esta iteración:**
1. ✅ `.gitignore` (`__pycache__/`, `logs/`, `.env`, `.venv/`, `*.pyc`, `.env.*`).
2. ✅ Identidad: contenedores, `docker-compose.yml` (`name: agent-kit`), título FastAPI
   ("Agent Kit API"), variables `AGENT_*`, `.env.example`, README.
**Pendiente:**
3. **Remoto configurado** (repo nuevo) — hoy `git remote -v` está vacío; requiere la URL
   del remoto. Renombrado/identidad del nombre del repo al crear el remoto.
- **DoD:** repo limpio ✅, `.env` no versionado ✅, remoto con push de prueba ⬜.

### Fase 2 — Re-cablear `chatbot-whashat` al agente externo (EN RAMA)
- **Alcance:** el bot deja de arrancar su agente embebido y consume el microservicio;
  `agent-python/` del bot queda congelado (no se borra aún).
- **Entregables:** compose del bot apuntando al agente externo; variables
  `AGENT_BASE_URL`/token; feature flag para volver atrás.
- **DoD:** pytest del agente verde **y** Laravel 449 verde **y** E2E WhatsApp → agente →
  tools → respuesta, con el flag ON.
- **Rollback:** flag OFF (vuelve al agente embebido) + tag `pre-split-agente`.

### Fase 3 — `web-aceite` consume el agente (el "conector")
- **Alcance:** construir en `web-aceite` (Laravel 12, database-per-tenant) la capa que
  hoy no tiene:
  1. **Adaptador de tools** conforme a `openapi-agent-tools.yaml` v1.
  2. **Canal WhatsApp entrante** (webhook Meta + enrutamiento por `phone_number_id`).
  3. **Auth por token** (`Authorization: Bearer`, RFC 6750) emisión/rotación.
  4. **Fuente de keys** (provisión de proveedores LLM vía API del agente).
- **Entregables:** conformance test del adaptador en CI + E2E conversación real.
- **DoD:** `web-aceite` responde una conversación end-to-end contra el mismo agente sin
  tocar código del agente.
- **Nota:** esta fase **valida el diseño** (si web-aceite no necesita tocar el agente,
  el desacople funcionó).

### Fase 4 — Desacople fino dentro del repo del agente
Subdividida:
- **4a — BD propia ✅ (2026-10-16):** `agent-kit-db` (PostgreSQL 17 + pgvector) en
  `docker-compose.yml` autónomo; migraciones propias `app/migrations/*.sql` + runner
  `app/migrate.py` en el entrypoint; corte de lecturas al host (`tenants`, `products`
  reemplazados por el **contexto del tenant en el request** `TenantContext`); sin FK
  hacia el anfitrión.
- **4b — Keys propias ✅ (2026-10-16):** claves en `llm_providers.api_key_encrypted`
  cifradas con `AGENT_ENCRYPTION_KEY` (`app/provider_keys.py`, formato `agent:v1:`);
  CRUD `/admin/llm/providers` + `/admin/llm/models` (secreto write-only); retirado
  `GET /internal/provider-key/{id}` y `app/key_resolver.py`.
- **Contrato v1 ✅:** `docs/api/openapi-agent-tools.yaml` completo (cierra N1) +
  `docs/api/openapi-agent.yaml` (API pública del agente).
- **4c — limpieza ⬜:** congelar contrato v1 y emitir v2 si hace falta; retirar el
  fallback `settings.gemini_api_key`; **caches en memoria → Redis** (N4);
  `schemathesis` en CI; script de **backfill** host→agente (§4.3).
- **DoD:** independencia verificable → **arrancar el agente con el host apagado**
  (debe responder `/health` ok y `/chat` con tools degradadas fail-open).
  ✅ verificado: stack propio arriba con migraciones aplicadas, `/health` → `ok` y
  `/chat` respondiendo (key resuelta desde la BD propia, sin HTTP al anfitrión).

---

## 8. Decisión validada ✅ — Opción A: BD central del agente vs. memoria por-tenant

> **Validada por el equipo (2026-10-16):** se adopta la **Opción A** — una base de
> datos central dedicada exclusivamente al Agent Kit (PostgreSQL 17 + `pgvector`),
> multi-tenant por columna `tenant_id` (patrón *silo-ready, pool-deployed*). Evita la
> explosión de pools de conexiones y mantiene la simplicidad operativa sin sacrificar
> el aislamiento lógico. Implementada en **Fase 4a**.

**Recomendación: Opción A — una BD central dedicada del agente, multi-tenant por
`tenant_id`.**

| Criterio | A) BD central (tenant_id) | B) BD por tenant |
|----------|---------------------------|------------------|
| Operación (migraciones, backups) | 1 juego | N juegos → O(N) |
| Conexiones/pool | 1 pool | explosión de pools |
| Coste | bajo | alto |
| Aislamiento de datos | lógico (`tenant_id` + RLS opcional) | físico fuerte |
| Encaja con la regla "preservar multi-tenant por `tenant_id`" | sí | la contradice |
| Cuándo elegir B | — | aislamiento contractual/enterprise, residencia de datos, clientes que exigen DB propia |

**Argumento:** hoy todos los tenants conviven en una sola BD del host y el aislamiento
es por `tenant_id`; la Opción A **no cambia el modelo de aislamiento** (cero regresión,
cero riesgo de fuga por error de ruteo) y minimiza operación. Diseñamos el esquema
`tenant_id`-first y con `Row-Level Security` disponible para que una futura migración a
B sea un *split* de datos, no un rediseño (patrón "silo-ready, pool-deployed").
Se revisita B solo si aparece un requisito de aislamiento físico/enterprise.

---

## 9. Riesgos

| Riesgo | Prob. | Impacto | Mitigación |
|--------|-------|---------|-----------|
| Romper el bot en transición | Media | Alto | Rama + tag `pre-split-agente` + feature flag (Fase 2) |
| Drift de contrato (N1) oculto | Alta | Medio | Completar spec **antes** de Fase 3 + conformance test en CI |
| Caches en memoria al escalar (N4) | Media | Alto | Redis/BD del agente en 4a |
| Backfill con datos inconsistentes | Media | Alto | Doble escritura + validación de paridad por tenant |
| Secreto en git (falta `.gitignore`) | Media | Alto | Crear `.gitignore` **ya** (pendiente Fase 1) |
| Latencia extra por tools (host→agente→host) | Media | Medio | Circuit breaker + timeouts + cache de catálogo ya existente |
| `health.py` depende de provider_id=1 | Baja | Bajo | Hacer opcional (§6.1) |

---

## 10. Preguntas de validación — ✅ TODAS RESUELTAS (2026-10-16)

| # | Pregunta | Decisión |
|---|----------|----------|
| 1 | ¿Opción A (BD central del agente, multi-tenant por `tenant_id`)? | **Sí, Opción A** — PostgreSQL 17 + `pgvector` propio, *silo-ready, pool-deployed*. |
| 2 | ¿Nombre/identidad del microservicio? | **"Agent Kit"** — contenedores, docs, env vars y metadatos actualizados. |
| 3 | ¿Cerrar `openapi-agent-tools.yaml` v1 (N1) ahora o en 4c? | **Ahora** — spec completa y congelada antes de cualquier integración. |
| 4 | ¿`X-Agent-Token` o Bearer? | **`Authorization: Bearer` (RFC 6750)** — enmascarado en logs por los proxies y estándar de industria; `X-Agent-Token` queda deprecado. |
| 5 | ¿Re-cablear el bot ya o cerrar primero Fase 4a? | **Cerrar primero 4a + 4b + contrato**; no se toca `chatbot-whashat` ni `web-aceite` hasta que el agente sea 100% autónomo y con tests verdes. |
| 6 | ¿Renombrado del repo? | Identidad aplicada **dentro** del repo ya; remoto/URL pendiente (Fase 1). |

---

## 11. Verificación (definición de "terminado" del proyecto)

- [x] `pytest -q` verde en el agente (**742 passed**, 2026-10-16, dentro del stack autónomo).
- [ ] Suite Laravel verde en `chatbot-whashat` (449) — *se ejecuta al re-cablear (Fase 2).*
- [ ] Suite verde en `web-aceite` (179) + conformance test del adaptador — *Fase 3.*
- [ ] E2E real por HTTP contra **dos** hosts distintos con el **mismo** agente.
- [x] Agente arranca y responde `/health` `ok` sin depender del host
      (stack propio `agent-kit` + `agent-kit-db`, migraciones aplicadas en el entrypoint).
- [ ] Contratos (`openapi-*`) linteados en CI y sin drift (`schemathesis`) — *Fase 4c.*
- [x] Sin `DB_DSN` al host ni `GET /internal/provider-key` en el código final
      (solo quedan menciones documentales que explican el retiro).
