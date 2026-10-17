# Caso de uso 12 — Instalación del Agent Kit en un host nuevo (cualquier stack)

> **Estado:** documentado y **verificado con un cutover real** (`chatbot-whashat`,
> 2026-10-16/17 — Laravel) + camino agnóstico al stack probado (JSON plano,
> `X-Source: agent-kit-admin`). Los pasos marcados ⚠️ son fricción conocida con
> solución en el [`PLAN-CLONADO-HOST-NUEVO.md`](./PLAN-CLONADO-HOST-NUEVO.md) (roadmap).
> **Fuente de verdad:** [`api/openapi-agent-tools.yaml`](./api/openapi-agent-tools.yaml)
> (18 ops que el host implementa) y [`api/openapi-agent.yaml`](./api/openapi-agent.yaml)
> (API que el host consume).
> **Contexto:** [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md) (la guía del
> contrato) · [`ARQUITECTURA.md`](./ARQUITECTURA.md).

## 1. La regla de oro — quién hace qué

**El Agent Kit NO se toca: cero cambios de código en `app/`.** Todo el trabajo vive
del lado del host y es de tres clases:

| Clase | ¿Es "solo env"? | Qué es |
|---|---|---|
| **Contrato** | No — es trabajo real del host | Implementar las **18 operaciones** de `openapi-agent-tools.yaml` sobre SU dominio |
| **Environment** | Sí | `.env` + red + tumbar el agente viejo si lo había |
| **Provisión** | Casi — hoy manual, roadmap la vuelve 1 comando ⚠️ | LLM providers/keys/modelos, config por tenant, FAQs |

**El esfuerzo depende de qué tan listo llegue el host:**

| Escenario | Esfuerzo real observado |
|---|---|
| Host que YA implementa las 18 ops (caso whashat, el origen) | **Horas** (env + 3 ajustes + provisión) |
| Host nuevo sin contrato | **Días** — el 80% es mapear su dominio a las 18 ops |

## 2. Lo que NO depende del stack (idéntico para Laravel, Node, Python, Go…)

- El **contrato v1**: HTTP + JSON, `Authorization: Bearer`, errores `application/problem+json`
  con `code` estable, `Idempotency-Key` en escrituras, ownership *fail-closed* por teléfono.
- La **API del kit** que el host consume (`/chat`, `/config`, `/admin/llm/*`).
- La **provisión** (los curls del §6, verificados).
- Las **verificaciones** del §9.
- El kit entero. **El kit no sabe ni le importa tu framework.**

## 3. Fase 0 — Levantar el Agent Kit

```bash
git clone <repo agent-kit> && cd agent-kit
cp .env.example .env
# Completar:
#   AGENT_API_TOKEN      (openssl rand -hex 32) — SE COMPARTE con el host
#   AGENT_ENCRYPTION_KEY (Fernet) — cifra las keys LLM en reposo, NUNCA sale
#   GEMINI_API_KEY       — fallback legado + embeddings
docker compose up -d
curl -s http://127.0.0.1:8001/health    # → {"status":"ok",...}
```

> El health sondea el provider que los tenants realmente usan; `llm: ok` es la señal
> de que el registro LLM quedó bien provisionado (§6.1).

## 4. Fase 1 — Red host ↔ kit

Los contenedores NO comparten red (database-per-service). El patrón verificado:

- **Host → Kit**: el host apunta su `AGENT_URL` a `http://host.docker.internal:8001`
  y su compose necesita `extra_hosts: ["host.docker.internal:host-gateway"]`.
- **Kit → Host**: el kit apunta `AGENT_TOOL_BASE_URL` a la URL pública del host,
  p. ej. `http://host.docker.internal:8082/api/v1`.

Verificación mínima desde el host (cualquier lenguaje):

```
getent hosts host.docker.internal     # debe resolver (o su equivalente DNS)
curl http://host.docker.internal:8001/health
```

> ⚠️ Fricción conocida: los *quick tunnels* de Cloudflare **expiran** (fallaron 2 veces
> en el cutover). Para producción: named tunnel + dominio (roadmap E2). Forzar IPv4
> (`--edge-ip-version 4`) si el edge por IPv6 de tu red es inestable.

## 5. Fase 2 — Environment del host

```dotenv
# .env del HOST
AGENT_URL=http://host.docker.internal:8001
AGENT_API_TOKEN=<el MISMO token del kit>
```

Si el host tenía un agente embebido propio (como whashat): **retirarlo** — comentar
el servicio del compose y `up -d --remove-orphans`. ⚠️ Después de cualquier cambio de
código/config del host, reiniciar los **workers long-running** (en Laravel:
`php artisan queue:restart`; el análogo en tu stack) — los procesos vivos conservan
clases/config viejas en memoria.

## 6. Fase 3 — Provisión de datos (⚠️ hoy manual; B1 la vuelve 1 comando)

### 6.1 LLM: providers + keys + modelos (contrato `/admin/llm/*`)

```bash
TOK=...  # AGENT_API_TOKEN
curl -X POST http://127.0.0.1:8001/admin/llm/providers \
  -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -d '{"name":"openrouter","display_name":"OpenRouter","api_key":"sk-or-...",
       "config":{"base_url":"https://openrouter.ai/api/v1"},"is_active":true}'
curl -X POST http://127.0.0.1:8001/admin/llm/models \
  -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -d '{"provider_id":6,"name":"google/gemini-3.6-flash","supports_tools":true,"is_whitelisted":true}'
```

La key se cifra en reposo (`agent:v1:` Fernet) dentro del kit. El host **nunca** vuelve
a ver keys: el fallback legado (`GET /internal/provider-key`) fue retirado (Fase 4b).

### 6.2 Config por tenant (alta implícita si no existe)

```bash
curl -X PUT http://127.0.0.1:8001/config/{tenant_id} \
  -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -H "X-Source: agent-kit-admin" \
  -d '{"agent_name":"Valeria","tone":"...","llm_model_id":19,"temperature":0.7,
       "max_output_tokens":1024,"top_p":0.95,"embedding_model":"gemini-embedding-2"}'
```

> **Hosts no-Laravel:** usen `X-Source: agent-kit-admin` (verificado 17-oct-2026).
> `laravel-admin` es un alias legado del anfitrión original (deprecado, roadmap A3).

### 6.3 FAQs / base de conocimientos (camino agnóstico, verificado)

Cualquier stack puede exportar sus FAQs a JSON plano
(`[{"tenant_id","question","answer","lang","is_active"}]`) y:

```bash
python3 scripts/import_faqs.py --in faqs.json
```

El kit **regenera** los embeddings con su propio pipeline (normalizados, mismo espacio
vectorial que las queries). Idempotente por `(tenant_id, question)`.
⚠️ Hasta el push automático (roadmap E1), toda edición de FAQs en el host requiere
re-ejecutar el import.

## 7. Fase 4 — El lado del host: contrato de tools (lo que de verdad es trabajo)

Las **18 operaciones** están en `openapi-agent-tools.yaml` (tabla completa en
[`CASO-ADAPTADOR-TOOLS.md` §5](./CASO-ADAPTADOR-TOOLS.md)). Reglas no negociables:

1. **Ownership fail-closed por teléfono**: el agente envía `customer_id=me` + `phone`
   (E.164). El host resuelve el cliente por teléfono; si no coincide → `403`.
2. **Precios/stock reales**: en checkout el host revalida; el total del agente es informativo.
3. **Errores RFC 7807** con `code` estable (`booking-conflict`, `slot-unavailable`, …).
4. **`Idempotency-Key`** en escrituras (reintentos sin duplicar).
5. **Bearer** en TODAS las rutas (`X-Agent-Token` está deprecado, ADR-F).

## 8. Fase 5 — Cliente `/chat` mínimo (el único código del host, ~10 líneas)

```
POST {AGENT_URL}/chat
Authorization: Bearer {AGENT_API_TOKEN}
{
  "tenant_id": "…", "message": "…", "customer_id": "me",
  "customer_phone": "58…", "business_model": "services",
  "tenant": {"timezone": "America/Caracas", "business_model": "services", "slug": "…"}
}
```

> **⚠️ LECCIÓN MÁS CARA DEL CUTOVER:** `tenant.timezone` es *opcional en el contrato
> v1* (roadmap A1 lo vuelve requerido en v1.1). Si no lo envían, el agente asume UTC y
> los horarios salen corridos (−4h en Venezuela) **sin ningún error visible**. Envíenlo
> SIEMPRE, desde el primer día. Ídem `business_model` (filtra las tools: services/retail/hybrid).

## 9. Fase 6 — Canal (si es WhatsApp)

1. Webhook por tenant: `https://<host-público>/api/v1/whatsapp/webhook/{tenant_id}`
   (o el path de tu stack; Meta permite UN callback por app — el enrutamiento es
   **autoritativo por `phone_number_id`** del payload, no por la URL).
2. **HMAC-SHA256** del body con el App Secret (`X-Hub-Signature-256`) — el análogo en
   tu stack: `crypto.createHmac` (Node), `hmac.new` (Python), etc.
3. Verify token por tenant + handshake GET (`hub.challenge`).
4. Dedupe por `message_id` (Meta reintenta).
5. Procesar asincrónico (queue/job) y responder el mensaje con `reply` del ChatResponse.

## 10. Fase 7 — Higiene del host (independiente del stack)

- **Tests herméticos**: pinear `AGENT_URL` en el runner de tests (en Laravel fue
  `phpunit.xml`). Sin el pin, el env real del contenedor filtra en la suite y los
  mocks dejan de matchear → **requests reales** al agente (contamina la BD del kit
  y consume LLM). Lección real del cutover.
- **Workers long-running**: reload tras parchear (§5).
- **No duplicar la fuente de verdad**: config de IA y FAQs viven en el kit; el host
  es solo UI/panel → ver gap E1 del plan.

## 11. Verificación final (checklist ejecutable)

```bash
# 1. Health del kit
curl -s http://127.0.0.1:8001/health          # status ok, llm ok
# 2. El host alcanza al kit (desde el contenedor del host)
curl -s http://host.docker.internal:8001/health
# 3. El kit alcanza las tools del host (debe devolver datos REALES, 200)
curl -H "Authorization: Bearer $TOK" http://<host>/api/v1/tenants/{id}/services
# 4. Smoke /chat CON tenant.timezone → la respuesta debe traer datos reales
curl -X POST http://127.0.0.1:8001/chat -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" -d '{"tenant_id":"…","message":"hola, ¿qué servicios tienen?",
  "customer_phone":"…","business_model":"services",
  "tenant":{"timezone":"America/Caracas","business_model":"services","slug":"…"}}'
# 5. FAQ determinista (respuesta textual de la KB, sin LLM en logs: faq_direct sin_LLM=True)
# 6. Horarios en HORA LOCAL (no UTC) → validó el timezone del paso 8
# 7. E2E real por el canal (mensaje real → respuesta real en el teléfono)
```

**DoD:** el host responde una conversación completa **sin tocar el código del kit**,
con horarios en hora local y con las FAQ contestando gratis (`faq_direct`).

## 12. ¿Y si el proyecto X NO es Laravel?

**Nada cambia en el kit ni en el contrato.** Lo único que varía es *cómo* implementa
el host sus obligaciones:

| Preocupación | Referencia Laravel (whashat) | En cualquier otro stack |
|---|---|---|
| Enviar `tenant.timezone` en `/chat` | `AgentClient.php` + job | Tu HTTP client + desde dónde leas la TZ del negocio |
| Firmar HMAC del webhook | `verifyHmac()` | lib de HMAC de tu lenguaje (verificado: mismo secreto, `sha256=` + hex) |
| Tests herméticos | pin en `phpunit.xml` | variable fija en el env de tu runner de tests |
| Workers long-running | `queue:restart` + supervisor | restart de tus queues/workers tras desplegar |
| Exportar FAQs a JSON | tinker/SQL | cualquier query a tu BD → JSON (§6.3) |
| Provisión `/admin/llm/*`, `/config` | igual | igual — curl/HTTP (§6) |
| Túnel HTTPS | igual | igual (§4) |

**Los pasos 1–11 son los mismos.** Solo cambia el nombre de la herramienta con la que
el host ejecuta los suyos.

## 13. Diagrama de instalación

```mermaid
flowchart LR
    A[Fase 0: kit up<br/>+ .env] --> B[Fase 1: red<br/>host.docker.internal]
    B --> C[Fase 2: env del host<br/>+ tumbar agente viejo]
    C --> D[Fase 3: provisión<br/>LLM · tenants · FAQs]
    D --> E{¿Host ya implementa<br/>las 18 ops?}
    E -- No --> F[Implementar contrato<br/>RFC 7807 · Idempotency ·<br/>ownership fail-closed]
    E -- Sí --> G
    F --> G[Fase 4: cliente /chat<br/>+ tenant.timezone SIEMPRE]
    G --> H[Fase 5: canal<br/>webhook + HMAC + túnel]
    H --> I[Fase 6: higiene<br/>tests herméticos · workers]
    I --> J[Checklist §11<br/>+ E2E real]
    J --> K((Producción))
```

## 14. Fricción conocida HOY (roadmap del plan)

| ⚠️ | Hoy | Con el P0 del plan |
|---|---|---|
| `tenant.timezone` opcional | bug silencioso si el host no lo envía | v1.1 lo exige + warning en logs (A1/A2) |
| `X-Source: laravel-admin` | usar `agent-kit-admin` (ya funciona) | lista cerrada neutra (A3) |
| Provisión manual (curls) | §6 a mano | 1 comando + `bootstrap.yaml` (B1/B2) |
| Sync config/FAQs | re-ejecutar tras editar | push automático (E1) + API de FAQs (A4) |
| Conformance del adaptador | verificación manual (§11) | suite schemathesis reutilizable (D1) |
| Túnel efímero | caduca | named tunnel + dominio (E2) |

## 15. Referencias

| Recurso | Uso |
|---------|-----|
| [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md) | Guía del contrato: 18 ops, reglas, riesgos §14 |
| [`PLAN-CLONADO-HOST-NUEVO.md`](./PLAN-CLONADO-HOST-NUEVO.md) | Revisión del cutover real + fases A–E (roadmap) |
| [`api/openapi-agent-tools.yaml`](./api/openapi-agent-tools.yaml) | Contrato que el host implementa |
| [`api/openapi-agent.yaml`](./api/openapi-agent.yaml) | API que el host consume |
| [`api/OPENAPI-README.md`](./api/OPENAPI-README.md) | Autenticación y versionado |
