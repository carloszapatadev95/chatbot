# Caso de uso 10 — Adaptador de tools en un host nuevo

> **Estado:** contrato v1 **congelado** · guía lista · **host de referencia (`chatbot-whashat`)
> cableado y verificado E2E con datos reales (2026-10-16)**.
> **Fuente de verdad:** [`api/openapi-agent-tools.yaml`](./api/openapi-agent-tools.yaml) (host tools)
> y [`api/openapi-agent.yaml`](./api/openapi-agent.yaml) (API del agente).
> **Contexto:** [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) §7 (Fases 2 y 3) ·
> [`ARQUITECTURA.md`](./ARQUITECTURA.md).

## 1. Descripción

Vincular un backend anfitrión (Laravel, FastAPI, Node, el que sea) al **Agent Kit** sin
tocar el código del agente. El anfitrión implementa un **adaptador de tools** que respeta
el contrato v1; el agente lo invoca por *Function Calling* usando `AGENT_TOOL_BASE_URL`.

El vínculo es una **inversión de dependencia**, no una importación de código:

- El agente **no lee** la base del anfitrión ni conoce su framework.
- El anfitrión **no reescribe** su dominio: mapea el shape del contrato a sus rutas/modelos.
- El agente **posee** lo vectorial y su config de IA; el anfitrión **posee** las entidades
  de negocio (servicios, staff, citas, catálogo, pedidos, carrito, pagos).

## 2. Actores

| Actor | Rol |
|-------|-----|
| **Cliente final** | Escribe por WhatsApp; origen del mensaje. |
| **Anfitrión (host)** | Implementa el adaptador de tools y **envía** el mensaje al agente. |
| **Agent Kit** | Motor conversacional; decide y ejecuta tools contra el adaptador. |
| **Proveedor LLM** | Gemini/Anthropic/OpenAI/Cohere/Ollama (registrado en el agente). |
| **WhatsApp Cloud API (Meta)** | Opcional: canal entrante. Responsabilidad del **host**, no del agente. |

## 3. Precondiciones

1. **Agent Kit desplegado** y accesible con `AGENT_API_TOKEN` compartido (Bearer).
2. **Tenant provisionado**: `PUT /config/{tenant_id}` con `X-Source: laravel-admin`
   (si no existe, se crea por *alta implícita*). Define `business_model`, `llm_model_id`, etc.
3. **Proveedores/modelos LLM registrados** en `/admin/llm/providers` y `/admin/llm/models`
   (el anfitrión **ya no** expone `GET /internal/provider-key/{id}`; fue retirado en Fase 4b).
4. **Adaptador del host publicado** en una URL alcanzable **desde el contenedor del agente**.
5. **`AGENT_TOOL_BASE_URL`** apuntando a ese adaptador.

## 4. Flujo principal

Dos direcciones de tráfico:

**A. Host → Agent Kit** (turno entrante)
1. El host recibe el mensaje (webhook Meta o canal interno).
2. Llama a `POST /chat` con `Authorization: Bearer <AGENT_API_TOKEN>` y el `ChatRequest`
   (`tenant_id`, `message`, `customer_phone`, `customer_id`, `context`, `tenant`, ...).
3. El agente resuelve config + API key desde **su** BD, hace RAG de memoria/FAQ y decide.
4. El agente responde `ChatResponse` (`reply`, `tool_calls`, `urgency_level`, ...).
5. El host envía `reply` al cliente.

**B. Agent Kit → Host** (ejecución de tools)
6. Si el LLM pide una tool, el agente llama `AGENT_TOOL_BASE_URL` + ruta del contrato
   (`/tenants/{tenant_id}/…`) con `Authorization: Bearer` e `Idempotency-Key` cuando aplica.
7. El adaptador traduce la ruta a su dominio, resuelve el tenant y ejecuta.
8. Devuelve `200` con el shape del contrato, o `application/problem+json` (RFC 7807) con `code`.
9. El agente interpreta el resultado y compone la respuesta final.

## 5. Contrato — endpoints que el host DEBE implementar

Todas las rutas se toman **literales** (no se reescriben a `/v1/tools`). La tool del agente
y la operación son las que el LLM invoca.

| Tool (agente) | Método + ruta | `operationId` | Escribe |
|---------------|---------------|---------------|---------|
| `get_services_and_staff` | `GET /tenants/{tenant_id}/services` | `listServices` | — |
| `get_services_and_staff` | `GET /tenants/{tenant_id}/staff` | `listStaff` | — |
| `check_availability` | `POST /tenants/{tenant_id}/availability` | `checkAvailability` | — |
| `create_appointment` | `POST /tenants/{tenant_id}/appointments` | `createAppointment` | ✅ |
| `get_customer_appointments` | `GET /tenants/{tenant_id}/customers/{customer_id}/appointments` | `listCustomerAppointments` | — |
| `reschedule_or_cancel_appointment` (RESCHEDULE) | `PATCH /appointments/{appointment_id}` | `rescheduleAppointment` | ✅ |
| `reschedule_or_cancel_appointment` (CANCEL) | `DELETE /appointments/{appointment_id}` | `cancelAppointment` | ✅ |
| `confirm_payment` | `POST /tenants/{tenant_id}/customers/{customer_id}/payments/confirm` | `confirmPayment` | ✅ |
| *(recitar cuentas)* | `GET /tenants/{tenant_id}/payment-methods` | `getPaymentMethods` | — |
| `search_catalog` | `GET /tenants/{tenant_id}/catalog/search` | `searchCatalog` | — |
| `checkout_order` | `POST /tenants/{tenant_id}/orders` | `createOrder` | ✅ |
| `get_order` | `GET /tenants/{tenant_id}/orders/{order_number}` | `getOrder` | — |
| `modify_order` | `PATCH /tenants/{tenant_id}/orders/{order_number}` | `modifyOrder` | ✅ |
| `cancel_order` | `POST /tenants/{tenant_id}/orders/{order_number}/cancel` | `cancelOrder` | ✅ |
| `get_customer_orders` | `GET /tenants/{tenant_id}/customers/me/orders` | `listCustomerOrders` | — |
| *(carrito)* | `GET /tenants/{tenant_id}/customers/{customer_id}/cart` | `getCart` | — |
| *(carrito)* | `PUT /tenants/{tenant_id}/customers/{customer_id}/cart` | `putCart` | ✅ |
| *(carrito)* | `DELETE /tenants/{tenant_id}/customers/{customer_id}/cart` | `deleteCart` | ✅ |

**Tools locales (no salen a la red):** `add_to_cart` opera en memoria del agente y el
snapshot se **persiste** con `PUT …/cart` (hidratación al reiniciar).

**Tools por `business_model`** (`app/tools.py` · `schemas_for_business_model`):

| `business_model` | Tools habilitadas |
|------------------|-------------------|
| `services` | `get_services_and_staff`, `check_availability`, `create_appointment`, `get_customer_appointments`, `reschedule_or_cancel_appointment`, `confirm_payment` |
| `retail` | `search_catalog`, `add_to_cart`, `checkout_order`, `get_order`, `modify_order`, `cancel_order`, `get_customer_orders` |
| `hybrid` | todas las anteriores |

> Valor desconocido o ausente ⇒ cae a `services` (defensivo).

## 6. Autenticación

`Authorization: Bearer <AGENT_API_TOKEN>` (RFC 6750) en **ambas** direcciones.
El token es **compartido** entre el agente y el host. El esquema heredado
`X-Agent-Token` está **DEPRECADO** (ADR-F). Nunca se versiona en `.env`.

## 7. Errores (RFC 7807)

El host devuelve `application/problem+json` con un campo máquina estable `code`
(el agente reacciona al `code`, no al texto):

- `booking-conflict`, `slot-unavailable`, `validation`
- `duplicate-reference`, `payment-failed`, `payment_not_pending`, `no_pending_payment`, `invalid_payment_method`
- `not-found`, `tenant-not-found`, `customer_not_found`
- `cart-empty`, `insufficient_stock`
- `order_not_found`, `order_forbidden`, `order_not_modifiable`, `order_no_changes`, `order_payment_reported`, `order_update_error`, `order_cancel_error`

Códigos HTTP esperados: `401` (token), `403` (ownership), `404`, `409` (conflicto de estado),
`422` (validación).

## 8. Resiliencia y contrato operativo

- **Idempotencia:** las operaciones de escritura aceptan `Idempotency-Key` (≤255). El agente
  reintenta con *backoff* + jitter solo lo idempotente.
- **Timeouts** explícitos del lado del agente (12–20 s).
- **Circuit breaker** por `(host, tenant)` y *bulkhead* por host: un host caído no degrada a otros.
- **Degradación *fail-open*:** si el adaptador no responde, el agente mantiene KB, caches,
  saludos y FAQ deterministas en vez de romper el turno.
- **Stateless:** el agente escala horizontal (caches en memoria hoy; → Redis en Fase 4c).

## 9. Reglas de negocio del contrato

1. **Ownership por teléfono (`fail-closed`):** el agente envía `customer_id=me` y `phone=…`
   (E.164). El host resuelve el cliente por teléfono; si no coincide ⇒ `403`/`403 order_forbidden`.
   Nunca se expone el pedido de otro cliente.
2. **Precios y stock reales:** en `checkout_order` el host **revalida** precios y stock contra
   su catálogo; el total del agente es informativo (`total` del request es opcional).
3. **Rutas sin prefijo de tenant:** `PATCH/DELETE /appointments/{appointment_id}` — el adaptador
   resuelve el `tenant_id` desde la propia cita.
4. **Ciclos de vida** (ver §11): cita y pedido tienen estados que el host controla; el agente
   solo transiciona vía las operaciones permitidas.
5. **`business_model`** filtra las tools; el contexto del tenant viaja en el request
   (`ChatRequest.tenant`: `timezone`, `slug`, `catalog_landing_url`, `active_products_count`),
   **no** se lee de la BD del host.

## 10. Diagrama de secuencia

```mermaid
sequenceDiagram
    autonumber
    participant C as Cliente (WhatsApp)
    participant H as Host (adaptador)
    participant A as Agent Kit
    participant DB as agent-kit-db
    participant L as LLM
    participant M as Meta Cloud API

    M-->>H: webhook (phone_number_id → tenant)
    H->>A: POST /chat (Bearer, tenant_id, message, customer_phone)
    A->>DB: config + API key + RAG (FAQ/memoria)
    alt FAQ hit alto (>=0.85)
        A-->>H: ChatResponse (reply, sin LLM)
    else flujo normal
        A->>L: prompt + contexto + tools(business_model)
        L-->>A: tool_call
        A->>H: contrato v1 (Bearer, Idempotency-Key)
        H-->>A: 200 / problem+json (code)
        A->>DB: persistir turno (+embedding)
        A-->>H: ChatResponse
    end
    H->>M: enviar reply al cliente
```

## 11. Diagramas de estado

```mermaid
stateDiagram-v2
    [*] --> PENDING_PAYMENT: create_appointment
    PENDING_PAYMENT --> CONFIRMED: confirm_payment
    PENDING_PAYMENT --> CANCELLED: cancelAppointment
    CONFIRMED --> CANCELLED: cancelAppointment
    CONFIRMED --> COMPLETED: (host)
    CONFIRMED --> NO_SHOW: (host)
    BLOCKED --> [*]
```

```mermaid
stateDiagram-v2
    [*] --> PENDING: createOrder
    PENDING --> PAID: confirmPayment
    PENDING --> CANCELLED: cancelOrder
    PENDING --> PENDING: modifyOrder
    PAID --> LOCKED: (host)
    LOCKED --> PROCESSING: (host)
    PROCESSING --> [*]
    CANCELLED --> [*]
```

## 12. Flujos alternativos

| Escenario | Comportamiento |
|-----------|----------------|
| Host caído / timeout | El agente degrada *fail-open* (KB, caches, FAQ) y responde lo determinista. |
| Token inválido | `401` en `/chat` o en la tool ⇒ turno sin acción de negocio. |
| Cliente no es dueño del recurso | `403` / `order_forbidden`; el agente no revela datos. |
| Slot o pedido ya no disponible | `409` + `slot-unavailable` / `order_not_modifiable`. |
| Datos faltantes | `422` + `validation`; el agente pide el dato faltante. |
| Reintento de una escritura | `Idempotency-Key` ⇒ el host no duplica (`duplicate-reference`). |

## 13. Checklist de conformidad (DoD)

- [ ] El adaptador expone **las 18 operaciones** del §5 en las rutas **literales** del contrato.
- [ ] `Authorization: Bearer` validado en **todas** las rutas (nada de `X-Agent-Token`).
- [ ] Errores como `application/problem+json` con `code` estable del §7.
- [ ] `customer_id=me` + `phone` resuelven ownership (*fail-closed* → `403`).
- [ ] Escrituras aceptan `Idempotency-Key`.
- [ ] Precios/stock revalidados en `checkout_order`.
- [ ] `PUT/GET/DELETE …/cart` persisten el snapshot (hidratación tras reinicio).
- [ ] `Webhook Meta` enruta por `phone_number_id` (canal, lado host).
- [ ] `POST /chat` envía el contexto del tenant (`tenant.timezone`, `slug`,
  `business_model`, `active_products_count`): sin `timezone` el agente asume UTC y
  muestra los horarios corridos (p.ej. −4h en `America/Caracas`).
- [ ] **Conformance test** del adaptador contra `openapi-agent-tools.yaml` en CI.
- [x] **E2E:** el host responde una conversación completa **sin tocar el código del agente**.
  *Verificado 2026-10-16:* WhatsApp real (+58 424-8922729 → `clinic_dent_01`) → túnel →
  webhook (HMAC ✓, enrutado por `phone_number_id` ✓) → job → Agent Kit (openrouter
  `google/gemini-3.6-flash` + tools reales) → **cita creada en la BD del host**
  (booking `341845`, lunes 19-oct 10:00 `America/Caracas` = 14:00 UTC, CONFIRMED) →
  respuesta entregada al cliente. 0 errores.

> **Host de referencia (`chatbot-whashat`):** ya implementa las 18 operaciones de §5 en
> `/api/v1/…` (middleware `agent.auth`) y su cliente `AgentClient` envía `tenant` +
> `business_model`. Para "mover" un host así solo hay que apuntar `AGENT_URL` al Agent Kit
> y `AGENT_TOOL_BASE_URL` a las rutas del host.

## 14. Riesgos conocidos del cableado con el host de referencia (2026-10-16)

1. **Gap de sincronización de config (diferido por decisión de producto).** El panel del
   host sigue escribiendo la config de IA en **su** tabla `ai_agent_configs`; el Agent Kit
   usa la propia (Fase 4a). Un tenant nuevo creado desde el panel del host **no** queda
   provisionado en el Agent Kit → `/chat` cae al fallback legacy (`gemini` +
   `GEMINI_API_KEY`) y responde 429 si esa cuota está agotada.
   *Mitigación vigente:* provisionar manualmente `PUT /config/{tenant_id}` con
   `X-Source: laravel-admin`. *Alternativas evaluadas:* (A) push desde el host al guardar,
   (B) fallback de plataforma en el agente, (C) ambas. Pendiente de decisión.
2. **Hermeticidad de los tests del host.** `phpunit.xml` debe pinear `AGENT_URL`
   (`force="true"`). Sin el pin, el env real del contenedor (Agent Kit externo) filtraba en
   la suite: los fakes literales dejaban de matchear y **se disparaban requests reales**
   al Agent Kit (contamina `message_embeddings` con tenants de test y consume LLM).
3. **Zona horaria.** Sin `tenant.timezone` en el request el agente asume UTC
   (−4h en `America/Caracas`). El host de referencia ya lo envía (`AgentClient`).
4. **KB/FAQ RAG (regresión del cutover, 2026-10-16).** El agente consultaba SU
   `faq_entries`/`faq_embeddings` (vacías) mientras las 30 FAQs reales del host seguían
   en la BD del anfitrión. **Resuelto a nivel de DATOS el 2026-10-17** con
   `scripts/import_faqs.py` (B4 del [`PLAN-CLONADO-HOST-NUEVO.md`](./PLAN-CLONADO-HOST-NUEVO.md)):
   30 FAQs + 30 embeddings regenerados, verificado `faq_direct` sin LLM. **El ciclo de
   vida sigue abierto (E1):** toda edición de FAQs en el panel del host requiere
   re-ejecutar el import hasta que exista la API de FAQs (A4) y el push.

## 15. Referencias

| Recurso | Uso |
|---------|-----|
| [`api/openapi-agent-tools.yaml`](./api/openapi-agent-tools.yaml) | Contrato v1 a implementar (host). |
| [`api/openapi-agent.yaml`](./api/openapi-agent.yaml) | API que consume el host (`/chat`, `/config`, `/admin/llm/*`). |
| [`api/OPENAPI-README.md`](./api/OPENAPI-README.md) | Autenticación, versionado y adaptador. |
| [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) | Fases, DoD y rollback (Fase 2 y 3). |
| [`TAREAS-REFACTOR.md`](./TAREAS-REFACTOR.md) | Estado por bloque (B6, B7). |
| [`ARQUITECTURA.md`](./ARQUITECTURA.md) | Visión global y ADR. |
