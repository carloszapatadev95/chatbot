# OpenAPI — Agent Kit

Contratos OpenAPI 3.1 del servicio **Agent Kit** (repositorio `/c/chat-bot`).

## Especificaciones

| Archivo | Quien la expone | Quien la consume | Auth |
|---------|-----------------|------------------|------|
| `openapi-agent-tools.yaml` | Backend anfitrion (host tools) | Agent Kit (Function Calling) | `Authorization: Bearer` (`AgentToken`) |
| `openapi-agent.yaml` | Agent Kit (FastAPI) | Anfitrion / panel admin | `Authorization: Bearer` (`AgentToken`) |

- **`openapi-agent-tools.yaml`** — Contrato de las *host tools*: lo que un
  backend anfitrion DEBE implementar para que Agent Kit lo invoque. La URL base
  se toma de la variable de entorno `AGENT_TOOL_BASE_URL`.
- **`openapi-agent.yaml`** — API publica del Agent Kit: `chat`, `embed`,
  `config`, registro admin de proveedores/modelos LLM y metricas.

## Adaptador del anfitrion

Las rutas de las host tools mantienen la plantilla `/tenants/{tenant_id}/...`.
Agent Kit NO lee la base del anfitrion: un **adaptador** en el anfitrion mapea
estos roles/rutas a su propio backend. Las rutas no se reescriben a `/v1/tools`.

## Nota — `internal/provider-key` retirado

La ruta del anfitrion `GET /internal/provider-key/{id}` quedo **retirada** en la
Fase 4b del desacople: Agent Kit resuelve las claves LLM desde su PROPIA base
(cifradas con `AGENT_ENCRYPTION_KEY`, formato `agent:v1:`). Por eso NO aparece en
`openapi-agent-tools.yaml`: el anfitrion ya no necesita exponerla. Cualquier
integracion nueva debe registrar proveedores/modelos via `openapi-agent.yaml`
(`/admin/llm/*`).

## Autenticacion

Ambas APIs usan el esquema `http`/`bearer` llamado **`AgentToken`**
(Bearer, RFC 6750):

```
Authorization: Bearer <token>
```

El encabezado heredado **`X-Agent-Token` esta DEPRECATED** en favor de Bearer y
no debe usarse en integraciones nuevas.

Ademas, `PUT /config/{tenant_id}` de la API publica exige el encabezado
`X-Source: laravel-admin`.

## Versionado

- Todas las specs son `openapi: 3.1.0` con `info.version: "1.0.0"`.
- El Agent Kit no versiona en el path (servicio unico); la version vive en
  `info.version`.
- Un anfitrion puede prefijar sus propias rutas con su versionado interno; el
  adaptador es responsable de ese mapeo.

## Errores — RFC 7807 `application/problem+json`

Todos los errores usan el mismo formato:

```json
{
  "type": "https://example.com/problems/validation",
  "title": "Validation failed",
  "status": 422,
  "detail": "El campo `datetime_start` es obligatorio.",
  "code": "validation",
  "errors": {}
}
```

Campos: `type`, `title`, `status`, `detail` y el campo maquina estable `code`.
Los codigos de dominio que preserva el agente son: `booking-conflict`,
`duplicate-reference`, `slot-unavailable`, `not-found`, `validation`,
`payment-failed`, `cart-empty` (mas codigos especificos del anfitrion, como
`insufficient_stock` u `order_not_modifiable`).

Codigos HTTP estandar: `200`, `201`, `204`, `400`, `401`, `403`, `404`, `409`,
`422`, `500`, `503`.

## Idempotencia

Las operaciones de escritura state-changing aceptan el encabezado opcional
`Idempotency-Key`: `createAppointment`, `createOrder` (checkout),
`cancelOrder` y `confirmPayment`.

## Validacion

```bash
python3 -c "import yaml; [yaml.safe_load(open(p)) for p in ['docs/api/openapi-agent-tools.yaml','docs/api/openapi-agent.yaml']]; print('YAML OK')"
```

## Convenciones de nombres

- `operationId`: camelCase en ingles y unico por spec.
- Schemas: PascalCase.
- Tags: PascalCase.
- Descripciones: una linea, en espanol.
