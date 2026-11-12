# Arquitectura y flujo del Agent Kit (para análisis multi-agente)

> Documento generado para análisis con otros puntos de vista. Describe cómo está estructurado el proyecto, qué hace, qué falta y dónde se ubicarían las mejoras solicitadas.

## 1. Visión general

**Agent Kit** es un microservicio autónomo FastAPI que actúa como agente conversacional con:
- **Multi-provider LLM** (Google Gemini vía proveedor propio registrado)
- **Function Calling / Tools** 
- **Memoria vectorial** con pgvector (embeddings + RAG ligero)
- **Multi-tenant**: recibe contexto del tenant desde el request (no lee BD ajena)
- **Agnóstico al backend anfitrión**: toda acción de negocio (catálogo, agenda, pedidos) pasa por un **adaptador de tools HTTP** según contrato OpenAPI
- **Autocontenido**: PostgreSQL propio + migraciones, despliegue con Docker Compose

## 2. Stack

| Componente | Tecnología | Notas |
|---|---|---|
| API | FastAPI (Python) | `app/main.py` |
| Agente / Orquestación | `app/agent.py` | Lógica conversacional, routing, interceptores deterministas |
| Tools / Adaptador | `app/tools.py` | Cliente HTTP hacia adaptador anfitrión + tools propias (GeoLub) |
| Memoria / Embeddings | `app/memory.py`, `app/embeddings.py` | pgvector, embeddings Gemini |
| Configuración | `app/config.py` | Settings con Pydantic |
| Seguridad | `app/security.py` | Bearer token para API |
| BD propia | PostgreSQL 17 + pgvector | Migraciones en `app/migrations/` |

## 3. Diagrama de flujo general

```mermaid
flowchart TD
    A[Cliente WhatsApp/Web] --> B[Backend anfitrión\nLaravel/Chatbot/otro]
    B --> C[POST /chat Agent Kit\nBearer token + tenant context]
    
    C --> D[main.py: ChatRequest validation]
    D --> E[agent.process]
    
    E --> F{Interceptores deterministas}
    F -->|Greet/direct/cart/checkout trigger| G[Respuesta directa sin LLM]
    F -->|Otro caso| H[Construir contexto + memoria]
    
    H --> I[Seleccionar sistema + tools según business_model]
    I --> J[LLM con Function Calling]
    
    J --> K{¿Llama tool?}
    K -->|Sí| L[tools.execute_tool]
    K -->|No| M[Respuesta texto]
    
    L --> N{Tipo de tool}
    N -->|Agenda| O[Adaptador /appointments/*]
    N -->|Catálogo/Pedidos| P[Adaptador /orders/* /catalog/*]
    N -->|GeoLub| Q[API GeoLub externa]
    
    O --> R[Respuesta adaptador]
    P --> R
    Q --> R
    
    R --> S[Procesar resultado]
    S --> T{¿Tool exitoso?}
    T -->|Sí| U[Actualizar carrito/estado + respuesta formateada]
    T -->|No| V[Error amigable]
    
    U --> M
    V --> M
    M --> W[Guardar en memoria + embeddings]
    W --> X[Respuesta a anfitrión]
    X --> B
    B --> A
```

## 4. Flujo de negocio por modelo

### 4.1 Services / Hybrid (Agenda de citas)

```mermaid
sequenceDiagram
    participant U as Usuario
    participant H as Backend anfitrión
    participant A as Agent Kit
    participant AD as Adaptador tools
    
    U->>H: "Quiero agendar cita"
    H->>A: POST /chat {tenant, business_model:'services'...}
    A->>A: Determinar flujo agenda
    A->>AD: get_services_and_staff
    AD-->>A: servicios + staff
    A-->>H: Lista opciones
    H-->>U: Opciones
    
    U->>H: Selecciona servicio/staff/fecha/hora
    H->>A: POST /chat
    A->>AD: check_availability
    AD-->>A: slots disponibles
    A-->>H: Muestra slots
    H-->>U: Slots
    
    U->>H: Elige slot + datos
    H->>A: POST /chat
    A->>AD: create_appointment (POST /tenants/{id}/appointments)
    AD-->>A: appointment creado (PENDING_PAYMENT/CONFIRMED)
    A-->>H: Confirmación + instrucciones pago si aplica
    H-->>U: Confirmación
```

**Estado actual de notificaciones:**
- `create_appointment` delega al adaptador. **El Agent Kit NO envía notificación al dueño**.
- Cualquier aviso (email/WhatsApp al dueño, al cliente) depende 100% de lo que haga el adaptador anfitrión.

### 4.2 Retail / Hybrid (Pedidos/Compra)

```mermaid
sequenceDiagram
    participant U as Usuario
    participant H as Backend anfitrión
    participant A as Agent Kit
    participant AD as Adaptador tools
    
    U->>H: "Quiero comprar X"
    H->>A: POST /chat
    A->>AD: search_catalog
    AD-->>A: productos
    A-->>H: Muestra productos
    H-->>U: Productos
    
    U->>H: "Agrega al carrito" / selecciona
    H->>A: POST /chat
    A->>A: add_to_cart (cache local)
    A-->>H: Carrito actualizado
    H-->>U: Resumen carrito
    
    U->>H: "Finalizar pedido" + datos (nombre, entrega, pago)
    H->>A: POST /chat
    A->>A: Interceptor checkout directo
    A->>AD: checkout_order (POST /tenants/{id}/orders)
    AD-->>A: order creado (PENDING/CONFIRMED)
    A-->>H: Confirmación + código ORD-XXXX + instrucciones pago
    H-->>U: Confirmación con código
```

**Estado actual:**
- Checkout es determinista (sin LLM) cuando hay carrito + datos completos
- Se genera código `ORD-XXXX` desde el adaptador
- **NO hay notificación al dueño desde Agent Kit** - delegada al adaptador

## 5. Análisis de los puntos solicitados

### Punto 1: ¿Cómo informar al dueño cuando se confirma pedido/cita/compra?

**Estado actual:** **NO IMPLEMENTADO en Agent Kit**

- **Citas**: `create_appointment` llama a adaptador. El agente solo formatea respuesta al cliente.
- **Pedidos**: `checkout_order` llama a adaptador. Solo responde con confirmación al cliente.
- **Gestión de pedidos existentes**: `get_order/modify_order/cancel_order` funcionan pero sin notificar.

**Dónde debería ir:**
1. **Opción A (ideal para Agent Kit):** Añadir hook post-tool exitoso. Cuando `create_appointment` o `checkout_order` retorne éxito, Agent Kit podría llamar a un endpoint de notificación del adaptador (nuevo) o directamente enviar notificación.
2. **Opción B (actual):** El adaptador anfitrión ya debe notificar al dueño. Si no lo hace, hay que agregarlo ahí.

**Recomendación:** Verificar qué hace el adaptador real (webganancia/chatbot-whashat/geolub) cuando recibe estas llamadas. Si no notifica, hay dos caminos:
- **En adaptador:** Más natural (tiene contexto negocio completo, puede enviar WhatsApp/email/telegram al dueño)
- **En Agent Kit:** Añadir tool `notify_owner` o notificación automática post-checkout/create_appointment

**Propuesta concreta para Agent Kit:**

```python
# En tools.py después de create_appointment/checkout_order exitoso
# Añadir llamada opcional a /tenants/{tenant_id}/notifications/owner
# con: type, order_id/appointment_id, customer info, summary
```

**Contrato faltante en openapi-agent-tools.yaml:**
```yaml
/tenants/{tenant_id}/notifications/owner:
  post:
    summary: Notificar al dueño del negocio sobre evento
    requestBody:
      type: object
      required: [event_type, summary]
      properties:
        event_type: {enum: [appointment_created, order_created, payment_confirmed]}
        appointment_id: string
        order_id: string
        order_number: string
        customer_name: string
        customer_phone: string
        summary: string
        details: object
```

### Punto 2: Soporte/handoff cuando cliente quiere hablar con humano

**Estado actual:** **NO IMPLEMENTADO**

- No existe detección de intención "hablar con humano/soporte/agente humano"
- No existe tool para derivar
- No existe notificación a equipo de soporte
- Agente siempre intenta resolver con tools/conocimiento propio

**Necesario:**

1. **Detección de intención** en `agent.py` - patrones: "hablar con alguien", "pasar con humano", "soporte", "atención humana", "quiero hablar con una persona", etc.
2. **Tool de handoff**: `request_human_support` que llame al adaptador
3. **Notificación**: Informar al cliente que se derivó y notificar a soporte/dueño
4. **Estado de conversación**: Marcar `handoff_requested` para no seguir respondiendo automáticamente

**Propuesta de implementación:**

**En agent.py - detección:**
```python
_HUMAN_HANDOFF_RE = re.compile(
    r"\b(hablar|pasar|comunicar|atender).*(humano|persona|agente\s+humano)|"
    r"\b(soporte|ayuda.*humano)|\b(no.*bot|quiero.*humano)\b",
    re.I
)
```

**En tools.py - tool:**
```python
async def _request_human_support(tenant_id, args, client, ...):
    payload = {
        "reason": args.get("reason"),
        "customer_phone": customer_phone,
        "conversation_id": conversation_id,
        "summary": args.get("summary"),
        "urgency": "high"
    }
    resp = await client.post(f"/tenants/{tenant_id}/support/handoff", json=payload)
    ...
```

**En adaptador necesario:**
- Endpoint para crear ticket/solicitud de soporte
- Notificación a dueño/equipo (WhatsApp, email, Slack, etc.)
- Respuesta con tiempo estimado o confirmación

### Punto 3: Documento con diagrama de flujo para análisis

**Creado:** `docs/ARQUITECTURA-FLUJO-PARA-ANALISIS.md` (este archivo)

Incluye:
- Visión general, stack
- Diagrama general con Mermaid
- Flujos por modelo de negocio (services/retail)
- Análisis detallado de ambos puntos faltantes
- Recomendaciones concretas de implementación
- Puntos para analizar desde otro ángulo

## 6. Puntos críticos para análisis multi-agente

| Punto | Estado | Impacto | Notas |
|---|---|---|---|
| **Notificación dueño post-pedido/cita** | ❌ Faltante | **ALTO** | Sin esto, dueño no se entera en tiempo real. Depende de que revise panel/adaptador. |
| **Handoff a soporte/humano** | ❌ Faltante | **ALTO** | Cliente insatisfecho queda atrapado con bot. Crítico para ventas piloto. |
| **Delegación 100% a adaptador** | ⚠️ Diseño actual | **MEDIO** | Agent Kit es agnóstico pero carece de hooks/eventos. Podría ser más proactivo. |
| **Interceptores deterministas** | ✅ Bueno | + | Evitan LLM costoso, funcionan bien para checkout. |
| **Multi-tenant por contexto** | ✅ Bueno | + | Diseño correcto para SaaS. |
| **Memoria vectorial** | ✅ Bueno | + | RAG funcional. |

## 7. Recomendaciones inmediatas

### Para habilitar notificaciones al dueño

**Paso 1:** Verificar adaptador actual
```bash
# Revisar qué endpoints tiene el adaptador en host.docker.internal:8080
curl -s http://host.docker.internal:8080/api/v1/tenants/test/health 2>&1 | head -20
# O revisar swagger/openapi del adaptador
```

**Paso 2:** Si adaptador NO notifica, añadir en Agent Kit
- Hook post-éxito en `agent.py` después de `create_appointment`/`checkout_order` exitosos
- Llamar a nuevo endpoint en adaptador: `POST /tenants/{id}/notifications/owner`
- Añadir tool opcional o automático

**Paso 3:** Actualizar contrato `docs/api/openapi-agent-tools.yaml`

### Para habilitar handoff a humano

**Paso 1:** Añadir detección en `agent.py`
```python
# Cerca de otros regex deterministas
_HUMAN_HANDOFF_RE = re.compile(r"\b(pasar.*humano|hablar.*persona|soporte|atención.*humana|transferir.*agente)\b", re.I)
```

**Paso 2:** Añadir tool schema en `tools.py` y dispatcher
**Paso 3:** Añadir endpoint en contrato adaptador
**Paso 4:** Añadir respuesta amigable al cliente
**Paso 5:** Registrar handoff en logs/memoria

## 8. Archivos clave para modificar

| Archivo | Propósito | Cambio necesario |
|---|---|---|
| `app/agent.py` | Orquestación + interceptores | Añadir detección handoff + hook notificaciones |
| `app/tools.py` | Cliente tools | Añadir `_notify_owner`, `_request_human_support` |
| `docs/api/openapi-agent-tools.yaml` | Contrato | Añadir endpoints notificación/handoff |
| `app/main.py` | API | Posiblemente exponer configuración de notificaciones |

## Conclusión

**El proyecto está bien estructurado para piloto de conversación/agenda/pedido, pero le faltan dos piezas críticas para operación real:**

1. **Sistema de notificaciones al dueño** - Sin esto, el negocio no sabe que llegó un pedido/cita hasta que revise manualmente
2. **Sistema de handoff a humano/soporte** - Sin esto, no hay escape cuando el bot no puede resolver

Ambas van de la mano y deberían implementarse juntos. Lo ideal es hacerlo en el **adaptador anfitrión** (donde ya está el negocio), pero Agent Kit necesita **dispararlos** desde los puntos correctos (`checkout_order` exitoso, `create_appointment` exitoso, intención de handoff detectada).

El archivo `ARQUITECTURA-FLUJO-PARA-ANALISIS.md` está listo para que otro agente lo analice desde perspectivas diferentes (seguridad, UX, escalabilidad, etc.).
