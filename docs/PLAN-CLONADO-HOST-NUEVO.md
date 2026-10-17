# Plan — Clonar el Agent Kit en un proyecto nuevo sin correcciones

> **Estado:** planeado (derivado del cutover real con `chatbot-whashat`, 2026-10-16).
> **Invariante (la premisa que este plan defiende):** instalar el Agent Kit en un host
> nuevo = **implementar el contrato** (`openapi-agent-tools.yaml`) + **configurar la
> environment** (`.env`) + **provisionar datos** (script). **Cero diffs en `app/`** y cero
> parches en el agente. El agente es producto; el host es adaptador.
> **Contexto:** [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md) ·
> [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) · [`ARQUITECTURA.md`](./ARQUITECTURA.md).

## 1. Revisión — todo lo que hubo que corregir en el cutover real

Fuente: el cutover `chatbot-whashat` → Agent Kit verificado E2E el 2026-10-16. Cada fila
es algo que **no** habría hecho falta si el kit ya fuese "solo contrato + env".

| # | Corrección aplicada | Lado | Causa raíz | Categoría |
|---|---------------------|------|-----------|-----------|
| 1 | `health.py`: `dict_row` + sondear el provider que los tenants usan + probes gratuitos (openai/openrouter/anthropic) | Agent Kit | Bug (`dict(tuple)`) + diseño (sondeaba el provider #1) | **Producto** — ya corregido, falta test |
| 2 | `AgentClient` + job: enviar `tenant` (`timezone`, `business_model`, `slug`, `active_products_count`) | Host (código) | El contrato deja `tenant` **opcional**; el agente degrada a UTC **en silencio** (−4h en horarios) | **Contrato** |
| 3 | `phpunit.xml` del host: pinear `AGENT_URL` (hermeticidad) | Host (tests) | El env real del contenedor filtraba en la suite → fakes sin match → **requests reales** al agente | **Guía** |
| 4 | compose del host: retirar agente embebido, `extra_hosts`, `AGENT_URL` solo por `.env` | Host (ops) | Retiro del embebido | Ops (legítimo: es "environment") |
| 5 | Provisionar tenants a mano: `curl PUT /config/{tenant_id}` por tenant | Ops manual | No existe script de bootstrap | **Producto** |
| 6 | Migrar providers/modelos/keys LLM (`migrate_llm.py` quedó en `/tmp`, fuera del repo) | Ops manual | Importer no productizado | **Producto** |
| 7 | Túnel efímero muerto (quick tunnel de Cloudflare expira "Unauthorized: Tunnel not found") | Ops | Naturaleza efímera + URL caducada silenciosamente | **Guía / prod** |
| 8 | Limpiar BD del agente contaminada por tests del host (tenants de test en `message_embeddings`) | Agent Kit (BD) | Consecuencia de #3 | Guía |
| 9 | `queue:restart` + reload php-fpm: los workers long-running conservaban clases viejas | Host (ops) | PHP no recarga clases en procesos vivos | **Guía** |
| 10 | Gap de sync de config host↔agente (opción D diferida por decisión de producto) | Producto | Propiedad de `ai_agent_configs` partida en dos BDs | Decisión |
| 11 | **FAQs del host nunca migradas al RAG del agente** (verificado 2026-10-16: `faq_entries`/`faq_embeddings` del kit con **0 filas**, mientras el host conserva **30 FAQs reales con sus 30 embeddings** — 10 por tenant). El CRUD del host (`FaqEmbeddingService`) sigue escribiendo SU tabla y llamando a `/embed` del kit, pero el vector queda guardado donde el agente ya no lee. La ruta determinista `faq_direct` (KB, sin LLM) está **muerta en producción** | Ambos | Propiedad de la KB partida: el kit es dueño del RAG pero **no tiene API de gestión de FAQs** (ni endpoint ni contrato) | **Contrato + Producto** |

**Causas estructurales (3):**

1. **Contrato permisivo.** `ChatRequest.tenant` es opcional en `openapi-agent.yaml`
   (`required: [tenant_id, message]`). Un host nuevo que implemente solo el contrato
   literal reproducirá el bug #2 (horarios en UTC) sin ningún error visible.
2. **Bootstrap manual.** Proveedores, modelos, keys y configs por tenant se provisionan a
   mano con curls (o con un importer que quedó fuera del repo). No es reproducible ni
   auditable: es donde nacen los "tantas cosas que corregir".
3. **Residuos identitarios del host original.** El kit arrastra el nombre del anfitrión
   del que nació: `X-Source: laravel-admin` exigido en `PUT /config`, alias
   `LARAVEL_API_URL` en `config.py`, prefijo `whashat:v` en la clave del caché de
   prompts, `CENTRAL_DOMAIN=localhost:8082` en `.env.example`. Un host nuevo en
   Node/FastAPI/lo-que-sea no debería leer "laravel" en el contrato del agente.
4. **KB partida en dos bases.** El agente consulta su propio `faq_entries` +
   `faq_embeddings` (RAG determinista `faq_direct`), pero **no existe API para
   poblarlos**; el host guarda el contenido y los vectores en SUS tablas (30 FAQs
   reales que nadie consulta hoy). Un host nuevo tampoco tendría camino declarativo
   para cargar su base de conocimientos: la KB queda vacía en silencio, igual que el
   timezone en su momento.

## 2. Plan por fases

### Fase A — Contrato endurecido (elimina la causa #2 para siempre)

- [ ] **A1.** `openapi-agent.yaml` **v1.1**: `tenant.timezone` pasa a **requerido** en
  `ChatRequest` (el resto de `tenant` sigue opcional). Versionado según la política del
  contrato (no romper v1: aceptar 90 días sin `timezone` con `WARNING` en logs + contador
  en `/health`, luego `422`).
- [ ] **A2.** Mientras v1 siga vivo: `POST /chat` loguea `WARNING host_sin_timezone` cuando
  `tenant` venga sin `timezone` (hoy falla en silencio — imposible de detectar desde el host).
- [ ] **A3.** `PUT /config/{tenant_id}`: reemplazar la lista cerrada
  `X-Source ∈ {laravel-admin, agent-kit-admin}` por el valor neutro **`agent-kit-admin`**
  (aceptando `laravel-admin` como alias deprecado con `Deprecation` header). Un host nuevo
  nunca debería escribir "laravel" para configurar al agente.
- [ ] **A4.** **API de KB/FAQs en el contrato v1.1**: CRUD por tenant en
  `openapi-agent.yaml` (p.ej. `GET/PUT/DELETE /config/{tenant_id}/faqs`, upsert por
  `question`). El kit computa y guarda el embedding en SU BD reusando su propio
  pipeline (`generate_embedding`, task `RETRIEVAL_DOCUMENT`); el host solo envía
  texto — deja de llamar `/embed` y de guardar vectores que nadie lee. Es la misma
  inversión de dependencia que ya funcionó para tools y config.
- [ ] **DoD:** un host que implemente el contrato al pie de la letra NO puede reproducir
  ni el bug de zona horaria ni la **KB vacía**; el contrato es auto-suficiente sin leer
  código del agente.

### Fase B — Bootstrap reproducible (elimina los pasos manuales #5/#6)

- [ ] **B1.** `scripts/bootstrap_host.py` en el repo: dado un archivo declarativo
  (`bootstrap.yaml` con providers, models, keys y tenants) → crea/actualiza todo vía
  `/admin/llm/*` y `/config/*`. Idempotente (re-ejecutable), con dry-run y resumen.
- [ ] **B2.** Promover el importer de LLM de `/tmp` a `scripts/import_llm.py` (genérico:
  JSON/SQL del host → registro propio del agente). Documentado en la guía.
- [ ] **B3.** `bootstrap.yaml.example` con la forma canónica (openrouter/openai/anthropic/
  gemini + tenant con `llm_model_id`).
- [x] **B4.** `scripts/import_faqs.py` + `scripts/faq_import_worker.py`: importa la KB
  del host (tinker → JSON → pipeline de embeddings del kit) con upsert idempotente por
  `(tenant_id, question)`. **Ejecutado 2026-10-17**: 30 FAQs × 3 tenants, 30 embeddings
  regenerados, re-run sin duplicados. Verificado en vivo: `route=faq_direct sim=1.000
  sin_LLM=True` (respuesta textual de la KB, cero tokens de LLM) y degradación correcta
  de baja similitud (`FAQ_CONTEXT sim=0.579` → LLM).
- [ ] **DoD:** provisionar un host nuevo = 1 comando + 1 YAML (config, LLM **y KB**).
  Nada de curls a mano.

### Fase C — Des-whashat-ización (el kit es producto neutro)

- [ ] **C1.** `app/agent.py` (cache de prompts): prefijo `whashat:v{version}` →
  `agent-kit:v{version}` (invalidación de cache inocua: se regenera en frío).
- [ ] **C2.** Comentarios `whashat-guardian R9` → regla neutra (`regla anti-bucle R9`);
  revisar ejemplos de dominio ("aceite") en prompts: se dejan **solo** si son útiles como
  ejemplo de retail/services (son ilustrativos, no datos del host).
- [ ] **C3.** `app/llm_crypto.py` + `provider_keys.py`: decidir el destino del descifrado
  legado Laravel (`LARAVEL_APP_KEY`, con bug latente documentado en CBC). Propuesta:
  moverlo a `app/legacy/laravel_keys.py` con test fixeado y doc "solo migración de keys
  de un host Laravel"; el path de producción del kit queda 100% `agent:v1:` (Fernet).
- [ ] **C4.** `config.py`: eliminar el alias `LARAVEL_API_URL` (solo `AGENT_TOOL_BASE_URL`);
  y `.env.example`: `CENTRAL_DOMAIN=localhost` genérico (hoy `localhost:8082`, puerto
  del host viejo).
- [ ] **DoD:** `grep -ri "laravel\|whashat" app/ .env.example docs/api/` solo devuelve
  hits de documentación histórica/ADR, nunca código activo ni contratos vigentes.

### Fase D — Verificación de clonado (que "funciona" no dependa de mí)

- [ ] **D1.** Suite de **conformance** del adaptador host: runner de
  `schemathesis` contra `openapi-agent-tools.yaml` parametrizable por `base_url` +
  token (el host nuevo la apunta a su API y sabe en minutos si cumple el contrato).
  Hoy el DoD de `CASO-ADAPTADOR-TOOLS` lo exige pero no existe.
- [ ] **D2.** Test de regresión de `health.py` (selección de provider por uso real de
  tenants + probe por tipo de provider). Hoy solo se testea la forma del payload.
- [ ] **D4.** Test del camino determinista `faq_direct` (KB real → embedding → sim ≥ 0.85
  → respuesta **sin LLM**) y cobertura de la API de FAQs en el runner de conformance.
  La regresión #11 fue invisible justamente porque no existe este test.
- [x] **D5.** **FAQ matching tolerante a tildes/redacción** — HECHO 2026-10-17.
  Evidencia real: *"cual es tu horario de atencion"* (WhatsApp sin tildes) daba
  `sim=0.786 < 0.85` → LLM; ahora el pre-check difuso sobre texto **normalizado**
  (`app/faq_text.py`: casefold, sin tildes ni puntuación) lo responde textual
  gratis (`route=faq_direct via=str sim=0.933 sin_LLM=True`), y las paráfrasis flojas
  también (*"cuanto dura la consulta"* → `via=str sim=0.936`). El umbral semántico
  NO se bajó (0.85 en ambos comparadores); el importador re-embedea la KB ya
  normalizada (mismo espacio vectorial que las queries). Preguntas distintas siguen
  cayendo a su ruta correcta (*"puedo pagar con paypal"* → `payment_methods_info`).
  Tests: 754 passed (11 nuevos).
- [x] **D3.** `docs/CASO-INSTALACION-HOST-NUEVO.md`: la receta **exacta** verificada en
  este cutover — HECHO 2026-10-17. Fases 0–7 (kit, red, env, provisión con los curls
  reales, contrato, cliente /chat, canal WhatsApp, higiene), checklist de verificación
  ejecutable, tabla "¿y si NO es Laravel?" y fricción conocida HOY vs roadmap P0. Pasos
  verificados antes de documentarse: `X-Source: agent-kit-admin` (host no-Laravel) e
  `import_faqs.py --in faqs.json` (camino agnóstico, 30/30).
- [ ] **DoD:** un ingeniero que NUNCA vio este proyecto clona el repo y levanta un host
  nuevo siguiendo solo `docs/` — sin chat de soporte.

### Fase E — Decisiones de producto pendientes (requieren tu visto)

- [ ] **E1.** Sync de config **y ciclo de vida de FAQs** host↔agente (opción **D**
  diferida). Con la API de A4, el push natural es que el CRUD del host
  (`FaqEmbeddingService`) escriba en la API del kit en vez de en su tabla local.
  **Mientras tanto:** toda edición de FAQs en el panel requiere re-ejecutar el import
  (B4) o la KB del agente queda desactualizada.
- [ ] **E2.** Named tunnel + dominio para producción (quick tunnels expiran; el cutover
  lo sufrió en vivo).
- [ ] **E3.** Política de deprecación v1 → v1.1 del contrato (ventana + `/health` exponiendo
  `hosts_sin_timezone`).

## 3. Flujo de clonado objetivo

```mermaid
flowchart LR
    subgraph HOST_NUEVO[Host nuevo - cualquier stack]
        A1[Implementa las 18 ops<br/>del contrato v1]
        A2[.env:<br/>AGENT_API_TOKEN,<br/>AGENT_TOOL_BASE_URL]
        A3[Conformance D1<br/>schemathesis PASS]
    end
    subgraph AGENT_KIT[Agent Kit - cero diffs]
        B1[compose up<br/>+ bootstrap.yaml]
        B2[Proveedor + keys<br/>cifradas agent:v1]
        B3[Config + KB por tenant<br/>PUT /config · faqs]
    end
    A3 --> C1{Conformance<br/>PASS?}
    C1 -- No --> A1
    C1 -- Sí --> D1[Smoke /chat con<br/>tenant.timezone]
    D1 --> D2[E2E real por el canal<br/>del host - ej. WhatsApp]
    D2 --> E((Producción))
    A2 -. Bearer compartido .-> B3
    B1 --> B2 --> B3
    B3 -. tools Bearer .-> A1
```

## 4. La lección del timezone (por qué el contrato debe exigirlo)

```mermaid
sequenceDiagram
    participant H as Host nuevo (solo contrato)
    participant A as Agent Kit
    H->>A: POST /chat (sin tenant.timezone — contrato lo permite)
    A->>A: config.tenant_timezone = UTC (silencioso)
    A-->>H: "Tienes turno a las 01:00 PM"
    Note over H,A: La BD guarda 13:00+00 = 09:00 America/Caracas.<br/>Nadie falla: el cliente simplemente recibe<br/>una hora corrida. Bug invisible.
    H->>A: POST /chat (con tenant.timezone — v1.1 lo exige)
    A-->>H: "Tienes turno a las 09:00 AM" ✔
```

## 5. Prioridades

| Prioridad | Ítems | Por qué primero |
|-----------|-------|-----------------|
| **P0** — sin esto, un clon nuevo vuelve a fallar (y **#11 sigue roto en producción**) | A1, A2, A3, **A4**, B1, B2, B3, **B4**, D3 | Son las causas directas de #2, #5, #6 y de la **regresión viva #11** (FAQ RAG inerte: 30 FAQs reales que el agente no ve) |
| **P1** — neutralidad y verificación | C1–C4, D1, D2, **D4** | Evitan fricción identitaria y "funciona porque yo lo probé" |
| **P2** — madurez | E1, E2, E3 | Decisiones de producto con ventana de gracia |

> **Hotfix opcional inmediato para #11** (sin código): copia única DB→DB de las 30 FAQs +
> 30 embeddings del host al kit (vectores del mismo modelo, migran tal cual). Revive el
> FAQ RAG hoy, pero **no** arregla el ciclo de vida: cada edición de FAQs en el panel del
> host vuelve a quedar desincronizada hasta que existan A4 + push (E1).

## 6. Referencias

| Recurso | Uso |
|---------|-----|
| [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md) | Guía del adaptador (18 ops, DoD, riesgos §14) |
| [`api/openapi-agent.yaml`](../docs/api/openapi-agent.yaml) · [`api/openapi-agent-tools.yaml`](../docs/api/openapi-agent-tools.yaml) | Contratos vigentes (v1) |
| [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) | Fases del desacople (contexto del cutover) |
| [`ARQUITECTURA.md`](./ARQUITECTURA.md) | ADRs (ADR-09 multi-provider, ADR-10 motor calendario) |
