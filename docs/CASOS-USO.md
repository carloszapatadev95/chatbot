# Casos de uso — Agent Kit

Índice de los flujos soportados por el agente. Estado derivado del código extraído
(todos existen hoy, aunque acoplados al host). El detalle se documentará en
`CASO-<NOMBRE>.md` a medida que se estabilicen post-desacople.

| # | Caso de uso | Archivo | Estado |
|---|-------------|---------|--------|
| 1 | Conversación por WhatsApp (`/chat`) | `CASO-CHAT.md` (pendiente) | Implementado |
| 2 | Agendamiento de turnos (services/hybrid) | `CASO-AGENDA.md` (pendiente) | Implementado |
| 3 | Compra en retail: catálogo, carrito, checkout, pedido | `CASO-RETAIL.md` (pendiente) | Implementado |
| 4 | KB / FAQ RAG por tenant | `CASO-FAQ-RAG.md` (pendiente) | Implementado |
| 5 | Memoria conversacional vectorial (`/embed`) | `CASO-MEMORIA.md` (pendiente) | Implementado |
| 6 | Configuración del agente por tenant (`/config`) | `CASO-CONFIG.md` (pendiente) | Implementado |
| 7 | Confirmación de pago | `CASO-PAGOS.md` (pendiente) | Implementado |
| 8 | Health / observabilidad | `CASO-HEALTH.md` (pendiente) | Implementado |
| 9 | **Desacople a microservicio autónomo** | [`PLAN-DESACOPLE.md`](./PLAN-DESACOPLE.md) · [`TAREAS-REFACTOR.md`](./TAREAS-REFACTOR.md) | Implementado (4a + 4b + contrato v1) |
| 10 | Adaptador de tools en host nuevo (`web-aceite`) | [`CASO-ADAPTADOR-TOOLS.md`](./CASO-ADAPTADOR-TOOLS.md) | En progreso |
| 11 | **Clonar el Agent Kit en un proyecto nuevo sin correcciones** (contrato + env, cero diffs) | [`PLAN-CLONADO-HOST-NUEVO.md`](./PLAN-CLONADO-HOST-NUEVO.md) | Planeado |
| 12 | **Instalación en un host nuevo (cualquier stack, no solo Laravel)** — receta paso a paso verificada | [`CASO-INSTALACION-HOST-NUEVO.md`](./CASO-INSTALACION-HOST-NUEVO.md) | Documentado |

Estados: `Planeado`, `En progreso`, `Implementado`, `Bloqueado`.
