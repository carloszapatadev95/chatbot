from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TOOLS_SCHEMA MAESTRO
# ---------------------------------------------------------------------------
# Un único catálogo de 8 tools: 5 de AGENDA (citas) + 3 de E-COMMERCE (venta).
# El lang (o agente) NO dedica rubro por keywords: `schemas_for_business_model`
# filtra qué tools se exponen al LLM según `business_model` del tenant
# ('services' → solo citas, 'retail' → solo e-commerce, 'hybrid' → todas).
# Los guards anti-alucinación viven en agent.py: un tool call solo se ejecuta
# si sus datos provienen de resultados REALES (slots de check_availability,
# productos/precios de search_catalog).

TOOLS_SCHEMA: list[dict] = [
    {
        "function_declarations": [
            # ------------------------- MUNDO AGENDA -------------------------
            {
                "name": "get_services_and_staff",
                "description": (
                    "Obtiene los servicios y profesionales REALES del negocio "
                    "(nombre, duración, precio y profesionales disponibles). "
                    "Usa esta tool AL INICIO de cualquier flujo de reserva, o cuando "
                    "el cliente pregunte por los servicios o quien atiende."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
            {
                "name": "check_availability",
                "description": (
                    "Obtiene los HORARIOS LIBRES REALES para un servicio en una fecha. "
                    "Debes llamar ANTES de agendar (create_appointment) o reagendar "
                    "(reschedule_or_cancel_appointment): el slot elegido DEBE salir "
                    "del resultado real de esta tool."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": {
                            "type": "string",
                            "description": "ID del servicio devuelto por get_services_and_staff.",
                        },
                        "date": {
                            "type": "string",
                            "description": "Fecha en formato YYYY-MM-DD en la zona horaria del negocio.",
                        },
                        "staff_id": {
                            "type": "string",
                            "description": "ID opcional del profesional devuelto por get_services_and_staff.",
                        },
                    },
                    "required": ["service_id", "date"],
                },
            },
            {
                "name": "create_appointment",
                "description": (
                    "AGENDA una cita real en el sistema. SOLO es válido si datetime_start "
                    "corresponde exactamente a un slot real devuelto por check_availability. "
                    "Al confirmar, devuelve el id de la cita y el estado PENDING_PAYMENT/CONFIRMED."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_name": {
                            "type": "string",
                            "description": "Nombre del cliente que agenda.",
                        },
                        "service_id": {
                            "type": "string",
                            "description": "ID del servicio devuelto por get_services_and_staff.",
                        },
                        "staff_id": {
                            "type": "string",
                            "description": "ID del profesional devuelto por get_services_and_staff.",
                        },
                        "datetime_start": {
                            "type": "string",
                            "description": "Inicio de la cita en ISO 8601, EXACTA a un slot real de check_availability.",
                        },
                        "notes": {
                            "type": "string",
                            "description": "Notas opcionales del paciente.",
                        },
                        "urgency_level": {
                            "type": "string",
                            "enum": ["NORMAL", "HIGH", "EMERGENCY"],
                            "description": "Nivel de urgencia, opcional (por defecto NORMAL).",
                        },
                    },
                    "required": ["customer_name", "service_id", "staff_id", "datetime_start"],
                },
            },
            {
                "name": "get_customer_appointments",
                "description": (
                    "Lista las citas del cliente en el sistema (historial o próximas). "
                    "Usa esta tool cuando el cliente pregunte '¿cuándo tengo mi cita?', "
                    "'ver mis citas', etc. El teléfono del cliente se toma del request."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "future_only": {
                            "type": "boolean",
                            "description": "Solo citas futuras (true) o todo el historial (false). Por defecto historial.",
                        },
                        "status": {
                            "type": "string",
                            "description": "Filtro opcional de estados (PENDING_PAYMENT, CONFIRMED, CANCELLED, ...) separados por coma.",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "reschedule_or_cancel_appointment",
                "description": (
                    "REAGENDA o CANCELA una cita existente del cliente. Para REAGENDAR, "
                    "new_datetime_start DEBE ser un slot real de check_availability. "
                    "Para CANCELAR basta con appointment_id y action=CANCEL."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "appointment_id": {
                            "type": "string",
                            "description": "ID de la cita (puede venir de get_customer_appointments).",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["RESCHEDULE", "CANCEL"],
                            "description": "RESCHEDULE para reagendar, CANCEL para cancelar.",
                        },
                        "new_datetime_start": {
                            "type": "string",
                            "description": "OBLIGATORIO si action=RESCHEDULE: ISO 8601 de un slot real de check_availability.",
                        },
                        "new_staff_id": {
                            "type": "string",
                            "description": "Profesional opcional en REAGENDAR.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Motivo de la cancelación (opcional).",
                        },
                    },
                    "required": ["appointment_id", "action"],
                },
            },
            {
                "name": "confirm_payment",
                "description": (
                    "Registra el COMPROBANTE/REFERENCIA del pago de seña de la cita "
                    "pendiente (PENDING_PAYMENT). Usa esta tool cuando el cliente diga "
                    "que ya realizó el pago de la seña (Pago Móvil/Zelle/transferencia/ "
                    "efectivo) y proporcione la REFERENCIA numérica del comprobante. "
                    "SOLO aplica si la última cita del cliente está pendiente de pago; "
                    "la referencia queda guardada para que el negocio la verifique "
                    "manualmente. Si el cliente pregunta por lo que quedó pendiente de "
                    "pago sin haber pagado aún, usa get_customer_appointments."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reference": {
                            "type": "string",
                            "description": "Referencia/comprobante del pago que dio el cliente (últimos dígitos de la referencia o código del banco).",
                        },
                        "payment_method": {
                            "type": "string",
                            "enum": ["PAGO_MOVIL", "ZELLE", "TRANSFERENCIA", "EFECTIVO"],
                            "description": "Método de pago que el cliente dice haber usado (opcional).",
                        },
                    },
                    "required": ["reference"],
                },
            },
            {
                "name": "change_appointment_service",
                "description": (
                    "CAMBIA el servicio de una cita existente (CONFIRMED o PENDING_PAYMENT) "
                    "sin modificar fecha/hora ni profesional. Usa cuando el cliente quiere "
                    "cambiar el servicio de una cita ya agendada (ej. 'cambiar mi cita 555123 a "
                    "Limpieza Dental'). El appointment_id y el service_id DEBEN venir de "
                    "resultados REALES de get_customer_appointments y get_services_and_staff. "
                    "Nunca inventes IDs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "appointment_id": {
                            "type": "string",
                            "description": "ID de la cita (UUID, de get_customer_appointments).",
                        },
                        "service_id": {
                            "type": "string",
                            "description": "ID del nuevo servicio (de get_services_and_staff).",
                        },
                    },
                    "required": ["appointment_id", "service_id"],
                },
            },
            # ------------------------- MUNDO E-COMMERCE ---------------------
            {
                "name": "search_catalog",
                "description": (
                    "Busca productos en el catálogo del negocio (búsqueda semántica). "
                    "Usa esta tool SIEMPRE que el cliente nombre, pregunte o pida "
                    "cualquier producto, quiera saber su precio o existencia, o "
                    "pregunte qué vende el negocio. Devuelve productos con id, nombre, "
                    "precio y disponibilidad REALES.\n"
                    "IMPORTANTE: si el cliente pregunta por el catálogo completo o "
                    "'qué venden' (no por un producto concreto), OMITE query_text "
                    "(déjalo vacío o no lo envíes) para recibir TODOS los productos "
                    "activos. NO inventes términos parciales ('aceite', 'productos', "
                    "'frenos') para listar todo: eso devuelve solo un subconjunto."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_text": {
                            "type": "string",
                            "description": (
                                "Opcional. Producto o categoría concreta que pide el "
                                "cliente (ej. 'aceite 15w40', 'filtro'). Si se omite o "
                                "queda vacío, devuelve TODOS los productos activos "
                                "(request de catálogo completo)."
                            ),
                        },
                        "brand": {
                            "type": "string",
                            "description": "Filtra por marca (ej. Zenith, LMV, WIX). Opcional.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Categoría opcional para filtrar el catálogo.",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "add_to_cart",
                "description": (
                    "Agrega un producto O UN COMBO al carrito del cliente (en memoria). "
                    "Usa esta tool SOLO con los ids y precios EXACTOS que devolvió "
                    "search_catalog. Nunca inventes ids ni precios. Si el cliente pide un "
                    "combo y no ha dicho el modelo de su vehículo, PREGUNTA PRIMERO el modelo "
                    "y luego llama a esta tool con combo_id + selected_filter_product_id. "
                    "NUNCA armes un combo sumando productos por separado: usa combo_id. "
                    "Devuelve el estado actual del carrito (items, total y monto)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "combo_id": {
                            "type": "string",
                            "description": (
                                "ID del combo devuelto por search_catalog. Si viene, el "
                                "producto se agrega como COMBO (precio fijo) y "
                                "selected_filter_product_id es obligatorio."
                            ),
                        },
                        "selected_filter_product_id": {
                            "type": "string",
                            "description": (
                                "ID del filtro compatible elegido para el vehículo del "
                                "cliente (debe estar en compatible_filters del combo)."
                            ),
                        },
                        "product_id": {
                            "type": "string",
                            "description": "ID exacto del producto devuelto por search_catalog (solo si NO es combo).",
                        },
                        "product_name": {
                            "type": "string",
                            "description": "Nombre exacto del producto devuelto por search_catalog.",
                        },
                        "quantity": {
                            "type": "integer",
                            "description": "Cantidad deseada (mínimo 1).",
                        },
                        "price": {
                            "type": "number",
                            "description": "Precio EXACTO devuelto por search_catalog. NUNCA inventar.",
                        },
                        "notes": {
                            "type": "string",
                            "description": "Notas opcionales del producto (ej: sin cebolla, color, talla).",
                        },
                    },
                    "required": ["quantity"],
                },
            },
            {
                "name": "checkout_order",
                "description": (
                    "Finaliza el pedido del cliente: crea la orden en Laravel con los "
                    "items del carrito, los datos del cliente y el método de pago. Usa "
                    "esta tool cuando el cliente confirme que quiere finalizar/solicitar "
                    "su pedido. Tras el éxito, la orden queda creada y el carrito se vacía."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_name": {
                            "type": "string",
                            "description": "Nombre completo del cliente.",
                        },
                        "delivery_address": {
                            "type": "string",
                            "description": "Dirección de entrega del pedido. Usa 'PICKUP' si el cliente retira en el local.",
                        },
                        "payment_method": {
                            "type": "string",
                            "enum": ["PAGO_MOVIL", "ZELLE", "EFECTIVO"],
                            "description": "Método de pago: PAGO_MOVIL, ZELLE o EFECTIVO.",
                        },
                        "with_invoice": {
                            "type": "boolean",
                            "description": (
                                "true SOLO si el cliente pide FACTURA: agrega el IVA (16%) al "
                                "total. Por defecto false (sin factura)."
                            ),
                        },
                    },
                    "required": ["customer_name", "delivery_address", "payment_method"],
                },
            },
            {
                "name": "get_order",
                "description": (
                    "Consultar el estado y los detalles de UN pedido existente por su "
                    "código ORD-XXXX (el cliente lo recibió en su confirmación al "
                    "comprar, p.ej. ORD-0001). Devuelve estado (PENDIENTE/PAGADO/"
                    "CANCELADO), items, total, pago, forma de entrega y vencimiento. "
                    "Usa esta tool cuando el cliente pregunte por su pedido, su "
                    "estado, seguimiento o 'qué pasó' con su compra."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_number": {
                            "type": "string",
                            "description": "Código del pedido (ORD-XXXX) tal como lo dio el cliente.",
                        },
                    },
                    "required": ["order_number"],
                },
            },
            {
                "name": "modify_order",
                "description": (
                    "Modifica UN pedido que SIGUE PENDIENTE (PENDING, primeras 24h): "
                    "agrega productos (add_items) o retira productos (remove_items). "
                    "Solo los pedidos PENDING son modificables. Si el pedido ya fue "
                    "PAGADO/BLOQUEADO/CANCELADO, la tool devuelve 409 order_not_modifiable "
                    "y NO se cambia nada."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_number": {
                            "type": "string",
                            "description": "Código del pedido (ORD-XXXX).",
                        },
                        "add_items": {
                            "type": "array",
                            "description": "Productos a AGREGAR. product_id y price NUNCA inventados: salen del catálogo real de search_catalog.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "product_id": {
                                        "type": "string",
                                        "description": "ID exacto devuelto por search_catalog.",
                                    },
                                    "quantity": {"type": "integer", "description": "Cantidad a agregar (mínimo 1)."},
                                    "notes": {"type": "string", "description": "Notas opcionales del producto."},
                                },
                                "required": ["product_id", "quantity"],
                            },
                        },
                        "remove_items": {
                            "type": "array",
                            "description": "product_id de los productos a retirar del pedido.",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["order_number"],
                },
            },
            {
                "name": "cancel_order",
                "description": (
                    "Cancela UN pedido que SIGUE PENDIENTE (PENDING, primeras 24h): "
                    "anula la orden y devuelve el inventario. SOLO los PENDING se "
                    "pueden cancelar; un pedido PAGADO/LOCKED/CANCELADO devuelve 409 "
                    "order_not_modifiable. Usa esta tool con el código ORD-XXXX que "
                    "el cliente ve en su confirmación."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_number": {
                            "type": "string",
                            "description": "Código del pedido (ORD-XXXX).",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Motivo de la cancelación (opcional).",
                        },
                    },
                    "required": ["order_number"],
                },
            },
            {
                "name": "get_customer_orders",
                "description": (
                    "Listar el HISTORIAL de pedidos del cliente actual (los que hizo "
                    "desde este mismo número de WhatsApp) SIN necesidad de código "
                    "ORD-XXXX. Úsala cuando el cliente pregunte 'qué pedidos tengo', "
                    "'mis compras', 'dónde está mi pedido' o similar sin dar el código. "
                    "Solo devuelve los pedidos del cliente identificado por su teléfono."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Máximo de pedidos a listar (últimos primero). Default 10.",
                        },
                    },
                },
            },
            # ---------------- INTELIGENCIA GEOLUB (solo allowlist) -------
            # Se añaden al schema del LLM únicamente cuando el tenant está
            # en GEO_LUB_TENANTS: el resto de tenants jamás las ve (R1).
            {
                "name": "search_lubricant_market",
                "description": (
                    "Busca en el mapa REAL de competidores del mercado de lubricantes: "
                    "qué locales venden una marca, su abastecimiento, nivel de precios, "
                    "dirección, teléfono y ventas estimadas del local. Úsala cuando el "
                    "usuario pregunte dónde consigue una marca, qué locales la venden, "
                    "si hay escasez, o datos de un competidor concreto (en ese caso usa "
                    "el parámetro name con el nombre del local)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "brand": {
                            "type": "string",
                            "description": (
                                "Marca opcional a filtrar (ej. Mobil, Shell, PDV, "
                                "Castrol, Total). Sin marca, devuelve todos los locales."
                            ),
                        },
                        "stock_status": {
                            "type": "string",
                            "enum": ["Abastecido", "Escasez", "Sin stock de marcas líderes"],
                            "description": "Filtro opcional por estado de abastecimiento del local.",
                        },
                        "name": {
                            "type": "string",
                            "description": (
                                "Nombre (o parte del nombre) de un competidor concreto. "
                                "Úsalo cuando el usuario pregunte por un local específico "
                                "(ej. '¿cuánto vende X?') para recibir solo ese local con "
                                "sus ventas estimadas."
                            ),
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "get_lubricant_market_analytics",
                "description": (
                    "Resumen del mercado de lubricantes: participación de marcas, "
                    "dominantes en vitrina, estructura del canal, abastecimiento, "
                    "precios promedio por marca y top locales por ventas estimadas. "
                    "Úsala para preguntas amplias sobre el mercado o el negocio."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        ],
    },
]

# ---------------------------------------------------------------------------
# Tools de GeoLub (inteligencia de mercado) — NO son tools del anfitrión:
# se consumen DIRECTO desde la API v1 de GeoLub (Bearer token propio) y solo
# se exponen a los tenants del allowlist (R1: nunca a todos los tenants).
# ---------------------------------------------------------------------------
GEOLUB_TOOL_NAMES: tuple[str, ...] = (
    "search_lubricant_market",
    "get_lubricant_market_analytics",
)


def geolub_enabled_for_tenant(settings, tenant_id: str | None) -> bool:
    """True si GeoLub está configurado (token) y el tenant está en el allowlist.

    El allowlist (settings.geolub_tenants) es una lista de ids separados por
    coma. Sin token o sin allowlist, ninguna conversación ve las tools.
    """
    token = (getattr(settings, "geolub_api_token", "") or "").strip()
    if not token or not tenant_id:
        return False
    allow = {
        t.strip()
        for t in (getattr(settings, "geolub_tenants", "") or "").split(",")
        if t.strip()
    }
    return tenant_id in allow

# Qué tools se exponen por modelo de negocio. La autoridad es `business_model`
# del tenant (columna de la BD), NO el contenido del mensaje del cliente.
BUSINESS_MODEL_TOOLS: dict[str, list[str]] = {
    "services": [
        "get_services_and_staff",
        "check_availability",
        "create_appointment",
        "get_customer_appointments",
        "reschedule_or_cancel_appointment",
        "change_appointment_service",
        "confirm_payment",
    ],
    "retail": [
        "search_catalog",
        "add_to_cart",
        "checkout_order",
        "get_order",
        "modify_order",
        "cancel_order",
        "get_customer_orders",
    ],
    "hybrid": [
        "get_services_and_staff",
        "check_availability",
        "create_appointment",
        "get_customer_appointments",
        "reschedule_or_cancel_appointment",
        "change_appointment_service",
        "confirm_payment",
        "search_catalog",
        "add_to_cart",
        "checkout_order",
        "get_order",
        "modify_order",
        "cancel_order",
        "get_customer_orders",
    ],
}

VALID_BUSINESS_MODELS = tuple(BUSINESS_MODEL_TOOLS.keys())


def schemas_for_business_model(
    business_model: str | None, geolub_enabled: bool = False
) -> list[dict]:
    """Devuelve el TOOLS_SCHEMA filtrado al modelo de negocio del tenant.

    'services' → 5 tools de agenda; 'retail' → 7 tools de venta;
    'hybrid' → todas. Cualquier valor desconocido cae a 'services' (defensivo).

    Las tools de GeoLub (inteligencia de mercado) son ORTOGONALES al modelo
    de negocio: se añaden SOLO si geolub_enabled (tenant del allowlist), a
    cualquiera de los tres modelos.
    """
    bm = (business_model or "services").lower()
    names = BUSINESS_MODEL_TOOLS.get(bm, BUSINESS_MODEL_TOOLS["services"])
    decls = [
        fn
        for fn in TOOLS_SCHEMA[0].get("function_declarations", [])
        if fn.get("name") in names
    ]
    if geolub_enabled:
        decls.extend(
            fn
            for fn in TOOLS_SCHEMA[0].get("function_declarations", [])
            if fn.get("name") in GEOLUB_TOOL_NAMES
        )
    return [{"function_declarations": decls}]


# ---------------------------------------------------------------------------
# Cache de carrito (in-memory, TTL 30 min)
# ---------------------------------------------------------------------------
# Estructura:
#   _CART_CACHE[conversation_id] = {
#       "items": [{"product_id", "name", "quantity", "price", "notes"}],
#       "tenant_id": ...,
#       "products": [...],      # últimos resultados de search_catalog (guard de precios)
#       "ts": float,
#   }

_CART_CACHE: dict[str, dict] = {}
_CART_CACHE_TTL = 900  # 15 min (menos residuos entre pruebas)

# Anti-duplicado entre turnos: evita que un mismo producto se sume dos veces
# por un doble "si" o por pending-flow + LLM en el mismo turno. Mapea
# conversation_id -> (product_id, notes, timestamp). Si el mismo producto se
# agrega dentro de la ventana, NO se acumula (se devuelve el carrito intacto).
_LAST_ADD_CACHE: dict[str, tuple] = {}
_LAST_ADD_WINDOW = 10.0  # segundos

_PAYMENT_METHODS = ("PAGO_MOVIL", "ZELLE", "EFECTIVO")

_URGENCY_LEVELS = ("NORMAL", "HIGH", "EMERGENCY")

_APPOINTMENT_ACTIONS = ("RESCHEDULE", "CANCEL")

# ---------------------------------------------------------------------------
# Cache de SLOTS (huecos reales devueltos por check_availability, TTL 30 min)
# ---------------------------------------------------------------------------
# El guard anti-alucinación de hora exige que create_appointment /
# reschedule_or_cancel_appointment usen un datetime_start que check_availability
# haya devuelto REALMENTE en esta conversación. Sin esto el LLM inventa horas.
_SLOT_CACHE: dict[str, dict] = {}
# TTL 6h: el cliente puede elegir un número de la lista MUCHO después de que
# el modelo la mostró (bugs reales con TTL 30 min: una selección 33 min después
# del check_availability caía al LLM y se perdía el flujo). El Slot Guard y el
# 409 booking-conflict siguen protegiendo contra slots que entre tanto se ocupen.
_SLOT_CACHE_TTL = 6 * 60 * 60  # 6 horas

_SLOT_MATCH_TOLERANCE_SECONDS = 90


# ---------------------------------------------------------------------------
# Cache de SERVICIOS consultados (id → nombre) para la continuidad de servicio
# ---------------------------------------------------------------------------
# El guard de continuidad de servicio necesita saber si el cliente pide
# EXPLÍCITAMENTE otro servicio por su NOMBRE ("quiero cambio de aceite") antes
# de permitir que check_availability cambie de service_id tras un fallo de slot.
# Se llena con el resultado REAL de get_services_and_staff, igual que el
# catálogo de productos se llena con search_catalog.
_SERVICES_CACHE: dict[str, dict] = {}
_SERVICES_CACHE_TTL = 6 * 60 * 60  # 6 horas (mismo criterio que _SLOT_CACHE)


def store_services_cache(
    conversation_id: str | None,
    tenant_id: str,
    services: list[dict],
) -> None:
    """Guarda la lista de servicios REALES (ids + nombres) devueltos por
    get_services_and_staff, para detectar re-consultas de disponibilidad que
    cambian de servicio por error del modelo."""
    if not conversation_id:
        return
    _SERVICES_CACHE[conversation_id] = {
        "tenant_id": tenant_id,
        "services": [
            {
                "id": str(s.get("id") or ""),
                "name": str(s.get("name") or s.get("service_name") or ""),
            }
            for s in services or []
            if s.get("id")
        ],
        "ts": time.time(),
    }


def get_cached_services(conversation_id: str | None) -> list[dict]:
    """Última lista de servicios REALES conocidos en la conversación."""
    if not conversation_id:
        return []
    entry = _SERVICES_CACHE.get(conversation_id)
    if not entry:
        return []
    if time.time() - entry.get("ts", 0) > _SERVICES_CACHE_TTL:
        _SERVICES_CACHE.pop(conversation_id, None)
        return []
    return entry.get("services") or []


def clear_services_cache(conversation_id: str | None) -> None:
    if conversation_id:
        _SERVICES_CACHE.pop(conversation_id, None)


def _now_ts() -> float:
    return time.time()


# ---------------------------------------------------------------------------
# Helpers de tiempo (slots)
# ---------------------------------------------------------------------------
def _parse_iso_utc(value: str) -> float | None:
    """Convierte un ISO 8601 (con o sin offset) a epoch UTC. None si no parsea."""
    try:
        dt = _iso_to_dt(value)
        return dt.timestamp() if dt else None
    except Exception:
        return None


def _iso_to_dt(value: str):
    from datetime import datetime, timezone

    text = (value or "").strip()
    if not text:
        return None
    try:
        # Con offset/UTC (ej: 2026-09-10T14:00:00-04:00 o …Z)
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            # Solo fecha+hora sin tz → tratar como UTC (defensivo)
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _normalized_iso(value: str) -> str | None:
    dt = _iso_to_dt(value)
    if dt is None:
        return None
    return dt.astimezone(timezone_utc()).strftime("%Y-%m-%dT%H:%M:%SZ")


def timezone_utc():
    from datetime import timezone

    return timezone.utc


def _friendly_local_time(start_time: str, tenant_tz: str) -> str:
    """Convierte el start_time (ISO 8601, normalmente UTC Z) a la hora LOCAL
    del tenant en formato '02:15 PM'. Es SOLO presentación: el slot original no
    se toca (el cache sigue trabajando en UTC). Defensivo: si no se puede
    convertir devuelve el valor original en lugar de romper la tool."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    try:
        dt = datetime.fromisoformat((start_time or "").strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone_utc())
    except ValueError:
        return start_time or ""
    try:
        tz = ZoneInfo(tenant_tz or "UTC")
    except Exception:
        tz = ZoneInfo("UTC")
    return dt.astimezone(tz).strftime("%I:%M %p")


# ---------------------------------------------------------------------------
# API del cache de slots
# ---------------------------------------------------------------------------
def store_slots(
    conversation_id: str | None,
    tenant_id: str,
    service_id: str | None,
    staff_id: str | None,
    date: str | None,
    slots: list[dict],
) -> None:
    """Guarda los huecos REALES devueltos por check_availability como únicos
    horarios validables para agendar en esta conversación."""
    if not conversation_id:
        return
    now = _now_ts()
    normalized: list[dict] = []
    for slot in slots or []:
        start = _normalized_iso(str(slot.get("start_time") or ""))
        if not start:
            continue
        normalized.append({
            "service_id": service_id,
            "staff_id": str(slot.get("staff_id") or staff_id or ""),
            "staff_name": str(slot.get("staff_name") or ""),
            "start_time": start,
            "end_time": _normalized_iso(str(slot.get("end_time") or "")),
        })
    # Orden cronológico ASC en UTC: check_availability devuelve los slots
    # agrupados por staff (p.ej. 6 de Mec. Torres + 8 de Mec. Ríos) y el LLM los
    # lista al humano intercalando staff según la hora mostrada ("08:40 T.,
    # 08:55 R., 09:40 T., 09:55 R., 10:55 R."). Si el cache preservara el orden
    # de la API, la selección "5" del cliente apuntaría fatalmente al 5º slot de
    # la agrupación (otro staff/hora) → regresión de desalineación de índices.
    normalized.sort(key=lambda s: _parse_iso_utc(str(s.get("start_time") or "")) or 0)
    entry = {
        "tenant_id": tenant_id,
        "service_id": service_id,
        "staff_id": staff_id,
        "date": date,
        "slots": normalized,
        "ts": now,
    }
    _SLOT_CACHE[conversation_id] = entry


def get_stored_slots(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _SLOT_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry.get("ts", 0) > _SLOT_CACHE_TTL:
        _SLOT_CACHE.pop(conversation_id, None)
        return None
    return entry


def clear_slots_cache(conversation_id: str | None) -> None:
    if conversation_id:
        _SLOT_CACHE.pop(conversation_id, None)


def _datetime_start_matches_stored_slots(
    conversation_id: str | None,
    service_id: str | None,
    staff_id: str | None,
    datetime_start: str | None,
) -> bool:
    """True si datetime_start coincide (tolerancia 90 s) con un slot real que
    check_availability devolvió en esta conversación, del servicio indicado.
    Si el cache exige un staff (staff filtrado), ese staff_id debe cuadrar."""
    entry = get_stored_slots(conversation_id)
    if not entry or not entry.get("slots"):
        return False

    target = _parse_iso_utc(datetime_start or "")
    if target is None:
        return False

    slots = entry["slots"]
    for slot in slots:
        start = _parse_iso_utc(str(slot.get("start_time") or ""))
        if start is None:
            continue
        if abs(start - target) > _SLOT_MATCH_TOLERANCE_SECONDS:
            continue
        if service_id and slot.get("service_id") and slot["service_id"] != service_id:
            continue
        if staff_id and slot.get("staff_id") and slot["staff_id"] != staff_id:
            continue
        return True
    return False


def consume_slot(conversation_id: str | None, datetime_start: str | None, staff_id: str | None) -> None:
    """Marca un slot como usado (tras crear/reagendar con éxito) para no
    permitir doble reserva del mismo hueco en la misma conversación."""
    entry = get_stored_slots(conversation_id)
    if not entry or not datetime_start:
        return
    target = _parse_iso_utc(datetime_start)
    if target is None:
        return
    remaining = []
    for slot in entry["slots"]:
        start = _parse_iso_utc(str(slot.get("start_time") or ""))
        if start is None:
            continue
        if (
            abs(start - target) <= _SLOT_MATCH_TOLERANCE_SECONDS
            and (not staff_id or not slot.get("staff_id") or slot["staff_id"] == staff_id)
        ):
            continue
        remaining.append(slot)
    entry["slots"] = remaining


# ---------------------------------------------------------------------------
# Cache de carrito (API)
# ---------------------------------------------------------------------------
def add_to_cart_cache(
    conversation_id: str | None,
    tenant_id: str,
    item: dict[str, Any],
) -> dict | None:
    """Agrega un item al carrito en memoria de la conversación. Si el producto
    (product_id + notes) ya existe, suma la cantidad. Devuelve el estado actual
    completo del carrito (o None sin conversation_id)."""
    if not conversation_id:
        return None
    now = _now_ts()
    entry = _CART_CACHE.get(conversation_id)
    if not entry or entry.get("tenant_id") != tenant_id:
        entry = {"items": [], "tenant_id": tenant_id, "products": [], "ts": now}
        _CART_CACHE[conversation_id] = entry

    product_id = item.get("product_id")
    quantity = _as_int(item.get("quantity"), 1)
    if quantity < 1:
        quantity = 1
    notes = str(item.get("notes") or "").strip()

    # Anti-duplicado entre turnos: si el MISMO producto se agregó hace <10s
    # (doble "si", pending-flow + LLM), no acumular. Se devuelve el carrito
    # intacto. "agrega 2 más" (>10s o producto distinto) sigue funcionando.
    last = _LAST_ADD_CACHE.get(conversation_id)
    if last and last[0] == product_id and last[1] == notes and (now - last[2]) < _LAST_ADD_WINDOW:
        logger.info(
            "add_to_cart duplicado ignorado (producto ya agregado hace %.1fs): %s",
            now - last[2], product_id,
        )
        return get_cart_cache(conversation_id)
    _LAST_ADD_CACHE[conversation_id] = (product_id, notes, now)

    # Combo: NO se fusiona (cada línea conserva su snapshot de componentes;
    # fusionar obligaría a re-escalar cantidades y duplicaría el riesgo de
    # error de stock).
    if item.get("combo_id"):
        entry["items"].append({
            "kind": "combo",
            "combo_id": item.get("combo_id"),
            "selected_filter_product_id": item.get("selected_filter_product_id"),
            "product_id": None,
            "name": str(item.get("product_name") or "Combo"),
            "quantity": quantity,
            "price": _as_float(item.get("price"), 0.0),
            "notes": "",
            "components": item.get("components") or [],
        })
        entry["ts"] = now
        _purge_expired()
        return get_cart_cache(conversation_id)

    for existing in entry["items"]:
        # `notes` se compara normalizado: los items hidratados del backend no
        # traen la clave (None) y un "" no igualaba -> se duplicaban en 2 lineas.
        if (
            not existing.get("combo_id")
            and existing.get("product_id") == product_id
            and (existing.get("notes") or "") == notes
        ):
            existing["quantity"] += quantity
            break
    else:
        entry["items"].append({
            "kind": "product",
            "product_id": product_id,
            "name": str(item.get("product_name") or item.get("name") or "Producto"),
            "quantity": quantity,
            "price": _as_float(item.get("price"), 0.0),
            "notes": notes,
        })

    entry["ts"] = now
    _purge_expired()
    return get_cart_cache(conversation_id)


def get_cart_cache(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _CART_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry["ts"] > _CART_CACHE_TTL:
        _CART_CACHE.pop(conversation_id, None)
        return None
    return entry


def remove_from_cart_cache(
    conversation_id: str | None,
    product_ids: list[str] | None = None,
    remove_all: bool = False,
) -> dict | None:
    """Quita items del carrito en memoria.

    `product_ids` explícitos, o `remove_all=True` cuando el cliente pide vaciar
    el carrito. Devuelve el estado resultante (o None sin conversación).

    Sin esto no había forma de sacar un producto del carrito: solo se vaciaba
    con un checkout exitoso o un saludo limpio, así que un producto sin stock
    dejaba al cliente atascado con un carrito que no podía pagar.
    """
    entry = get_cart_cache(conversation_id)
    if not entry:
        return None

    items = entry.get("items") or []
    if remove_all:
        entry["items"] = []
    elif product_ids:
        ids = {str(pid) for pid in product_ids}
        entry["items"] = [
            it for it in items if str(it.get("product_id")) not in ids
        ]
    else:
        return entry

    entry["ts"] = _now_ts()
    _purge_expired()
    return get_cart_cache(conversation_id)


def clear_cart_cache(conversation_id: str | None) -> None:
    if conversation_id:
        _CART_CACHE.pop(conversation_id, None)


def empty_cart_cache(conversation_id: str | None) -> bool:
    """Vacía los ÍTEMS del carrito conservando el catálogo cacheado (la mera
    navegación del catálogo no debe perderse). Devuelve True si había ítems.

    Se usa cuando el cliente pide "vacía el carrito": sin esto el trigger de
    checkout interpretaba la frase como un nombre y abría el pedido.
    """
    entry = _CART_CACHE.get(conversation_id or "")
    if not entry:
        return False
    had_items = bool(entry.get("items"))
    entry["items"] = []
    entry["ts"] = _now_ts()
    return had_items


def store_catalog_products(
    conversation_id: str | None,
    tenant_id: str,
    products: list[dict],
) -> None:
    """Guarda los resultados de search_catalog como 'catálogo conocido' de la
    conversación, para que el guard anti-alucinación de precios valide los
    add_to_cart del modelo contra productos reales."""
    if not conversation_id:
        return
    now = _now_ts()
    entry = _CART_CACHE.get(conversation_id)
    if not entry or entry.get("tenant_id") != tenant_id:
        entry = {"items": [], "tenant_id": tenant_id, "products": [], "ts": now}
        _CART_CACHE[conversation_id] = entry
    entry["products"] = products or []
    entry["ts"] = now


def store_catalog_display(
    conversation_id: str | None,
    tenant_id: str,
    items: list[dict],
) -> None:
    """Lista ORDENADA que ve el cliente (combos + productos). Es la que
    define la numeracion: 'la opcion 3' apunta a items[2]."""
    if not conversation_id:
        return
    entry = _CART_CACHE.get(conversation_id)
    if not entry or entry.get("tenant_id") != tenant_id:
        entry = {"items": [], "tenant_id": tenant_id, "products": [], "display": [], "ts": _now_ts()}
        _CART_CACHE[conversation_id] = entry
    entry["display"] = items or []
    entry["ts"] = _now_ts()


def get_catalog_display(conversation_id: str | None) -> list[dict]:
    entry = get_cart_cache(conversation_id)
    if not entry:
        return []
    return entry.get("display") or []


def get_catalog_products(conversation_id: str | None) -> list[dict]:
    """Últimos productos conocidos (resultados de search_catalog) de la
    conversación. Vacío si no se ha buscado nada o expiró el cache."""
    entry = get_cart_cache(conversation_id)
    if not entry:
        return []
    return entry.get("products") or []


def store_catalog_combos(
    conversation_id: str | None,
    tenant_id: str,
    combos: list[dict],
) -> None:
    """Guarda los combos activos del último search_catalog. El carrito los
    necesita para resolver precio y componentes sin pedírselos al LLM."""
    if not conversation_id:
        return
    now = _now_ts()
    entry = _CART_CACHE.get(conversation_id)
    if not entry or entry.get("tenant_id") != tenant_id:
        entry = {"items": [], "tenant_id": tenant_id, "products": [], "combos": [], "ts": now}
        _CART_CACHE[conversation_id] = entry
    entry["combos"] = combos or []
    entry["ts"] = now


def get_catalog_combos(conversation_id: str | None) -> list[dict]:
    """Combos conocidos del último search_catalog (vacío si no se buscó)."""
    entry = get_cart_cache(conversation_id)
    if not entry:
        return []
    return entry.get("combos") or []


def combo_unit_price(combo: dict, qty: int) -> float:
    """Precio unitario del combo según cantidad (tarifa mayor si aplica).
    El backend lo recalcula igual: esto es solo para que el carrito lo muestre."""
    ws = combo.get("wholesale_price")
    if ws is not None:
        try:
            if qty >= _as_int(combo.get("wholesale_min_qty"), 6):
                return _as_float(ws, 0.0)
        except (TypeError, ValueError):
            pass

    return _as_float(combo.get("price"), 0.0)


def find_catalog_combo(conversation_id: str | None, combo_id: str) -> dict | None:
    for c in get_catalog_combos(conversation_id):
        if str(c.get("combo_id")) == str(combo_id):
            return c
    return None


def cart_total(cart: dict | None) -> float:
    """Suma del carrito (price * quantity)."""
    if not cart:
        return 0.0
    return round(
        sum(
            _as_float(i.get("price"), 0.0) * _as_int(i.get("quantity"), 0)
            for i in cart.get("items") or []
        ),
        2,
    )


# ---------------------------------------------------------------------------
# Cache de PRODUCTO PENDIENTE (offer desde vitrina/chat, TTL 30 min)
# ---------------------------------------------------------------------------
# Cuando un cliente pregunta por UN producto concreto ("Me interesa el producto
# 'Ventilador' (60.00 USD). ¿Está disponible?") el agente resuelve el producto
# REAL contra el catálogo y lo guarda como "pendiente de agregar". Un "sí" del
# cliente a continuación ejecuta add_to_cart DIRECTO con ese producto exacto
# (product_id/precio reales), sin que el LLM re-liste el catálogo completo
# (bug: con 500 productos el modelo respondía listando TODO el catálogo).
#   _PENDING_PRODUCT_CACHE[conversation_id] = {
#       "tenant_id": ...,
#       "product": {"id": ..., "name": ..., "price": ..., "currency": ...},
#       "ts": float,
#   }
_PENDING_PRODUCT_CACHE: dict[str, dict] = {}
_PENDING_PRODUCT_TTL = 1800  # 30 min (mismo que el carrito)


def store_pending_product(
    conversation_id: str | None,
    tenant_id: str,
    product: dict[str, Any],
) -> None:
    """Guarda el producto REAL que acaba de preguntar el cliente (vitrina o
    chat) como 'pendiente de confirmación' de la conversación. El siguiente
    mensaje corto afirmativo ("sí") lo agregará al carrito con sus datos
    exactos. Sin conversation_id no hace nada."""
    if not conversation_id:
        return
    if not product or not product.get("id"):
        return
    _PENDING_PRODUCT_CACHE[conversation_id] = {
        "tenant_id": tenant_id,
        "product": product,
        "ts": _now_ts(),
    }


def get_pending_product(conversation_id: str | None) -> dict | None:
    """Producto pendiente de la conversación (None si no hay o expiró o
    pertenece a otro tenant)."""
    if not conversation_id:
        return None
    entry = _PENDING_PRODUCT_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry.get("ts", 0) > _PENDING_PRODUCT_TTL:
        _PENDING_PRODUCT_CACHE.pop(conversation_id, None)
        return None
    return entry.get("product")


def clear_pending_product(conversation_id: str | None) -> None:
    if conversation_id:
        _PENDING_PRODUCT_CACHE.pop(conversation_id, None)


# ---------------------------------------------------------------------------
# Cache de estado de CHECKOUT (datos logísticos acumulados, TTL 30 min)
# ---------------------------------------------------------------------------
# Persistencia de datos acumulados del flujo de pago: nombre, método de pago y
# forma de entrega que el cliente YA haya proporcionado en mensajes ANTERIORES
# de la misma conversación. El agente TIENE PROHIBIDO volver a pedir un dato que
# ya se sabe (anti-amnesia checkout). El carrito _CART_CACHE NO se toca aquí:
# solo se guarda la LOGÍSTICA del pedido; los ítems son intocables salvo que el
# usuario pida explícitamente vaciarlos o que checkout_order tenga éxito.
#   _CHECKOUT_STATE_CACHE[conversation_id] = {
#       "tenant_id": ...,
#       "name": ...,
#       "payment": "PAGO_MOVIL"|"ZELLE"|"EFECTIVO",
#       "delivery": "PICKUP"|"HOME",
#       "ts": float,
#   }
_CHECKOUT_STATE_CACHE: dict[str, dict] = {}
_CHECKOUT_STATE_TTL = 1800  # 30 min (mismo que el carrito)


def store_checkout_state(
    conversation_id: str | None,
    tenant_id: str,
    name: str | None = None,
    payment: str | None = None,
    delivery: str | None = None,
    address: str | None = None,
) -> None:
    """Acumula (merge) los datos logísticos confirmados del checkout en memoria.
    Solo escribe sobre campos con valor: un dato ya guardado nunca se pisa con
    None, así un turno que no lo menciona no lo "olvida"."""
    if not conversation_id:
        return
    now = _now_ts()
    entry = _CHECKOUT_STATE_CACHE.get(conversation_id)
    if not entry or entry.get("tenant_id") != tenant_id:
        entry = {
            "tenant_id": tenant_id,
            "name": None,
            "payment": None,
            "delivery": None,
            "address": None,
            "ts": now,
        }
        _CHECKOUT_STATE_CACHE[conversation_id] = entry
    if name:
        entry["name"] = name
    if payment:
        entry["payment"] = payment
    if delivery:
        entry["delivery"] = delivery
    if address:
        entry["address"] = address
    entry["ts"] = now


def get_checkout_state(conversation_id: str | None) -> dict | None:
    """Estado logístico acumulado del checkout, o None si no hay / expiró."""
    if not conversation_id:
        return None
    entry = _CHECKOUT_STATE_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry.get("ts", 0) > _CHECKOUT_STATE_TTL:
        _CHECKOUT_STATE_CACHE.pop(conversation_id, None)
        return None
    return entry


def clear_checkout_state(conversation_id: str | None) -> None:
    if conversation_id:
        _CHECKOUT_STATE_CACHE.pop(conversation_id, None)


def reset_checkout_field(conversation_id: str | None, field: str) -> None:
    """Limpia UN campo del estado de checkout (p.ej. payment tras un 422 de
    método inválido) sin borrar el resto de datos logísticos acumulados."""
    if not conversation_id:
        return
    entry = _CHECKOUT_STATE_CACHE.get(conversation_id)
    if not entry:
        return
    if field in entry:
        entry[field] = None
        entry["ts"] = _now_ts()


# ---------------------------------------------------------------------------
# Cache del último código ORD-XXXX mencionado/consultado en la conversación.
# Permite que frases como "cancélalo" o "muéstramelo de nuevo" apliquen sobre
# el último pedido referenciado sin que el cliente tenga que reescribir el
# código. TTL 30 min (mismo criterio que el carrito y el estado de checkout).
# ---------------------------------------------------------------------------
_LAST_ORDER_CACHE: dict[str, dict] = {}
_LAST_ORDER_TTL = 1800  # 30 min


def store_last_order_code(
    conversation_id: str | None,
    order_code: str,
    status: str | None = None,
) -> None:
    if not conversation_id or not order_code:
        return
    _LAST_ORDER_CACHE[conversation_id] = {
        "code": order_code,
        "status": status,
        "ts": _now_ts(),
    }


def get_last_order_code(conversation_id: str | None) -> str | None:
    if not conversation_id:
        return None
    entry = _LAST_ORDER_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry.get("ts", 0) > _LAST_ORDER_TTL:
        _LAST_ORDER_CACHE.pop(conversation_id, None)
        return None
    return entry.get("code")


def clear_last_order_code(conversation_id: str | None) -> None:
    if conversation_id:
        _LAST_ORDER_CACHE.pop(conversation_id, None)


# ---------------------------------------------------------------------------
# Estado de REAGENDAMIENTO en curso
# ---------------------------------------------------------------------------
# Bug real (15-nov, cliente de la clínica): pidió "puedes reagendar la cita para
# el 17 a las 2 pm", el modelo mostró los horarios del otro profesional y, al
# elegir el cliente el número 6, llamó create_appointment en vez de
# reschedule_or_cancel_appointment(RESCHEDULE) → creó una SEGUNDA cita y dejó la
# original intacta. El tool sí soporta new_staff_id; lo que faltaba era estado
# que impidiera que create_appointment se colara en un reagendamiento.
#
# Esto es GLOBAL del agente (no por tenant ni por cliente): el guard del loop
# aplica a cualquier conversación que tenga un objetivo de reagendamiento.
_RESCHEDULE_CACHE: dict[str, dict] = {}
_RESCHEDULE_TTL = 30 * 60  # 30 min, como el resto de caches de flujo


def store_reschedule_target(
    conversation_id: str | None,
    appointment_id: str,
    service_id: str | None = None,
    staff_id: str | None = None,
    booking_code: str | None = None,
) -> None:
    if not conversation_id or not appointment_id:
        return
    _RESCHEDULE_CACHE[conversation_id] = {
        "appointment_id": str(appointment_id),
        "service_id": str(service_id) if service_id else None,
        "staff_id": str(staff_id) if staff_id else None,
        "booking_code": str(booking_code) if booking_code else None,
        "ts": _now_ts(),
    }


def get_reschedule_target(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _RESCHEDULE_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry.get("ts", 0) > _RESCHEDULE_TTL:
        _RESCHEDULE_CACHE.pop(conversation_id, None)
        return None
    return entry


def clear_reschedule_target(conversation_id: str | None) -> None:
    if conversation_id:
        _RESCHEDULE_CACHE.pop(conversation_id, None)


def clear_agent_caches(conversation_id: str | None) -> None:
    clear_cart_cache(conversation_id)
    clear_slots_cache(conversation_id)
    clear_checkout_state(conversation_id)
    clear_services_cache(conversation_id)
    clear_last_order_code(conversation_id)
    clear_pending_product(conversation_id)
    clear_reschedule_target(conversation_id)


# Tope de conversaciones rastreadas por cache (hallazgo 1.4 del plan
# correctivo): _purge_expired solo borra por TTL; una ráfaga de
# conversation_ids únicos crecía los dicts sin límite y presionaba la memoria
# del contenedor free de Render. Al superar el tope se expulsa lo más viejo.
_MAX_CONVERSATIONS_PER_CACHE = int(os.getenv("MAX_CONVERSATIONS_PER_CACHE", "2000"))


def _enforce_cap(cache: dict, now: float) -> None:
    """Expulsa las entradas más viejas (por ts) si el dict supera el tope."""
    if len(cache) <= _MAX_CONVERSATIONS_PER_CACHE:
        return
    excedente = len(cache) - _MAX_CONVERSATIONS_PER_CACHE
    for cid, _ in sorted(cache.items(), key=lambda kv: kv[1].get("ts", 0))[:excedente]:
        cache.pop(cid, None)


def _purge_expired() -> None:
    now = _now_ts()
    for cid, entry in list(_CART_CACHE.items()):
        if now - entry["ts"] > _CART_CACHE_TTL:
            _CART_CACHE.pop(cid, None)
    _enforce_cap(_CART_CACHE, now)
    for cid, entry in list(_SLOT_CACHE.items()):
        if now - entry.get("ts", 0) > _SLOT_CACHE_TTL:
            _SLOT_CACHE.pop(cid, None)
    _enforce_cap(_SLOT_CACHE, now)
    for cid, entry in list(_CHECKOUT_STATE_CACHE.items()):
        if now - entry.get("ts", 0) > _CHECKOUT_STATE_TTL:
            _CHECKOUT_STATE_CACHE.pop(cid, None)
    _enforce_cap(_CHECKOUT_STATE_CACHE, now)
    for cid, entry in list(_SERVICES_CACHE.items()):
        if now - entry.get("ts", 0) > _SERVICES_CACHE_TTL:
            _SERVICES_CACHE.pop(cid, None)
    _enforce_cap(_SERVICES_CACHE, now)
    for cid, entry in list(_LAST_ORDER_CACHE.items()):
        if now - entry.get("ts", 0) > _LAST_ORDER_TTL:
            _LAST_ORDER_CACHE.pop(cid, None)
    _enforce_cap(_LAST_ORDER_CACHE, now)
    for cid, entry in list(_PENDING_PRODUCT_CACHE.items()):
        if now - entry.get("ts", 0) > _PENDING_PRODUCT_TTL:
            _PENDING_PRODUCT_CACHE.pop(cid, None)
    _enforce_cap(_PENDING_PRODUCT_CACHE, now)
    for cid, entry in list(_RESCHEDULE_CACHE.items()):
        if now - entry.get("ts", 0) > _RESCHEDULE_TTL:
            _RESCHEDULE_CACHE.pop(cid, None)
    _enforce_cap(_RESCHEDULE_CACHE, now)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Dispatcher de tools
# ---------------------------------------------------------------------------
async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    tenant_id: str,
    http_client: httpx.AsyncClient,
    customer_phone: str | None = None,
    customer_id: str | None = None,
    conversation_id: str | None = None,
    tenant_tz: str | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    try:
        result = await _dispatch(
            tool_name,
            arguments,
            tenant_id,
            http_client,
            conversation_id,
            customer_phone,
            customer_id,
            tenant_tz,
        )
        elapsed = int((time.monotonic() - start) * 1000)
        return {"result": result, "duration_ms": elapsed, "error": None}
    except Exception as e:
        elapsed = int((time.monotonic() - start) * 1000)
        logger.exception("Tool %s failed", tool_name)
        return {"result": None, "duration_ms": elapsed, "error": str(e)}


async def _dispatch(
    tool_name: str,
    args: dict[str, Any],
    tenant_id: str,
    client: httpx.AsyncClient,
    conversation_id: str | None = None,
    customer_phone: str | None = None,
    customer_id: str | None = None,
    tenant_tz: str | None = None,
) -> dict[str, Any]:
    if tool_name == "get_services_and_staff":
        return await _get_services_and_staff(tenant_id, client)
    elif tool_name == "check_availability":
        return await _check_availability(tenant_id, args, client, conversation_id, tenant_tz)
    elif tool_name == "create_appointment":
        return await _create_appointment(
            tenant_id, args, client, conversation_id, customer_phone
        )
    elif tool_name == "get_customer_appointments":
        return await _get_customer_appointments(
            tenant_id, args, client, conversation_id, customer_phone, customer_id
        )
    elif tool_name == "reschedule_or_cancel_appointment":
        return await _reschedule_or_cancel_appointment(
            tenant_id, args, client, conversation_id, customer_phone, customer_id
        )
    elif tool_name == "change_appointment_service":
        return await _change_appointment_service(
            tenant_id, args, client, conversation_id, customer_phone, customer_id
        )
    elif tool_name == "confirm_payment":
        return await _confirm_payment(
            tenant_id, args, client, conversation_id, customer_phone, customer_id
        )
    elif tool_name == "search_catalog":
        return await _search_catalog(tenant_id, args, client, conversation_id)
    elif tool_name == "add_to_cart":
        return _add_to_cart(args, tenant_id, conversation_id)
    elif tool_name == "checkout_order":
        return await _checkout_order(
            tenant_id, args, client, conversation_id, customer_phone, customer_id
        )
    elif tool_name == "get_order":
        return await _get_order(tenant_id, args, client, customer_phone, tenant_tz)
    elif tool_name == "modify_order":
        return await _modify_order(tenant_id, args, client, customer_phone)
    elif tool_name == "cancel_order":
        return await _cancel_order(tenant_id, args, client, customer_phone)
    elif tool_name == "get_customer_orders":
        return await _get_customer_orders(
            tenant_id, args, client, conversation_id, customer_phone
        )
    elif tool_name == "search_lubricant_market":
        return await _search_lubricant_market(args)
    elif tool_name == "get_lubricant_market_analytics":
        return await _get_lubricant_market_analytics()
    else:
        raise ValueError(f"Unknown tool: {tool_name}")


# ---------------------------------------------------------------------------
# Tools de GeoLub (inteligencia de mercado — API propia con Bearer token)
# ---------------------------------------------------------------------------
# Consumen DIRECTO la API v1 de GeoLub (no el adaptador del anfitrión): el
# token y la URL viven en Settings (GEO_LUB_API_URL / GEO_LUB_API_TOKEN).
# Solo el dispatcher las invoca cuando el LLM de un tenant del allowlist las
# llama; el schema nunca las expone al resto (R1).

async def _geolub_request(path: str, params: dict[str, str] | None = None) -> dict:
    """GET a la API de GeoLub con errores amigables para el LLM."""
    from app.deps import get_settings

    settings = get_settings()
    try:
        async with httpx.AsyncClient(
            base_url=(settings.geolub_base_url or "").rstrip("/"),
            headers={
                "Authorization": f"Bearer {settings.geolub_api_token}",
                "Accept": "application/json",
            },
            timeout=settings.geolub_timeout_seconds,
        ) as client:
            resp = await client.get(path, params=params)
    except httpx.TimeoutException:
        logger.warning("GeoLub timeout path=%s", path)
        return {"error": {"code": "market_timeout", "detail": "La consulta al mercado tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("GeoLub request error: %s", exc)
        return {"error": {"code": "market_unreachable", "detail": "Servicio de mercado no disponible."}}

    if resp.status_code != 200:
        return {"error": {"code": "market_error", "detail": f"GeoLub respondió {resp.status_code}."}}

    return _safe_json(resp)


async def _search_lubricant_market(args: dict[str, Any]) -> dict:
    """Locales del mercado real: marca, abastecimiento, precios y estimación."""
    brand = str(args.get("brand") or "").strip()
    stock = str(args.get("stock_status") or "").strip()
    name = str(args.get("name") or "").strip()

    params: dict[str, str] = {}
    if brand:
        params["brand"] = brand
    if stock:
        params["stock"] = stock
    if name:
        params["name"] = name

    data = await _geolub_request("/competitors", params=params or None)
    if "error" in data:
        return data

    locales: list[dict] = []
    for c in data.get("data") or []:
        if not isinstance(c, dict):
            continue
        market = c.get("market") or {}
        locales.append({
            "name": c.get("name"),
            "type": c.get("type"),
            "address": c.get("address"),
            "phone": c.get("phone"),
            "brands": c.get("brands") or [],
            "stock_status": market.get("stock_status"),
            "price_level": market.get("price_level"),
            "dominant_brand": market.get("dominant_brand"),
            "sales_estimate": c.get("sales_estimate"),
            "maps_url": (c.get("links") or {}).get("maps"),
        })

    return {
        "locales": locales,
        "total": (data.get("meta") or {}).get("total", len(locales)),
        "filtered_by_brand": brand or None,
        "filtered_by_stock": stock or None,
    }


async def _get_lubricant_market_analytics() -> dict:
    """Resumen del mercado: participación, canal, precios y ranking.

    GeoLub envuelve la respuesta en {"data": {...}}; se aplana para que el
    LLM reciba las métricas directamente.
    """
    data = await _geolub_request("/analytics")
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        return data["data"]
    return data


# ---------------------------------------------------------------------------
# Tools de AGENDA (world services/hybrid)
# ---------------------------------------------------------------------------
def _safe_urlencode(value: Any) -> str:
    from urllib.parse import urlencode

    return urlencode({"": value})[1:]


async def _get_services_and_staff(
    tenant_id: str,
    client: httpx.AsyncClient,
) -> dict:
    try:
        services_resp, staff_resp = await _get_json_pair(
            client, f"/tenants/{tenant_id}/services", f"/tenants/{tenant_id}/staff"
        )
    except httpx.TimeoutException:
        return {"error": {"code": "catalog_timeout", "detail": "La consulta tardó demasiado."}}
    except httpx.RequestError:
        return {"error": {"code": "catalog_unreachable", "detail": "Servicio de agenda no disponible."}}

    services = _extract_list(services_resp, "services")
    staff = _extract_list(staff_resp, "staff")
    return {"services": services, "staff": staff, "total_services": len(services)}


async def _get_json_pair(
    client: httpx.AsyncClient, *paths: str
) -> tuple[Any, ...]:
    import asyncio

    async def _one(path: str):
        resp = await client.get(path, timeout=20.0)
        try:
            return resp.json() or {}
        except ValueError:
            return {}
        except AttributeError:
            return {}

    return await asyncio.gather(*[_one(p) for p in paths])


def _extract_list(data: Any, key: str) -> list[dict]:
    if isinstance(data, dict):
        value = data.get(key)
        if isinstance(value, list):
            return value
    if isinstance(data, list):
        return data
    return []


async def _check_availability(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    tenant_tz: str | None = None,
) -> dict:
    service_id = str(args.get("service_id") or "").strip()
    date = str(args.get("date") or "").strip()
    staff_id = str(args.get("staff_id") or "").strip() or None

    if not service_id or not date:
        return {"error": {"code": "missing_args", "detail": "service_id y date son obligatorios."}}

    payload: dict[str, Any] = {"service_id": service_id, "date": date}
    if staff_id:
        payload["staff_id"] = staff_id

    try:
        resp = await client.post(f"/tenants/{tenant_id}/availability", json=payload, timeout=20.0)
    except httpx.TimeoutException:
        logger.warning("check_availability timeout tenant=%s", tenant_id)
        return {"error": {"code": "availability_timeout", "detail": "La consulta de horarios tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("check_availability request error: %s", exc)
        return {"error": {"code": "availability_unreachable", "detail": "No se pudo consultar la disponibilidad."}}

    if resp.status_code != 200:
        body = _safe_json(resp)
        return {
            "error": {
                "code": "availability_error",
                "detail": body.get("detail") or body.get("message") or f"Error {resp.status_code}.",
            }
        }

    data = _safe_json(resp)
    slots = data.get("slots") if isinstance(data, dict) else []
    if not isinstance(slots, list):
        slots = []

    # Único set de horarios validables para esta conversación (Slot Guard).
    # Se cachean los slots RAW (start_time original en Z): el atajo determinista
    # y el Slot Guard trabajan matemáticamente en UTC, libre de nebulosas de tz.
    store_slots(conversation_id, tenant_id, service_id, staff_id, date, slots)

    # Capa de presentación: al LLM se le "mastica" la hora en zona local del
    # tenant (friendly_local_time) para que se la muestre al humano. El slot
    # original NO se modifica; solo se decora la copia que ve el modelo.
    # AMBOS listados (este y el cache) comparten el MISMO orden cronológico ASC
    # en UTC: la numeración que el LLM presenta al cliente ("1.", "2.", ...)
    # debe ser idéntica a los índices del cache que usa el atajo determinista.
    tz = tenant_tz or "UTC"
    ordered = sorted(
        slots,
        key=lambda s: _parse_iso_utc(str(s.get("start_time") or "")) or 0,
    )
    display_slots: list[dict] = []
    for slot in ordered:
        decorated = dict(slot)
        decorated["friendly_local_time"] = _friendly_local_time(
            str(slot.get("start_time") or ""), tz
        )
        display_slots.append(decorated)

    return {
        "service_id": service_id,
        "date": date,
        "staff_id": staff_id,
        "slots": display_slots,
        "total_slots": len(slots),
    }


async def _create_appointment(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
) -> dict:
    customer_name = str(args.get("customer_name") or "").strip()
    service_id = str(args.get("service_id") or "").strip()
    staff_id = str(args.get("staff_id") or "").strip()
    datetime_start = str(args.get("datetime_start") or "").strip()
    phone = str(customer_phone or "").strip()

    if not customer_name or not service_id or not staff_id or not datetime_start:
        return {"error": {"code": "missing_args", "detail": "Faltan datos obligatorios para agendar."}}
    if _datetime_start_matches_stored_slots(conversation_id, service_id, staff_id, datetime_start) is False:
        return {
            "error": {
                "code": "slot_not_available",
                "detail": "La hora elegida no es un hueco libre REAL. Consulta check_availability primero.",
            }
        }

    payload: dict[str, Any] = {
        "customer_phone": phone,
        "customer_name": customer_name,
        "service_id": service_id,
        "staff_id": staff_id,
        "datetime_start": datetime_start,
    }
    if args.get("notes"):
        payload["notes"] = str(args.get("notes"))
    urgency = str(args.get("urgency_level") or "NORMAL").upper()
    payload["urgency_level"] = urgency if urgency in _URGENCY_LEVELS else "NORMAL"

    try:
        resp = await client.post(f"/tenants/{tenant_id}/appointments", json=payload, timeout=20.0)
    except httpx.TimeoutException:
        logger.warning("create_appointment timeout tenant=%s", tenant_id)
        return {"error": {"code": "appointment_timeout", "detail": "La confirmación tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("create_appointment request error: %s", exc)
        return {"error": {"code": "appointment_unreachable", "detail": "No se pudo conectar con el sistema de citas."}}

    body = _safe_json(resp)

    if resp.status_code in (200, 201):
        # Slot consumido: no se puede reservar el mismo hueco dos veces en la conversación.
        consume_slot(conversation_id, datetime_start, staff_id)
        # La reserva se CONCRETÓ: limpiar el slot cache para que una reserva NUEVA
        # (turno posterior de la misma conversación) no sea secuestrada por el
        # "servicio en curso" stale del agendamiento previo. Bug real E2E: tras
        # agendar Consulta General, el cliente pidió Limpieza Dental y el LLM
        # consultó check_availability de Limpieza, pero SERVICE-GUARD lo forzó
        # de vuelta a Consulta (servicio cacheado) 3 veces → anti-loop
        # "Tool-call loop detected" → fallback genérico al cliente.
        clear_slots_cache(conversation_id)
        return {
            "done": True,
            "appointment": body,
            "appointment_id": body.get("id"),
            "booking_code": body.get("booking_code"),
            "status": body.get("status", "PENDING_PAYMENT"),
        }

    code = body.get("code") if isinstance(body, dict) else None
    detail = body.get("detail") or body.get("message") or body.get("error") or f"Error {resp.status_code}."
    if resp.status_code == 409:
        return {"error": {"code": "booking_conflict", "detail": detail}}
    if resp.status_code == 403:
        return {"error": {"code": "forbidden", "detail": detail}}
    return {"error": {"code": code or "appointment_error", "detail": detail}}


async def _get_customer_appointments(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
    customer_id: str | None,
) -> dict:
    cid = str(customer_id or args.get("customer_id") or "me").strip()
    phone = str(customer_phone or args.get("customer_phone") or "").strip()
    params: dict[str, Any] = {}
    if phone:
        params["phone"] = phone
    if args.get("future_only") is not None:
        params["future_only"] = "1" if args.get("future_only") else "0"
    if args.get("status"):
        params["status"] = str(args.get("status"))

    path = f"/tenants/{tenant_id}/customers/{cid}/appointments"
    try:
        resp = await client.get(path, params=params, timeout=20.0)
    except httpx.TimeoutException:
        return {"error": {"code": "list_timeout", "detail": "La consulta de citas tardó demasiado."}}
    except httpx.RequestError:
        return {"error": {"code": "list_unreachable", "detail": "No se pudo consultar las citas."}}

    if resp.status_code != 200:
        body = _safe_json(resp)
        if resp.status_code == 404:
            return {
                "appointments": [],
                "total": 0,
                "error": {
                    "code": "customer_not_found",
                    "detail": body.get("detail") or "No se encontraron citas para este cliente.",
                },
            }
        return {"appointments": [], "total": 0, "error": {"code": "list_error", "detail": body.get("detail") or f"Error {resp.status_code}."}}

    data = _safe_json(resp)
    appointments = data.get("appointments") if isinstance(data, dict) else []
    if not isinstance(appointments, list):
        appointments = []
    return {"appointments": appointments, "total": len(appointments)}


async def _reschedule_or_cancel_appointment(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
    customer_id: str | None,
) -> dict:
    appointment_id = str(args.get("appointment_id") or "").strip()
    action = str(args.get("action") or "").upper().strip()
    cid = str(customer_id or "me").strip()
    phone = str(customer_phone or "").strip()

    if not appointment_id or action not in _APPOINTMENT_ACTIONS:
        return {"error": {"code": "missing_args", "detail": "appointment_id y action son obligatorios (RESCHEDULE|CANCEL)."}}

    path = f"/appointments/{appointment_id}"
    params: dict[str, str] = {"customer_id": cid}
    if phone and cid == "me":
        params["phone"] = phone

    if action == "CANCEL":
        reason = str(args.get("reason") or "").strip()
        if reason:
            params["reason"] = reason
        try:
            resp = await client.delete(path, params=params, timeout=20.0)
        except httpx.TimeoutException:
            return {"error": {"code": "cancel_timeout", "detail": "La cancelación tardó demasiado."}}
        except httpx.RequestError:
            return {"error": {"code": "cancel_unreachable", "detail": "No se pudo conectar con el sistema de citas."}}

        body = _safe_json(resp)
        if resp.status_code in (200, 202, 204):
            # Flujo de gestión terminado: resetear el "servicio en curso" para que
            # un agendamiento NUEVO no herede el contexto stale de la cita cancelada.
            clear_slots_cache(conversation_id)
            return {"done": True, "action": "CANCEL", "appointment": body if isinstance(body, dict) else {}}
        return _problem_from_body(resp, body, "cancel_error")

    # RESCHEDULE
    new_start = str(args.get("new_datetime_start") or "").strip()
    new_staff = str(args.get("new_staff_id") or "").strip()

    if _datetime_start_matches_stored_slots(conversation_id, None, new_staff or None, new_start) is False:
        return {
            "error": {
                "code": "slot_not_available",
                "detail": "El nuevo horario no es un hueco libre REAL. Consulta check_availability primero.",
            }
        }

    payload: dict[str, Any] = {"new_datetime_start": new_start}
    if new_staff:
        payload["new_staff_id"] = new_staff

    try:
        resp = await client.patch(path, params=params, json=payload, timeout=20.0)
    except httpx.TimeoutException:
        return {"error": {"code": "reschedule_timeout", "detail": "El reagendamiento tardó demasiado."}}
    except httpx.RequestError:
        return {"error": {"code": "reschedule_unreachable", "detail": "No se pudo conectar con el sistema de citas."}}

    body = _safe_json(resp)
    if resp.status_code in (200, 201):
        consume_slot(conversation_id, new_start, new_staff or None)
        # Reagendamiento concretado: limpiar el "servicio en curso" stale (mismo
        # principio que create_appointment) para no secuestrar una reserva nueva,
        # y consumir el objetivo de reagendamiento (ya se movió la cita).
        clear_reschedule_target(conversation_id)
        clear_slots_cache(conversation_id)
        return {
            "done": True,
            "action": "RESCHEDULE",
            "appointment": body,
            "appointment_id": body.get("id") or appointment_id,
            "status": body.get("status", "RESCHEDULED"),
        }
    return _problem_from_body(resp, body, "reschedule_error")


async def _change_appointment_service(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
    customer_id: str | None,
) -> dict:
    """Cambia el servicio de una cita existente (CONFIRMED o PENDING_PAYMENT).
    
    SOLO cambia service_id y end_time (según duración del nuevo servicio).
    No toca fecha/hora ni staff. Valida disponibilidad del staff y reglas de
    negocio en Laravel.
    """
    appointment_id = str(args.get("appointment_id") or "").strip()
    service_id = str(args.get("service_id") or "").strip()
    cid = str(customer_id or "me").strip()
    phone = str(customer_phone or "").strip()

    if not appointment_id or not service_id:
        return {
            "error": {
                "code": "missing_args",
                "detail": "appointment_id y service_id son obligatorios.",
            }
        }

    path = f"/appointments/{appointment_id}/service"
    params: dict[str, str] = {"customer_id": cid}
    if phone and cid == "me":
        params["phone"] = phone

    payload: dict[str, Any] = {"service_id": service_id}

    try:
        resp = await client.patch(path, params=params, json=payload, timeout=20.0)
    except httpx.TimeoutException:
        return {
            "error": {"code": "change_service_timeout", "detail": "El cambio de servicio tardó demasiado."}
        }
    except httpx.RequestError:
        return {
            "error": {"code": "change_service_unreachable", "detail": "No se pudo conectar con el sistema de citas."}
        }

    body = _safe_json(resp)
    if resp.status_code in (200, 201):
        # Cambio concretado: limpiar el "servicio en curso" stale para que no
        # afecte a futuros agendamientos de esta conversación.
        clear_slots_cache(conversation_id)
        return {
            "done": True,
            "action": "CHANGE_SERVICE",
            "appointment": body if isinstance(body, dict) else {},
            "appointment_id": body.get("id") or appointment_id,
            "service_id": service_id,
            "status": body.get("status", "CONFIRMED"),
        }
    return _problem_from_body(resp, body, "change_service_error")


async def _confirm_payment(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
    customer_id: str | None,
) -> dict:
    """CASO-06 Fase 1 — Registra el comprobante de la seña de la cita pendiente.

    El cliente dice que ya pagó y da la REFERENCIA del comprobante. Se toma la
    ÚLTIMA cita PENDING_PAYMENT del cliente (por teléfono) y su payment PENDING:
    se guarda reference + verification_status=PENDING para que el negocio la
    verifique en el panel. NO cobra nada acá (provider local): solo traza.
    """
    reference = str(args.get("reference") or "").strip()
    payment_method = str(args.get("payment_method") or "").strip().upper()
    cid = str(customer_id or "me").strip()
    phone = str(customer_phone or "").strip()

    if not reference:
        return {"error": {"code": "missing_args", "detail": "Falta la referencia del comprobante de pago."}}

    payload: dict[str, Any] = {"reference": reference}
    if payment_method:
        payload["payment_method"] = payment_method

    try:
        resp = await client.post(
            f"/tenants/{tenant_id}/customers/{cid}/payments/confirm",
            params={"phone": phone} if phone else None,
            json=payload,
            timeout=20.0,
        )
    except httpx.TimeoutException:
        logger.warning("confirm_payment timeout tenant=%s", tenant_id)
        return {"error": {"code": "payment_timeout", "detail": "El registro del comprobante tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("confirm_payment request error: %s", exc)
        return {"error": {"code": "payment_unreachable", "detail": "No se pudo conectar con el sistema de pagos."}}

    body = _safe_json(resp)

    if resp.status_code in (200, 201, 202):
        return {
            "done": True,
            "payment": body.get("payment") if isinstance(body, dict) else {},
            "appointment_id": body.get("appointment_id"),
            "booking_code": body.get("booking_code"),
            "verification_status": (body.get("payment") or {}).get("verification_status", "PENDING")
            if isinstance(body, dict) else "PENDING",
        }

    code = body.get("code") if isinstance(body, dict) else None
    detail = body.get("detail") or body.get("message") or body.get("error") or f"Error {resp.status_code}."
    if resp.status_code == 404:
        return {"error": {"code": "no_pending_payment", "detail": detail}}
    if resp.status_code == 422:
        _body_type = body.get("type") if isinstance(body, dict) else None
        if code == "duplicate-reference" or (isinstance(_body_type, str) and "duplicate-reference" in _body_type):
            return {"error": {"code": "duplicate_reference", "detail": detail}}
        return {"error": {"code": "payment_not_pending", "detail": detail}}
    return {"error": {"code": code or "payment_confirm_error", "detail": detail}}


def _problem_from_body(
    resp: httpx.Response, body: Any, default_code: str
) -> dict:
    code = body.get("code") if isinstance(body, dict) else None
    detail = (
        body.get("detail") or body.get("message") or body.get("error") or f"Error {resp.status_code}."
    )
    if resp.status_code == 409:
        return {"error": {"code": "booking_conflict", "detail": detail}}
    if resp.status_code == 403:
        return {"error": {"code": "forbidden", "detail": detail}}
    if resp.status_code == 422:
        return {"error": {"code": "booking_rule_violation", "detail": detail}}
    return {"error": {"code": code or default_code, "detail": detail}}


def _safe_json(resp: httpx.Response) -> Any:
    try:
        return resp.json() or {}
    except (ValueError, AttributeError):
        return {}


# ---------------------------------------------------------------------------
# Tools de E-COMMERCE (world retail/hybrid)
# ---------------------------------------------------------------------------
async def _search_catalog(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None = None,
) -> dict:
    query = str(args.get("query_text") or "").strip()
    params: dict[str, str] = {}
    # Traer TODO el catalogo (el limite por defecto de 10 dejaba fuera
    # productos y la lista no coincidia con la base de datos).
    params["limit"] = "50"
    if query:
        params["q"] = query
    category = args.get("category")
    if category:
        params["category"] = str(category)
    brand = args.get("brand")
    if brand:
        params["brand"] = str(brand)

    try:
        resp = await client.get(
            f"/tenants/{tenant_id}/catalog/search", params=params, timeout=20.0
        )
    except httpx.TimeoutException:
        logger.warning("search_catalog timeout for tenant=%s q=%r", tenant_id, query)
        return {
            "products": [],
            "total": 0,
            "error": {
                "code": "catalog_timeout",
                "detail": "La búsqueda tardó demasiado. Intenta de nuevo.",
            },
        }
    except httpx.RequestError as exc:
        logger.warning("search_catalog request error: %s", exc)
        return {
            "products": [],
            "total": 0,
            "error": {
                "code": "catalog_unreachable",
                "detail": "El catálogo no está disponible en este momento.",
            },
        }

    if resp.status_code == 200:
        data = _safe_json(resp)
        products = data.get("products") if isinstance(data, dict) else data
        if not isinstance(products, list):
            products = []
        combos = data.get("combos") if isinstance(data, dict) else []
        if not isinstance(combos, list):
            combos = []
        store_catalog_combos(conversation_id, tenant_id, combos)

        # El resultado se compacta a 3000 chars antes de inyectarlo al historial.
        # Con los filtros compatibles completos (7 objetos por combo) el recorte
        # dejaba ver SOLO 2 combos y el modelo juraba que no habia motos ni
        # aceites. Se manda una version resumida (los combos completos quedan
        # cacheados para add_to_cart).
        _compact_combos = []
        for _c in combos:
            # Solo los SKU (sin las notas de vehiculos): el detalle completo
            # queda en el cache y el LLM lo pide si hace falta.
            _skus = [
                (_f.get("sku") or _f.get("name") or "?")
                for _f in (_c.get("compatible_filters") or [])
            ]
            _compact_combos.append({
                "combo_id": _c.get("combo_id"),
                "name": _c.get("name"),
                "price": _c.get("price"),
                "wholesale_price": _c.get("wholesale_price"),
                "wholesale_min_qty": _c.get("wholesale_min_qty"),
                "available": _c.get("available"),
                "filters": _skus,
            })

        _compact_products = []
        for _p in products:
            _desc = (_p.get("description") or "").strip()
            _compact_products.append({
                "id": _p.get("id"),
                "sku": _p.get("sku"),
                "name": _p.get("name"),
                "description": (_desc[:60] + "…") if len(_desc) > 60 else _desc,
                "price": _p.get("price"),
                "stock": _p.get("stock"),
                "in_stock": _p.get("in_stock"),
            })

        # LISTA UNICA ORDENADA: combos + productos. Es la que define la
        # numeracion que ve el cliente ('la opcion 3' = items[2]). Si el LLM
        # la reordena, los indices se desalinean.
        # La LISTA NUMERADA es SOLO de productos: si el LLM mete los combos en
        # la misma numeracion, 'la opcion 9' apunta a otro ítem. Los combos
        # van en su propio campo (combos) y el prompt los manda sin numerar.
        _full_items = []
        # COMBOS PRIMERO (como en la campana de Facebook) y despues productos.
        for _c, _cc in zip(combos, _compact_combos):
            _labels = [
                {"product_id": _f.get("product_id"), "sku": _f.get("sku"), "name": _f.get("name")}
                for _f in (_c.get("compatible_filters") or [])
            ]
            _full_items.append({
                "kind": "combo",
                "id": _cc["combo_id"],
                "combo_id": _cc["combo_id"],
                "name": _cc["name"],
                "price": _cc["price"],
                "stock": 1 if _cc["available"] else 0,
                "base_product_id": _c.get("base_product_id"),
                "base_quantity": _c.get("base_quantity"),
                "filters": _labels,
            })
        for _p in products:
            _full_items.append({
                "kind": "product",
                "id": _p.get("id"),
                "name": _p.get("name"),
                "sku": _p.get("sku"),
                "price": _p.get("price"),
                "stock": _p.get("stock"),
            })

        # Los combos NO entran en la lista numerada (items): solo en 'combos'.
        # asi los numeros del cliente siempre son productos.
        _items_compact = [
            {
                "kind": _i["kind"],
                "id": _i["id"],
                "name": _i["name"],
                "price": _i["price"],
                "stock": _i["stock"],
                **({"combo_id": _i["combo_id"]} if _i["kind"] == "combo" else {}),
            }
            for _i in _full_items
        ]

        store_catalog_display(conversation_id, tenant_id, _full_items)

        # Los combos NO se mandan al LLM en el listado general: si los ve, los
        # mezcla con los productos y la numeracion se rompe. Se consultan por
        # el atajo determinista (_combo_list_shortcut) cuando el cliente los pide.
        return {
            "combos": [],
            "products": _compact_products,
            "items": _items_compact,
            "total": len(products),
            "query": query,
        }

    if resp.status_code == 404:
        # Sin coincidencias: búsqueda semántica devuelve vacío/404.
        return {"products": [], "total": 0, "query": query}

    return {
        "products": [],
        "total": 0,
        "error": {
            "code": "catalog_error",
            "detail": _safe_json(resp).get("detail") or f"Error {resp.status_code} buscando en el catálogo.",
        },
    }


def _add_to_cart(
    args: dict[str, Any],
    tenant_id: str,
    conversation_id: str | None,
) -> dict:
    qty = max(1, _as_int(args.get("quantity"), 1))
    combo_id = str(args.get("combo_id") or "").strip()

    if combo_id:
        combo = find_catalog_combo(conversation_id, combo_id)
        if not combo:
            return {
                "done": False,
                "error": {
                    "code": "combo_not_found",
                    "detail": "No tengo ese combo en el catálogo. Llama a search_catalog primero.",
                },
            }

        filtros = combo.get("compatible_filters") or []
        # Un combo SIN filtros (pack de aceite) no los pide.
        if not filtros:
            base_qty = _as_int(combo.get("base_quantity"), 1)
            item = {
                "kind": "combo",
                "combo_id": str(combo.get("combo_id")),
                "selected_filter_product_id": None,
                "product_id": None,
                "product_name": str(combo.get("name") or "Combo"),
                "quantity": qty,
                "price": combo_unit_price(combo, qty),
                "notes": "",
                "components": [{
                    "product_id": combo.get("base_product_id"),
                    "quantity": base_qty * qty,
                }],
            }
            cart = add_to_cart_cache(conversation_id, tenant_id, item) or {"items": [], "ts": _now_ts()}
            return {
                "added": item,
                "cart": cart or {"items": []},
                "total": cart_total(cart or {}),
                "items_count": len((cart or {}).get("items") or []),
            }

        fid = str(args.get("selected_filter_product_id") or "").strip()
        flt = next((f for f in filtros if str(f.get("product_id")) == fid), None)

        if not fid and filtros:
            # Auto-seleccionar el primer filtro compatible (evita el error
            # combo_filter_required). Si el cliente no especifica vehículo, se
            # toma el primer filtro del combo en vez de fallar el checkout.
            fid = str(filtros[0].get("product_id"))
            flt = filtros[0]

        if not fid:
            opciones = "; ".join(
                f"{f.get('sku') or f.get('name')} ({f.get('vehicle_notes') or 'compatible'})"
                for f in filtros
            )
            return {
                "done": False,
                "error": {
                    "code": "combo_filter_required",
                    "detail": (
                        f"Para el {combo.get('name')} necesito el modelo de tu vehículo. "
                        f"Filtros disponibles: {opciones}."
                    ),
                },
            }

        if not flt:
            return {
                "done": False,
                "error": {
                    "code": "combo_filter_not_compatible",
                    "detail": "Ese filtro no es compatible con este combo.",
                },
            }

        base_id = combo.get("base_product_id")
        base_qty = _as_int(combo.get("base_quantity"), 1)
        label = flt.get("sku") or flt.get("name")
        item = {
            "kind": "combo",
            "combo_id": str(combo.get("combo_id")),
            "selected_filter_product_id": str(flt.get("product_id")),
            "product_id": None,
            "product_name": f"{combo.get('name')} ({label})",
            "quantity": qty,
            "price": combo_unit_price(combo, qty),
            "notes": "",
            "components": [
                {"product_id": base_id, "quantity": base_qty * qty},
                {"product_id": flt.get("product_id"), "quantity": qty},
            ],
        }
    else:
        item = {
            "kind": "product",
            "product_id": args.get("product_id"),
            "product_name": str(args.get("product_name") or "Producto"),
            "quantity": qty,
            "price": args.get("price") or 0,
            "notes": str(args.get("notes") or ""),
        }
    cart = add_to_cart_cache(conversation_id, tenant_id, item) or {
        "items": [],
        "ts": _now_ts(),
    }
    return {
        "added": item,
        "cart": cart or {"items": []},
        "total": cart_total(cart or {}),
        "items_count": len((cart or {}).get("items") or []),
    }


async def _checkout_order(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None = None,
    customer_id: str | None = None,
) -> dict:
    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    if not items:
        return {
            "done": False,
            "error": {
                "code": "empty_cart",
                "detail": "El carrito está vacío. Agrega productos a tu pedido antes de finalizar.",
            },
        }

    payment_method = str(args.get("payment_method") or "").strip().upper()
    if payment_method not in _PAYMENT_METHODS:
        return {
            "done": False,
            "error": {
                "code": "invalid_payment_method",
                "detail": f"El método de pago debe ser uno de: {', '.join(_PAYMENT_METHODS)}.",
            },
        }

    delivery_address = str(args.get("delivery_address") or "PICKUP").strip()
    fulfillment_type = str(args.get("fulfillment_type") or "").strip().upper()
    if not fulfillment_type:
        fulfillment_type = "PICKUP" if delivery_address.upper() == "PICKUP" else "DELIVERY"

    payload = {
        "customer_name": str(args.get("customer_name") or "").strip(),
        "customer_phone": customer_phone or None,
        "customer_id": customer_id or None,
        # Factura: agrega IVA (16%) al total. Lo calcula el backend.
        "with_invoice": bool(args.get("with_invoice")),
        "delivery_address": delivery_address,
        "fulfillment_type": fulfillment_type,
        "payment_method": payment_method,
        "items": [
            (
                {
                    "combo_id": it.get("combo_id"),
                    "selected_filter_product_id": it.get("selected_filter_product_id"),
                    "quantity": _as_int(it.get("quantity"), 1),
                }
                if it.get("combo_id")
                else {
                    "product_id": it.get("product_id"),
                    "quantity": _as_int(it.get("quantity"), 1),
                    "notes": it.get("notes") or None,
                }
            )
            for it in items
        ],
        "total": cart_total(cart),
    }
    if not payload["customer_name"]:
        return {
            "done": False,
            "error": {
                "code": "missing_customer_name",
                "detail": "Falta el nombre del cliente para crear la orden.",
            },
        }

    try:
        # 45s: en Render (0.5 vCPU) el checkout tarda ~19-27s (SyPago falla
        # dentro de la transaccion + Conexion nueva a Neon por request). Con 20s
        # el agente respondia 'No pude crear la orden' mientras Laravel SI creaba
        # la orden (commit 25s) — el cliente reintentaba y se acumulaban
        # ordenes duplicadas (bug en vivo 08-dic-2026, ORD-0054).
        resp = await client.post(
            f"/tenants/{tenant_id}/orders", json=payload, timeout=45.0
        )
    except httpx.TimeoutException:
        logger.warning("checkout_order timeout for tenant=%s", tenant_id)
        return {
            "done": False,
            "error": {
                "code": "order_timeout",
                "detail": "El pedido tardó demasiado en confirmarse. Intenta de nuevo.",
            },
        }
    except httpx.RequestError as exc:
        logger.warning("checkout_order request error: %s", exc)
        return {
            "done": False,
            "error": {
                "code": "order_unreachable",
                "detail": "No se pudo conectar con el sistema de pedidos.",
            },
        }

    if resp.status_code in (200, 201):
        data = _safe_json(resp)
        clear_cart_cache(conversation_id)
        clear_checkout_state(conversation_id)
        order_id = data.get("id") or data.get("order_id")
        return {
            "done": True,
            "order": data,
            "order_id": order_id,
            "order_number": data.get("order_number"),
            "status": data.get("status", "PENDING"),
            "total": data.get("total", payload.get("total")),
        }

    return _order_problem_response(resp, "order_error")


# ---------------------------------------------------------------------------
# Gestión de pedidos existentes (get_order / modify_order / cancel_order)
# ---------------------------------------------------------------------------
# El cliente compra, recibe su confirmación con un código ORD-XXXX (nunca un
# UUID interno) y luego puede consultar/modificar/cancelar SU pedido. El
# teléfono (customer_phone) viaja como query param/body para verificar
# ownership en Laravel (403 order_forbidden si el pedido es de otro cliente).
# El estado PENDING (±24h) es el único modificable; PAID/LOCKED/CANCELLED
# devuelven 409 order_not_modifiable y NO se cambia nada.

_ORDER_NUMBER_RE = re.compile(r"^ORD-\d{1,6}$")


def _normalize_order_number(args: dict[str, Any]) -> str:
    value = str(args.get("order_number") or "").strip().upper()
    # ORD-0001 / ord-001 / ORD 0001 → normaliza a ORD-XXXX
    parts = re.split(r"[^A-Z0-9]", value)
    nums = "".join(p for p in parts[1:] if p.isdigit())
    if not nums:
        return ""
    return f"ORD-{nums}"


def _owner_payload(customer_phone: str | None) -> dict[str, Any]:
    phone = _normalize_phone_digits(customer_phone)
    return {"customer_phone": phone} if phone else {}


def _require_customer_phone(customer_phone: str | None, action: str) -> dict | None:
    """Fail-closed de ownership: si no hay teléfono del remitente, el pedido
    no se consulta ni se modifica. Antes esto era fail-open y un ORD-XXXX se
    filtraba a un remitente sin identidad."""
    if not _normalize_phone_digits(customer_phone):
        return {
            "done": False,
            "error": {
                "code": "order_forbidden",
                "detail": f"No se puede {action} el pedido sin identificar al cliente.",
            },
        }
    return None


def _normalize_phone_digits(phone: str | None) -> str:
    return "".join(ch for ch in (phone or "") if ch.isdigit())


def _order_problem_response(
    resp: httpx.Response, fallback_code: str
) -> dict[str, Any]:
    data = _safe_json(resp)
    errors = data.get("errors") or {} if isinstance(data, dict) else {}
    code = (
        errors.get("code")
        if isinstance(errors, dict) and errors.get("code")
        else fallback_code
    )
    return {
        "done": False,
        "error": {
            "code": code,
            "detail": data.get("detail") or "",
            "http_status": resp.status_code,
            # `reason` lo agrega Laravel cuando el 409 es por ventana de pago
            # vencida (PENDING con expires_at pasada) y no por estado cerrado:
            # el agente responde "tu pedido venció" en vez de "ya fue procesado".
            "reason": errors.get("reason") if isinstance(errors, dict) else None,
        },
    }


def _payment_window_label(expires_at: Any, status: Any) -> str:
    """Ventana de pago YA calculada para que el LLM la repita, nunca la invente.

    Regla viva 08-oct-2026: el modelo respondió 'siguen vigentes dentro de su
    plazo de 24 horas (no vencidos)' con órdenes cuyo expires_at era 2026-10-02
    (6 días vencidas). Con la etiqueta precalculada el dato es imposible de
    ignorar: 'VENCIDO hace N días' vs 'Vigente: vence en Nh'."""
    if str(status or "").upper() != "PENDING" or not expires_at:
        return ""
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        seconds = (dt - datetime.now(timezone.utc)).total_seconds()
    except (TypeError, ValueError):
        return ""
    if seconds <= 0:
        days = int((-seconds) // 86400)
        if days >= 1:
            return (
                f"VENCIDO hace {days} día(s): el plazo de pago expiró y la orden "
                "debía cancelarse automáticamente — verificar estado real antes de ofrecerla"
            )
        return f"VENCIDO hace ~{max(1, int((-seconds) // 3600))}h: cancelación automática pendiente"
    if seconds >= 86400:
        return f"Vigente: vence en ~{int(seconds // 86400)} día(s)"
    return f"Vigente: vence en ~{max(1, int(seconds // 3600))}h"


def _order_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Proyección amable de una orden: evita exponer ids internos al cliente.
    El consumo real (logs del agente) sí tiene la orden cruda via `order`."""
    items = data.get("items") or []
    return {
        "order_number": data.get("order_number"),
        "status": data.get("status"),
        "fulfillment_type": data.get("fulfillment_type"),
        "delivery_address": data.get("delivery_address"),
        "payment_method": data.get("payment_method"),
        "customer_name": data.get("customer_name"),
        "currency": data.get("currency"),
        "subtotal": _as_float(data.get("subtotal"), 0.0),
        "total": _as_float(data.get("total"), 0.0),
        "expires_at": data.get("expires_at"),
        "payment_window": _payment_window_label(data.get("expires_at"), data.get("status")),
        # Instrucciones de pago REALES (las congela el proveedor al crear el
        # cobro). Para SyPago/Stripe traen el enlace; para `local`, las cuentas.
        # Sin esto el modelo no tenia el link a mano y respondia con datos
        # genericos o inventados.
        "payment_instructions": data.get("payment_instructions") or [],
        # Id del pago PENDING del pedido (lo necesita el refresh de link).
        "payment_id": data.get("payment_id"),
        "items_count": data.get("items_count"),
        "items": [
            {
                "product_name": it.get("product_name"),
                "quantity": it.get("quantity"),
                "unit_price": _as_float(it.get("unit_price"), 0.0),
                "subtotal": _as_float(it.get("subtotal"), 0.0),
                "notes": it.get("notes"),
            }
            for it in items
        ],
    }


async def _get_order(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    customer_phone: str | None,
    tenant_tz: str | None,
) -> dict:
    order_number = _normalize_order_number(args)
    if not order_number:
        return {
            "done": False,
            "error": {
                "code": "missing_order_number",
                "detail": "Falta el código del pedido (ORD-XXXX) para consultarlo.",
            },
        }

    denied = _require_customer_phone(customer_phone, "consultar")
    if denied:
        return denied

    params = _owner_payload(customer_phone)
    try:
        resp = await client.get(
            f"/tenants/{tenant_id}/orders/{order_number}",
            params=params,
            timeout=20.0,
        )
    except httpx.TimeoutException:
        return {"done": False, "error": {"code": "order_timeout", "detail": "La consulta tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("get_order request error: %s", exc)
        return {"done": False, "error": {"code": "order_unreachable", "detail": "No se pudo consultar el pedido."}}

    if resp.status_code == 200:
        data = _safe_json(resp)
        return {"done": True, "order": _order_summary(data)}

    return _order_problem_response(resp, "order_not_found")


async def _modify_order(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    customer_phone: str | None,
) -> dict:
    order_number = _normalize_order_number(args)
    if not order_number:
        return {
            "done": False,
            "error": {
                "code": "missing_order_number",
                "detail": "Falta el código del pedido (ORD-XXXX) para modificarlo.",
            },
        }

    add_items = args.get("add_items") or []
    remove_items = args.get("remove_items") or []

    add_items = [
        {
            "product_id": str(it.get("product_id") or ""),
            "quantity": max(1, _as_int(it.get("quantity"), 1)),
            "notes": str(it.get("notes") or "") or None,
        }
        for it in add_items
        if it.get("product_id")
    ]
    remove_items = [str(i) for i in remove_items if i]

    if not add_items and not remove_items:
        return {
            "done": False,
            "error": {
                "code": "order_no_changes",
                "detail": "No se indicaron productos para agregar ni retirar del pedido.",
            },
        }

    denied = _require_customer_phone(customer_phone, "modificar")
    if denied:
        return denied

    payload = {**_owner_payload(customer_phone)}
    if add_items:
        payload["add_items"] = add_items
    if remove_items:
        payload["remove_items"] = remove_items

    try:
        resp = await client.patch(
            f"/tenants/{tenant_id}/orders/{order_number}",
            json=payload,
            timeout=45.0,
        )
    except httpx.TimeoutException:
        return {"done": False, "error": {"code": "order_timeout", "detail": "La modificación tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("modify_order request error: %s", exc)
        return {"done": False, "error": {"code": "order_unreachable", "detail": "No se pudo modificar el pedido."}}

    if resp.status_code == 200:
        data = _safe_json(resp)
        return {"done": True, "order": _order_summary(data)}

    return _order_problem_response(resp, "order_update_error")


async def _cancel_order(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    customer_phone: str | None,
) -> dict:
    order_number = _normalize_order_number(args)
    if not order_number:
        return {
            "done": False,
            "error": {
                "code": "missing_order_number",
                "detail": "Falta el código del pedido (ORD-XXXX) para cancelarlo.",
            },
        }

    denied = _require_customer_phone(customer_phone, "cancelar")
    if denied:
        return denied

    payload = _owner_payload(customer_phone)
    reason = str(args.get("reason") or "").strip()
    if reason:
        payload["reason"] = reason

    try:
        resp = await client.post(
            f"/tenants/{tenant_id}/orders/{order_number}/cancel",
            json=payload,
            timeout=45.0,
        )
    except httpx.TimeoutException:
        return {"done": False, "error": {"code": "order_timeout", "detail": "La cancelación tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("cancel_order request error: %s", exc)
        return {"done": False, "error": {"code": "order_unreachable", "detail": "No se pudo cancelar el pedido."}}

    if resp.status_code == 200:
        data = _safe_json(resp)
        return {"done": True, "order": _order_summary(data)}

    return _order_problem_response(resp, "order_cancel_error")


async def _get_customer_orders(
    tenant_id: str,
    args: dict[str, Any],
    client: httpx.AsyncClient,
    conversation_id: str | None,
    customer_phone: str | None,
) -> dict:
    """Lista el historial de pedidos del cliente identificado por su teléfono.

    Fail-closed: sin teléfono válido NADIE puede listar pedidos ajenos (misma
    política que _require_customer_phone de las tools ORD)."""
    denied = _require_customer_phone(customer_phone, "listar")
    if denied:
        return denied

    limit = max(1, min(_as_int(args.get("limit"), 10), 50))
    params: dict[str, Any] = _owner_payload(customer_phone)
    params["limit"] = limit

    try:
        resp = await client.get(
            f"/tenants/{tenant_id}/customers/me/orders",
            params=params,
            timeout=20.0,
        )
    except httpx.TimeoutException:
        return {"done": False, "error": {"code": "orders_timeout", "detail": "La consulta tardó demasiado."}}
    except httpx.RequestError as exc:
        logger.warning("get_customer_orders request error: %s", exc)
        return {"done": False, "error": {"code": "orders_unreachable", "detail": "No se pudo consultar el historial."}}

    if resp.status_code != 200:
        return _order_problem_response(resp, "orders_list_error")

    data = _safe_json(resp)
    orders = data.get("orders") or [] if isinstance(data, dict) else []
    summary = [
        {
            "order_number": o.get("order_number"),
            "status": o.get("status"),
            "expires_at": o.get("expires_at"),
            "payment_window": _payment_window_label(o.get("expires_at"), o.get("status")),
            "total": _as_float(o.get("total"), 0.0),
            "currency": o.get("currency") or "USD",
            "payment_method": o.get("payment_method"),
            "fulfillment_type": o.get("fulfillment_type"),
            "items_count": o.get("items_count"),
            "items": [
                {
                    "product_name": it.get("product_name"),
                    "quantity": it.get("quantity"),
                    "unit_price": _as_float(it.get("unit_price"), 0.0),
                    "subtotal": _as_float(
                        it.get("subtotal"),
                        _as_float(it.get("unit_price"), 0.0) * _as_int(it.get("quantity"), 0),
                    ),
                }
                for it in (o.get("items") or [])
            ],
        }
        for o in orders
    ]
    return {"done": True, "orders": summary, "total": data.get("total", len(summary))}


# ---------------------------------------------------------------------------
# Persistencia del estado de compra en Laravel (anti-amnesia reinicios/sleep)
# ---------------------------------------------------------------------------
# El agente corre en Render free: el proceso duerme (~15 min) y SE RECONSTRUYE
# en cada deploy → los caches RAM (_CART_CACHE, _CHECKOUT_STATE_CACHE,
# _PENDING_PRODUCT_CACHE) se pierden y la venta multi-turno moría en pleno flujo
# (el LLM respondía "¿qué productos deseas comprar?" sin contexto). Este respaldo
# en Postgres vía Laravel (tabla cart_states, keyed by tenant+customer) permite:
#   - persist_conversation_state(): al FINAL de cada turno, sube el SNAPSHOT
#     completo del estado RAM → GET/PUT/DELETE /customers/{id}/cart de Laravel.
#   - hydrate_conversation_state(): al INICIO de cada turno, si el proceso
#     arrancó con RAM vacía, trae el carrito/estado/pending desde la BD.
# Best-effort garantizado: si Laravel no responde (offline/migración no aplicada/
# tenant sin customer), TODO se degrada a la RAM actual sin romper el turno.


async def persist_conversation_state(
    client: httpx.AsyncClient,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
) -> None:
    """Sube a Laravel el estado de compra completo de la conversación (SNAPSHOT).
    - Si la RAM tiene carrito/checkout/pending → PUT reemplaza el snapshot.
    - Si la RAM NO tiene nada → DELETE (limpia fila de un turno anterior: p.ej.
      el saludo limpio limpió el carrito; en BD no debe resucitar).
    Sin teléfono identificado (fail-closed) no se escribe NADA. Best-effort:
    cualquier error HTTP se loguea y se ignora (la RAM sigue siendo la fuente
    de verdad intra-turno)."""
    if not _normalize_phone_digits(customer_phone) or not conversation_id:
        return

    tenant_cart = get_cart_cache(conversation_id)
    checkout = get_checkout_state(conversation_id)
    pending = get_pending_product(conversation_id)

    url = (
        f"/tenants/{tenant_id}/customers/{_safe_urlencode(customer_id or 'me')}/cart"
    )
    # El controller de Laravel lee '?phone=' (query param) para resolver el
    # customer (fail-closed): mismo contrato que las tools de appointments.
    params = {"phone": _normalize_phone_digits(customer_phone)}

    # Nada que guardar → el estado RAM coincide con "sin carrito": se limpia la
    # fila en BD (si existía) para que no resucite tras la próxima hidratación.
    if not tenant_cart and not checkout and not pending:
        try:
            resp = await client.delete(url, params=params, timeout=20.0)
            if resp.status_code not in (200, 204):
                logger.debug(
                    "persist_conversation_state: DELETE %s -> %s",
                    resp.status_code, resp.text[:120],
                )
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.warning("persist_conversation_state delete error: %s", exc)
        return

    valid = str((tenant_cart or {}).get("tenant_id") or "") == str(tenant_id)

    # Se mandan SIEMPRE los tres campos (null = limpiar). Si se omite un campo,
    # Laravel conserva el valor anterior y no se puede borrar nunca:
    # "vacia el carrito" dejaba {"name":"Vacia Carrito"} en checkout_state y
    # ese nombre reaparecia en el siguiente checkout.
    checkout = get_checkout_state(conversation_id)
    payload: dict[str, Any] = {
        "items": (tenant_cart.get("items") or []) if tenant_cart and valid else [],
        "checkout_state": None,
        "pending_product": None,
    }

    if checkout and str((checkout.get("tenant_id") or "")) == str(tenant_id):
        payload["checkout_state"] = {
            key: checkout.get(key)
            for key in ("name", "payment", "delivery")
            if checkout.get(key) is not None
        }

    pending_entry = _PENDING_PRODUCT_CACHE.get(conversation_id) if conversation_id else None
    if pending_entry and str((pending_entry.get("tenant_id") or "")) == str(tenant_id):
        pending_product = pending_entry.get("product") or {}
        if pending_product.get("id"):
            payload["pending_product"] = pending_product

    try:
        resp = await client.put(url, params=params, json=payload, timeout=20.0)
        if resp.status_code not in (200, 204):
            logger.warning(
                "persist_conversation_state: PUT %s -> %s", resp.status_code, resp.text[:200]
            )
    except Exception as exc:  # noqa: BLE001 — best-effort, nunca rompe el turno
        logger.warning("persist_conversation_state error: %s", exc)


async def hydrate_conversation_state(
    client: httpx.AsyncClient,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
) -> None:
    """Al inicio del turno, si la RAM NO tiene carrito para esta conversación y
    hay teléfono identificado, intenta restaurar el carrito/estado/pending desde
    Postgres vía Laravel. Best-effort: si la BD no tiene nada o el API falla, la
    RAM queda vacía (comportamiento actual sin regresión)."""
    if not _normalize_phone_digits(customer_phone) or not conversation_id:
        return
    # Ya hay carrito en RAM (proceso vivo, mismo turno en curso): no tocar.
    if get_cart_cache(conversation_id):
        return

    try:
        resp = await client.get(
            f"/tenants/{tenant_id}/customers/{_safe_urlencode(customer_id or 'me')}/cart",
            params={"phone": _normalize_phone_digits(customer_phone)},
            timeout=20.0,
        )
    except Exception as exc:  # noqa: BLE001 — best-effort
        logger.warning("hydrate_conversation_state get error: %s", exc)
        return

    if resp.status_code != 200:
        return
    data = _safe_json(resp)
    if not isinstance(data, dict):
        return

    items = data.get("items")
    if isinstance(items, list) and items:
        store_cart_snapshot(conversation_id, tenant_id, items)

    checkout = data.get("checkout_state")
    if isinstance(checkout, dict):
        store_checkout_state(
            conversation_id,
            tenant_id,
            name=checkout.get("name"),
            payment=checkout.get("payment"),
            delivery=checkout.get("delivery"),
        )

    pending = data.get("pending_product")
    if isinstance(pending, dict) and pending.get("id"):
        store_pending_product(conversation_id, tenant_id, pending)


def store_cart_snapshot(
    conversation_id: str | None,
    tenant_id: str,
    items: list[dict],
) -> None:
    """Restaura los ítems del carrito en RAM (tras hydrate desde Postgres)."""
    if not conversation_id:
        return
    _CART_CACHE[conversation_id] = {
        "items": items,
        "tenant_id": tenant_id,
        "products": [],
        "ts": _now_ts(),
    }