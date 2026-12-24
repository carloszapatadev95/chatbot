from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Optional

import httpx
import psycopg

from .config import Settings
from .embeddings import generate_embedding
from .faq_text import normalize_faq_text
from .plan_router import (
    SalesPlan,
    _strip_accent_lower,
    build_plan_state_prompt_section,
    derive_plan_from_context,
    detect_assistant_selected_plan,
    detect_explicit_plan_selection,
    detect_plan_mentions_in_user_text,
    detect_product_count,
    extract_plan_catalog,
    format_plan_catalog_reply,
    format_plan_info_reply,
    is_demo_followup,
    is_plan_catalog_request,
    is_plan_change_request,
    is_plan_information_query,
    is_plan_rejection,
    is_selected_plan_purchase,
    load_selected_plan_key,
    persist_selected_plan_key,
    plan_by_key,
    plan_conversation_key,
    plan_reply_block,
    recommend_plan_for_count,
)
from .providers import provider_factory, NotImplementedProviderException
from .tools import (
    TOOLS_SCHEMA,
    cart_total,
    clear_agent_caches,
    clear_cart_cache,
    clear_checkout_state,
    empty_cart_cache,
    execute_tool,
    get_cached_services,
    get_cart_cache,
    remove_from_cart_cache,
    add_to_cart_cache,
    combo_unit_price,
    find_catalog_combo,
    get_catalog_combos,
    get_catalog_display,
    get_catalog_products,
    get_checkout_state,
    get_stored_slots,
    geolub_enabled_for_tenant,
    reset_checkout_field,
    schemas_for_business_model,
    _search_catalog,
    store_catalog_display,
    store_catalog_products,
    store_checkout_state,
    store_last_order_code,
    get_last_order_code,
    clear_last_order_code,
    store_services_cache,
    _as_int,
    _as_float,
    _extract_list,
    _normalize_phone_digits,
    _datetime_start_matches_stored_slots,
    _safe_json,
    clear_pending_product,
    get_pending_product,
    store_pending_product,
    store_cart_snapshot,
    persist_conversation_state,
    hydrate_conversation_state,
    store_reschedule_target,
    get_reschedule_target,
    clear_reschedule_target,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5

_VALID_BUSINESS_MODELS = ("services", "retail", "hybrid")


async def _notify_adapter_owner(
    tenant_id: str,
    event_type: str,
    payload: dict,
    http_client: httpx.AsyncClient,
) -> None:
    """Dispara una notificación al adaptador anfitrión (Laravel) para que este

    No bloqueante: usa timeout corto (3s) y fail-open. Nunca debe retrasar
    la respuesta al usuario final."""
    try:
        await http_client.post(
            f"/tenants/{tenant_id}/notifications/owner",
            json={
                "event_type": event_type,  # 'order_created', 'appointment_created', 'payment_reported', 'human_handoff_requested'
                **payload,
            },
            timeout=3.0,
        )
    except Exception as exc:
        logger.warning(
            "Fallo al disparar notificación al dueño (tenant=%s, event=%s): %s",
            tenant_id,
            event_type,
            exc,
        )


async def _notify_adapter_handoff(
    tenant_id: str,
    payload: dict,
    http_client: httpx.AsyncClient,
) -> None:
    """Dispara handoff a humano hacia el adaptador (fail-open, no bloqueante)."""
    try:
        await http_client.post(
            f"/tenants/{tenant_id}/notifications/handoff",
            json=payload,
            timeout=3.0,
        )
    except Exception as exc:
        logger.warning(
            "Fallo al disparar handoff al adaptador (tenant=%s): %s",
            tenant_id,
            exc,
        )
        try:
            await _notify_adapter_owner(
                tenant_id,
                "human_handoff_requested",
                payload,
                http_client,
            )
        except Exception:
            pass


_HUMAN_HANDOFF_RE = re.compile(
    r"\b(?:"
    r"hablar\s+(?:con\s+)?(?:un\s+)?(?:humano|persona\s+real|asesor|agente\s+humano)|"
    r"pasar\s+(?:con|a)\s+(?:un\s+)?(?:humano|persona|asesor)|"
    r"comunicarme\s+con\s+(?:alguien|una\s+persona|un\s+humano)|"
    r"(?:quiero|necesito)\s+(?:hablar|hablarle)\s+(?:con\s+)?(?:alguien|humano|persona)|"
    r"atenci[oó]n\s+humana|hablar\s+con\s+alguien\s+de\s+verdad|"
    r"necesito\s+(?:hablar|atenci[oó]n).*(?:humano|persona|asesor)|"
    r"(?:pasame|p[aá]same).*(?:humano|persona|asesor)|"
    r"\bsoporte\b(?!\s+(?:técnico\s+)?online)|"
    r"\basesor\s+humano\b|\basesora\s+humana\b"
    r")\b",
    re.IGNORECASE,
)


def _detect_human_handoff(message: str | None) -> bool:
    if not message:
        return False
    text = message.strip()
    if not text:
        return False
    return bool(_HUMAN_HANDOFF_RE.search(text))


# Intención de COMPRA de plan (servicios digitales): el cliente
# decide contratar un plan → handoff inmediato al dueño (pausa del bot +
# notificación). Scope: business_model=services y mención explícita de "plan",
# para NO secuestrar el checkout de productos (retail).
# Nota: Los nombres específicos de planes se detectan dinámicamente desde el
# catálogo parseado del tenant via plan_router.detect_explicit_plan_selection().
_PLAN_PURCHASE_RE = re.compile(
    r"(?:"
    r"(?:quiero|dame|damele|deme|me\s+(?:quedo\s+)?(?:con\s+)?|adquiri\w*|arquiri\w*|comprar|compraré|contratar|contrato|tomar|tomo|pagar|pago)\s+(?:el|la|ese|esa|un|una)?\s*plan\b[^.!?]{0,60}|"
    r"me\s+quedo\s+con\s+el\s+plan\b[^.!?]{0,60}"
    r"|"
    r"(?:avanza\w*|arranca\w*|sigamos|empecemos|arranque\w*)\s+(?:con|por)\s+(?:el\s+)?plan\b[^.!?]{0,60}|"
    r"\b(?:el\s+)?plan\s+\w+\s*(?:lo\s+)?(?:quiero|adquiri\w*|arquiri\w*|compro)\b"
    r"|"
    r"\b(?:lo\s+)?(?:quiero|me\s+quedo\s+con\s+el\s+plan|lo\s+adquiri\w*)\b[^.!?]{0,30}\bplan\b"
    r")",
    re.IGNORECASE,
)

# Extrae cualquier nombre de plan mencionado con "plan" (dinámico por catálogo)
_PLAN_NAME_RE = re.compile(r"\bplan\s+(.+?)\b", re.IGNORECASE)


def _detect_plan_purchase(message: str | None) -> bool:
    if not message:
        return False
    text = message.strip()
    if not text:
        return False
    # Las consultas ("quiero VER el plan Negocio", "¿cuánto cuesta Pro?"), los
    # cambios explícitos de plan ("quiero cambiar al plan Negocio" → router) y
    # las negaciones NO son una compra: no deben disparar el handoff.
    if (
        is_plan_information_query(text)
        or is_plan_change_request(text)
        or is_plan_rejection(text)
    ):
        return False
    return bool(_PLAN_PURCHASE_RE.search(_strip_accent(text)))


def _plan_name_of(message: str | None, catalog: list[Any] | None = None) -> str:
    """Extrae el nombre de plan mencionado en el mensaje.

    Si se proporciona un catálogo, valida que el nombre coincida con un plan
    del mismo; de lo contrario, devuelve el token extraído tal cual.
    """
    if not message:
        return ""
    m = _PLAN_NAME_RE.search(message)
    if not m:
        return ""
    name_token = m.group(1).strip().lower()
    if catalog:
        # Validar contra catálogo: el token debe coincidir con un plan válido
        normalized = _strip_accent_lower(name_token)
        for plan in catalog:
            if plan.name.lower() == name_token or plan.key == name_token or plan.code == name_token:
                return plan.name.lower()
            # Coincidencia flexible sin acentos
            plan_normalized = _strip_accent_lower(plan.name)
            if normalized == plan_normalized:
                return plan.name.lower()
            # Código/slug
            if plan.key == name_token or plan.code.lower() == name_token:
                return plan.name.lower()
    return name_token

# CASO-10 — FAQ RAG multi-tenant (KB por tenant en faq_entries + faq_embeddings).
# Umbrales de similitud coseno contra el vector de la pregunta: respuesta
# DIRECTA desde la KB sin LLM (>= _FAQ_SIM_DIRECT), FAQ como CONTEXTO al LLM
# (>= _FAQ_SIM_CONTEXT), flujo normal por debajo. Los valores salen del plan
# CASO-10 aprobado (docs/PLAN-FAQ-RAG-CASO-10.md).
_FAQ_SIM_DIRECT = 0.85
_FAQ_SIM_CONTEXT = 0.4

# D5 — Pre-check de TEXTO normalizado (casefold, sin tildes ni puntuación)
# contra las preguntas de la KB, ANTES de pagar embedding. Evidencia real
# (2026-10-17): "cual es tu horario de atencion" (WhatsApp sin tildes) daba
# sim semántica 0.786 < 0.85 y terminaba en LLM; con texto normalizado su
# ratio difuso es ~0.93 → respuesta directa gratis. Mismo bar de confianza
# que el semántico (0.85): NO se baja el umbral de embeddings.
_FAQ_STR_DIRECT = 0.85

# ---------------------------------------------------------------------------
# Ahorro de tokens: ventanas y recortes aplicados SIEMPRE, en el agente
# (defensivo, independiente de lo que mande Laravel) y en main.py.
# ---------------------------------------------------------------------------
# Historial máximo de turnos que se reenvía al LLM en cada request. Laravel
# manda las últimas 20; una conversación WhatsApp larga puede pesar decenas de
# miles de caracteres y domina el coste por mensaje (más que el system prompt).
MAX_CONTEXT_TURNS = 16
# Largo máximo por mensaje de historial (WhatsApp permite 4096; recortar el
# contexto NUNCA afecta los flujos deterministas, que viven en caches).
MAX_MESSAGE_CHARS = 900
# Largo máximo del JSON de resultado de tool que se re-inyecta al historial
# para la siguiente iteración (search_catalog con decenas de productos o
# check_availability con muchos slots pueden pesar KBs que se re-cobran).
MAX_TOOL_RESULT_CHARS = 3000


def _cap_context(context: list[dict] | None) -> list[dict]:
    """Acota el historial que se envía al LLM: últimas MAX_CONTEXT_TURNS
    entradas, cada contenido truncado a MAX_MESSAGE_CHARS."""
    if not context:
        return []
    capped = []
    for item in context[-MAX_CONTEXT_TURNS:]:
        item = dict(item)
        content = item.get("content") or ""
        if len(content) > MAX_MESSAGE_CHARS:
            content = content[:MAX_MESSAGE_CHARS] + "…"
        item["content"] = content
        capped.append(item)
    return capped


def _compact_tool_result(tool_name: str, result: Any, error: str | None = None) -> str:
    """Serializa el resultado de una tool para el historial recortando a
    MAX_TOOL_RESULT_CHARS. Los datos completos viven en los caches del agente
    (catálogo, slots, carrito) y los guards re-inyectan lo que el LLM necesita
    para corregir, así que truncar no rompe los flujos deterministas."""
    payload = json.dumps({
        "tool": tool_name,
        "result": result,
        "error": error,
    }, ensure_ascii=False)
    if len(payload) > MAX_TOOL_RESULT_CHARS:
        return (
            payload[:MAX_TOOL_RESULT_CHARS]
            + '… [resultado largo truncado: si necesitas más datos, '
              'vuelve a llamar la tool]'
        )
    return payload

# ---------------------------------------------------------------------------
# Saludo limpio: rompe el sticky de reserva/venta
# ---------------------------------------------------------------------------
# Si el mensaje es SOLO un saludo ("hola", "buenos días", "hola qué tal",
# "buenas tardes", "¿hola cómo estás?"...) el agente responde un saludo neutro y
# limpia los caches de slots/carrito. Evita que el bot retome la disponibilidad
# de un flujo de reserva pendiente de la conversación anterior (bug: un "hola"
# respondía con "tenemos disponibilidad mañana a las 10:00 AM" del día previo).
_CLEAN_GREETING_CORE = (
    r"buenos\s+d[ií]as|buenas\s+tardes|buenas\s+noches|buen\s+d[ií]a|buenas|"
    r"qu[eé]\s+tal|saludos|"
    r"hello|holi|hi|good\s+morning|good\s+afternoon|good\s+evening"
)
_CLEAN_GREETING_RE = re.compile(
    rf"^[\s¡¿]*(?P<core>{_CLEAN_GREETING_CORE})"
    rf"([\s,;.]+(?:c[oó]mo\s+est[áa]s?|todo\s+bien|c[oó]mo\s+te\s+va|qu[eé]\s+me\s+cuentas))?"
    r"[\s!,;.¡¿?]*$"
    r"|^[\s¡¿]*hola[\s!,;.¡¿?]*$"
    r"|^[\s¡¿]*hola([\s,;.]+(?:qu[eé]\s+tal|qu[eé]\s+me\s+cuentas|c[oó]mo\s+est[áa]s?|todo\s+bien|c[oó]mo\s+te\s+va))?[\s!,;.¡¿?]*$",
    re.IGNORECASE,
)


def _is_clean_greeting(message: str | None) -> bool:
    """True solo si el mensaje es un saludo puro, sin petición adjunta.

    "hola" / "buenos días" / "hola qué tal" → True (rompe el sticky).
    "hola, quiero agendar una cita" / "hola quiero ver mis citas" → False
    (lleva intención real y debe seguir el flujo normal).
    """
    if not message or not message.strip():
        return False
    return bool(_CLEAN_GREETING_RE.match(message))

# ---------------------------------------------------------------------------
# Routing de intención: aislamiento de flujos VENTA <-> CITAS (tenant híbrido)
# ---------------------------------------------------------------------------
# En un tenant híbrido el LLM tiene LAS 8 tools, pero NO puede saltar de una
# compra en curso al flujo de citas (bug real: "si el 1.8" y "quiero comprar el
# filtro ... 3 unidades" disparaban disponibilidad de taller y hasta reservaban
# cita a las 10:40 AM). Reglas:
#   - Si hay un flujo de VENTA activo (catálogo consultado o carrito con ítems
#     en la conversación, o el mensaje mismo declara intención de compra) y el
#     mensaje NO pide explícitamente citas/servicios, el agente trabaja SOLO con
#     tools retail: las de agenda quedan OCULTAS al LLM y el atajo determinista
#     _try_direct_book se desactiva (un número como "3 unidades del filtro" no
#     puede caer en el parser de slots).
#   - Una petición explícita de citas ("quiero agendar", "reagenda mi cita",
#     "cambio de aceite") rompe el aislamiento y vuelve el flujo de agenda.
_PURCHASE_INTENT_RE = re.compile(
    r"\b(?:compr\w*|venta|vender\w*|vende\w*|pedid\w*|pedir\w*|carrito|"
    r"agreg\w*|unidad\w*|repuesto\w*|producto\w*|pieza\w*|stock|existencia\w*|"
    r"cat[aá]logo)\b",
    re.IGNORECASE,
)
_BOOKING_REQUEST_RE = re.compile(
    r"\b(?:agend\w*|reagend\w*|reserv\w*|program\w*|cita\w*|turno\w*|"
    r"repar\w*|mantenimiento(?:s)?|cambio\s+de\s+aceite)\b",
    re.IGNORECASE,
)
# Tools de agenda: las únicas que el FLOW-GUARD bloquea durante una compra.
_BOOKING_TOOL_NAMES = {
    "get_services_and_staff",
    "check_availability",
    "create_appointment",
    "get_customer_appointments",
    "reschedule_or_cancel_appointment",
}

# Tools de venta: las únicas que el BOOKING-GUARD bloquea durante una reserva
# pendiente (transición Cita→Venta prohibida mientras el cliente eligió un slot).
_RETAIL_TOOL_NAMES = {
    "search_catalog",
    "add_to_cart",
    "checkout_order",
    "get_order",
    "modify_order",
    "cancel_order",
}


def _is_purchase_request(message: str | None) -> bool:
    """True si el mensaje declara intención de compra (comprar, unidades,
    carrito, repuesto, agregar...). NO incluye "filtro"/"aceite" sueltos (un
    "cambio de aceite" es un servicio): por eso también se usa el estado del
    cache (catálogo/carrito) como señal de flujo de venta activo."""
    return bool(_PURCHASE_INTENT_RE.search(message or ""))


def _is_booking_request(message: str | None) -> bool:
    """True si el mensaje pide explícitamente citas/servicios (agendar,
    reagendar, cita, turno, reparación, cambio de aceite...). Rompe el
    aislamiento de flujo para volver a la agenda."""
    return bool(_BOOKING_REQUEST_RE.search(message or ""))


def _has_active_purchase_flow(conversation_id: str | None, message: str | None) -> bool:
    """True si en esta conversación hay una venta en curso: el cache del
    orquestador tiene catálogo consultado (search_catalog) o ítems en el
    carrito, o bien el mensaje mismo declara intención de compra."""
    entry = get_cart_cache(conversation_id)
    if entry and (entry.get("items") or entry.get("products")):
        return True
    return _is_purchase_request(message)


def _retail_flow_locked(business_model: str, conversation_id: str | None, message: str | None) -> bool:
    """True cuando el agente debe exponer SOLO tools retail (y desactivar el
    atajo de reserva): tenant híbrido, hay un flujo de venta activo y el
    mensaje NO pide explícitamente citas/servicios."""
    if business_model != "hybrid":
        return False
    if not _has_active_purchase_flow(conversation_id, message):
        return False
    if _is_booking_request(message):
        return False
    return True


def _slot_selection_pending(
    business_model: str,
    conversation_id: str | None,
    tenant_id: str,
    message: str | None,
    reminder_pending: bool = False,
    context: list[dict] | None = None,
) -> bool:
    """True si el cliente acaba de responder con un número/ordinal a la lista de
    horarios que check_availability devolvió y que el agente ya mostró
    (p.ej. '7, carlos'), y ese número apunta a un slot REAL del cache.

    Cuando esto es True, NO hay transición libre a la venta: el agente TIENE
    OBLIGACIÓN de reservar ese slot (create_appointment o el atajo
    _try_direct_book), NUNCA saltar al catálogo. Se bloquea:
      - la selección de productos por opción (_try_direct_cart_selection);
      - las tools retail del LLM (BOOKING-GUARD en el loop);

    Restricciones para no robarle el número a la venta: si el mensaje tiene
    selecciones de carrito por opción ('2 de la opción 1') o palabras de compra
    ('3 unidades del filtro'), NO es un slot (el índice pertenece al carrito).

    Tampoco es slot cuando la última pregunta del asistente fue de GESTIÓN de
    cita (reagendar/cancelar): ahí el número elige profesional/horario de una
    cita EXISTENTE, no un slot de reserva nueva.
    """
    if business_model not in ("services", "hybrid") or reminder_pending:
        return False
    if _last_assistant_asks_manage(context):
        return False
    if not message or not message.strip():
        return False
    # Frase de CANTIDAD × producto ("2 de la opción 1", "3 unidades de la
    # opción 5") es inconfundiblemente del carrito → NO es slot.
    if _CART_OPTION_QTY_RE.search(message):
        return False
    # Patrón genérico de selección de opción ("opción 2") combinado con un
    # flujo de compra activo (catálogo/carrito en cache) también pertenece a la
    # venta, NO a la agenda.
    if _parse_option_selections(message) and _has_active_purchase_flow(conversation_id, message):
        return False
    if _is_purchase_request(message):
        return False
    selection = _parse_slot_selection(message)
    if selection is None:
        return False
    stored = get_stored_slots(conversation_id)
    if not stored or stored.get("tenant_id") != tenant_id:
        return False
    slots = stored.get("slots") or []
    if not slots:
        return False
    idx, _ = selection
    return 1 <= idx <= len(slots)


# ---------------------------------------------------------------------------
# Catálogo grande (Nivel A/B por umbral): con >N productos activos, "qué
# venden"/"qué productos tienen" NO debería desencadenar un listado masivo en el
# chat. El interceptor determinista _try_big_catalog_redirect deriva la consulta
# GENÉRICA a la URL pública de la vitrina web del tenant (generada por Laravel
# vía slug + central_domain). Las consultas ESPECÍFICAS (con nombre/categoría de
# producto) siguen el flujo normal: search_catalog con keyword (Nivel B).
# ---------------------------------------------------------------------------
_BROAD_CATALOG_PHRASE_RE = re.compile(
    r"(?:qu[eé]\s+(?:productos\s+)?(?:venden|vende|vendes|tienen|tiene|"
    r"tienes|ofrecen|ofrece|manejan|maneja|hay)\s*\??|"
    r"qu[eé]\s+(?:es|hay)\s+en\s+(?:el|la)\s+(?:cat[aá]logo|tienda)|"
    r"cat[aá]logo(?:\s+completo)?|"
    r"listad\w*\s+de\s+productos|"
    r"todos?\s+(?:los\s+)?(?:productos|repuestos|art[ií]culos)|"
    r"todo\s+lo\s+que\s+venden)",
    re.IGNORECASE,
)
_BROAD_CATALOG_TAIL_STOP = {
    "de", "del", "en", "el", "la", "los", "las", "a", "al", "para", "con",
    "por", "que", "o", "y", "u", "su", "sus", "tu", "tus", "me", "mi", "mis",
    "le", "les", "hay", "tiene", "tienen", "ofrecen", "vende", "venden",
    "manejan", "quiero", "quieres", "quisiera", "necesito", "puede", "pueden",
    "podrias", "puedes", "ver", "verlos", "verlas", "verla", "verlo", "ver",
    "mostrar", "muestrame", "ensename", "ensenar", "dame", "dar", "pasame",
    "pasar", "favor", "porfavor", "porfa", "gracias", "hola", "buenas",
    "buenos", "bien", "todos", "todas", "todo", "toda", "igual", "asi",
    "algo", "entonces", "tambien", "quieren", "quiere", "han", "seria",
    "serian", "queria", "prefiero", "prefieres", "venta", "ofrecer", "tienda",
}


def _is_broad_catalog_query(message: str | None) -> bool:
    """True si el mensaje pide el catálogo COMPLETO de forma genérica ("qué
    venden", "qué productos tienen", "catálogo"). False si nombra un producto o
    categoría concreta ("qué venden de aceite", "quiero un ventilador") — esas
    consultas son ESPECÍFICAS (Nivel B) y usan search_catalog con keyword."""
    if not message or not message.strip():
        return False
    if not _BROAD_CATALOG_PHRASE_RE.search(message):
        return False
    tail = _BROAD_CATALOG_PHRASE_RE.sub(" ", message or "")
    tail = re.sub(r"[^a-záéíóúñü\s]", " ", _strip_accent(tail).lower())
    words = [w for w in tail.split() if w and w not in _BROAD_CATALOG_TAIL_STOP]
    return not any(len(w) >= 3 for w in words)


def _catalog_large(config: dict) -> bool:
    """True si el tenant supera el umbral de catálogo grande (products activos
    > threshold). La config la puebla main.py desde la BD compartida
    (active_products_count) y Settings (catalog_large_threshold, default 50)."""
    count = config.get("active_products_count")
    if count is None:
        return False
    threshold = int(config.get("catalog_large_threshold") or 50)
    return int(count) > threshold


def _catalog_large_section(business_model: str, landing_url: str) -> str:
    """Sección Nivel A/B de catálogo grande (fuente ÚNICA de texto).

    La usan _PROMPT_RETAIL/_PROMPT_HYBRID (cuando reciben landing_url directo,
    p.ej. en tests) Y el particionador del prompt (_build_volatile_prompt_tail),
    que la coloca en la COLA VOLÁTIL: depende de active_products_count
    ('contadores') y de la URL, así que si quedara dentro del núcleo estable
    invalidaría la caché de prefijo cuando el catálogo cruce el umbral."""
    if business_model == "retail":
        return (
            "\n\n═══ CATÁLOGO GRANDE (PRIORIDAD ABSOLUTA) ═══\n"
            "Este negocio tiene un catálogo MUY GRANDE (más de 50 productos activos). "
            "LISTAR TODO EN EL CHAT ESTÁ PROHIBIDO: overwhelm al cliente, es inútil y el "
            "limite de caracteres de WhatsApp lo truncaría igualmente.\n\n"
            "NIVEL A — CONSULTA GENÉRICA (ej. 'qué venden', 'qué productos tienen', 'catálogo'):\n"
            "Comparte la URL del catálogo web: {landing_url} e invita a buscar por "
            "nombre o categoría específica en la vitrina.\n\n"
            "NIVEL B — BÚSQUEDA ESPECÍFICA (ej. 'aceite', 'pastillas de freno', 'bujías'):\n"
            "Usa search_catalog con el término exacto y muestra SOLO los 3-5 productos más "
            "relevantes, con precio. NUNCA muestres todo."
        ).format(landing_url=landing_url)
    return (
        "\n\n═══ CATÁLOGO GRANDE (PRIORIDAD ABSOLUTA) ═══\n"
        "Este negocio tiene un catálogo MUY GRANDE (más de 50 productos activos) y "
        "TAMBIÉN servicios del taller. LISTAR TODO EL CATÁLOGO EN EL CHAT ESTÁ "
        "PROHIBIDO: overwhelm al cliente y el límite de caracteres de WhatsApp lo "
        "truncaría igualmente.\n\n"
        "NIVEL A — CONSULTA GENÉRICA del catálogo de productos (ej. 'qué venden', "
        "'qué productos tienen', 'catálogo'):\n"
        "Comparte la URL del catálogo web: {landing_url} e invita a buscar por "
        "nombre o categoría específica en la vitrina (NUNCA listes cientos de "
        "productos en el chat). La vitrina web muestra el catálogo completo.\n\n"
        "NIVEL B — BÚSQUEDA ESPECÍFICA de productos (ej. 'aceite', 'pastillas de "
        "freno', 'bujías'):\n"
        "Usa search_catalog con el término exacto y muestra SOLO los 3-5 productos "
        "más relevantes, con precio. NUNCA muestres todo el catálogo."
    ).format(landing_url=landing_url)


async def _try_big_catalog_redirect(
    message: str | None,
    tenant_id: str,
    conversation_id: str | None,
    business_model: str,
    config: dict,
    reminder_pending: bool = False,
) -> dict | None:
    """Interceptor determinista de catálogo grande (Nivel A): si el tenant tiene
    más de `catalog_large_threshold` productos activos y el cliente pregunta por
    el catálogo de forma GENÉRICA ("qué venden", "qué productos tienen"), se le
    comparte directamente la URL pública de la vitrina web en lugar de listar
    cientos de productos en el chat.

    Guardas para no romper flujos existentes:
      - solo retail/hybrid (los 'services' no tienen catálogo de venta);
      - nunca en flujo de recordatorio;
      - nunca si hay intención de agenda (booking);
      - nunca si la conversación ya tiene catálogo/carrito cacheado (el cliente
        está en plena venta y los atajos numéricos de selección lo necesitan);
      - consultas ESPECÍFICAS (con nombre/categoría) NO derivan → search_catalog
        normal con keyword (Nivel B)."""
    if reminder_pending:
        return None
    if business_model not in ("retail", "hybrid"):
        return None
    if _is_booking_request(message):
        return None
    if not _catalog_large(config):
        return None
    landing_url = config.get("catalog_landing_url")
    if not landing_url:
        return None
    if not _is_broad_catalog_query(message):
        return None
    if get_catalog_products(conversation_id):
        return None
    cart = get_cart_cache(conversation_id)
    if cart and (cart.get("items") or cart.get("products")):
        return None
    count = config.get("active_products_count", 0)
    logger.info(
        "BIG-CATALOG redirect (conv=%s tenant=%s count=%s url=%s)",
        conversation_id, tenant_id, count, landing_url,
    )
    return {
        "reply": (
            f"¡Claro! Tenemos más de {count} productos en nuestro catálogo. "
            f"Puedes verlos todos en nuestra tienda web: {landing_url} 🛍️\n"
            "¿Buscas algo específico? Dime el nombre o la categoría y te "
            "lo busco al instante."
        ),
        "tool_calls": [],
        "conversation_id": conversation_id,
    }


# ---------------------------------------------------------------------------
# Checkout Trigger (persistencia del carrito): con ítems en el carrito y un
# mensaje de cierre ("confirmar", "proceder", "finalizar", "listo"), el agente
# DEBE escalar a checkout_order inmediatamente (pidiendo los datos que falten:
# pago/entrega), NUNCA relistar el catálogo ni reiniciar la venta.
# ---------------------------------------------------------------------------
_CHECKOUT_CONFIRM_RE = re.compile(
    r"\b(?:confirm\w*|proced\w*|finaliz\w*|listo|adelante|dale|termin\w*|"
    r"cerr\w*|complet\w*|realiz\w*\s*(?:el|mi)?\s*(?:pedido|compra|pago)|"
    r"me\s+lo\s+llevo|quiero\s+comprar|quiero\s+(?:el|mi)\s+pedido|"
    r"llevo\s+todo|env[ií]a\w*\s+pedido|proces\w*)\b",
    re.IGNORECASE,
)
# Método de pago detectado en el mensaje ('zelle', 'efectivo', 'pago movil'...)
_PAYMENT_METHOD_RE = re.compile(
    r"\b(zelle|efectivo|cash|pago\s*m[oó]vil|m[oó]vil|transferencia|"
    r"tarjeta|punto\s*de\s*venta|divisas)\b",
    re.IGNORECASE,
)
# Etiquetas AMIGABLES para el cliente. Laravel guarda los ENUMs
# (PAGO_MOVIL, ZELLE, PICKUP...) y antes se mostraban crudos en WhatsApp:
# "Pago: PAGO_MOVIL. Retiro en el local (PICKUP)". Para una interfaz
# conversacional se ve mucho mas profesional "Pago Móvil · Retiro en tienda".
_PAYMENT_LABELS = {
    "PAGO_MOVIL": "Pago Móvil",
    "ZELLE": "Zelle",
    "TRANSFERENCIA": "Transferencia",
    "EFECTIVO": "Efectivo",
    "USDT": "USDT",
    "TARJETA": "Tarjeta",
    "DEPOSITO": "Depósito",
}

_DELIVERY_LABELS = {
    "PICKUP": "Retiro en tienda",
    "HOME": "Envío a domicilio",
    "DELIVERY": "Envío a domicilio",
}


def _payment_label(code: Any) -> str:
    """Enum de Laravel → etiqueta legible ("PAGO_MOVIL" → "Pago Móvil")."""
    key = str(code or "").strip().upper()
    if key in _PAYMENT_LABELS:
        return _PAYMENT_LABELS[key]
    return key.replace("_", " ").capitalize() or "—"


def _delivery_label(code: Any) -> str:
    """Enum de entrega → etiqueta legible ("PICKUP" → "Retiro en tienda")."""
    key = str(code or "").strip().upper()
    return _DELIVERY_LABELS.get(key, key.replace("_", " ").capitalize() or "Retiro en tienda")


def _fulfillment_text(order: dict) -> str:
    """'Retiro en tienda' o 'Envío a domicilio' a partir de la orden."""
    return _delivery_label((order or {}).get("fulfillment_type"))


_PAYMENT_METHOD_MAP = {
    "zelle": "ZELLE",
    "efectivo": "EFECTIVO",
    "cash": "EFECTIVO",
    "divisas": "EFECTIVO",
    "pago movil": "PAGO_MOVIL",
    "pago móvil": "PAGO_MOVIL",
    "movil": "PAGO_MOVIL",
    "móvil": "PAGO_MOVIL",
    "transferencia": "PAGO_MOVIL",
    "tarjeta": "PAGO_MOVIL",
    "punto de venta": "PAGO_MOVIL",
}
# Asentimiento corto: el cliente que YA está en un flujo de checkout y responde
# 'sí'/'ok'/'dale' a la pregunta de datos pendientes continúa ese flujo (NUNCA
# se interrumpe para relistar el catálogo).
_CHECKOUT_ACK_RE = re.compile(
    r"\b(?:s[ií]|ok|okay|dale|claro|listo|adelante|confirm\w*|correcto|de\s+acuerdo)\b",
    re.IGNORECASE,
)
# Entrega: 'retiro'/'pickup' → PICKUP; 'envío/domicilio' → entrega.
_PICKUP_RE = re.compile(r"\b(?:retir\w*|pickup|local|tienda)\b", re.IGNORECASE)
# Ciudad de entrega LOCAL (17-dic): el negocio entrega SOLO en Barquisimeto.
# La dirección de un pedido a domicilio debe mencionar la ciudad (o su estado
# Lara / abreviatura Bqto) para considerarse entregable; si no, se pide de
# nuevo (ver _try_checkout_confirmation).
_DELIVERY_LOCAL_RE = re.compile(r"\b(?:barquisimeto|bqto|lara)\b", re.IGNORECASE)
_DELIVERY_RE = re.compile(r"\b(?:env[ií]o\w*|domicilio|entrega\w*|delivery)\b", re.IGNORECASE)
# "N de la opción M" / "N unidades de la opción M" — frase de CANTIDAD ×
# producto que pertenece al carrito, NUNCA a la selección de un slot de agenda.
_CART_OPTION_QTY_RE = re.compile(
    r"\b\w+(?:\s+unidades?)?\s+de(?:\s+la|\s+las|\s+los|\s+el)?\s+opci[oó]n",
    re.IGNORECASE,
)
# Palabras "meta" del flujo de checkout que NUNCA forman parte del nombre del
# cliente (método de pago, entrega, asentimientos, verbos de cierre, negaciones
# y conectores). Se usan en _extract_customer_name_checkout para separar el
# nombre suelto ("carlos zapata efectivo" → "Carlos Zapata") del resto del
# pedido sin inventar nombres a partir de palabras de trámite.
_CHECKOUT_STOP_WORDS = {
    # métodos de pago
    "zelle", "efectivo", "cash", "divisas", "movil", "móvil", "pago", "pagos",
    "pagó", "pagar", "paga", "pagando", "transferencia", "transferir", "tarjeta",
    "punto", "puntos", "costo", "costos", "monto",
    # verbos de trámite que el cliente escribe solos ("procesar", "cancela...")
    # y NUNCA son un nombre (bug en vivo 09-dic: "Procesar" y "Cancela Ambas
    # Órdenes" quedaron como customer_name).
    "procesar", "procesa", "proceso", "procesando", "cancela", "cancelo",
    "canceló", "anula", "anular", "anulo", "elimina", "eliminar", "ambas",
    "ambos", "ordenes", "órdenes", "mis", "tus",
    # entrega
    "retiro", "retirar", "retira", "pickup", "local", "tienda", "envio", "envío",
    # "retiro en sucursal" metia "Sucursal" dentro del nombre del cliente.
    "sucursal", "sucursales", "oficina", "almacen", "almacén", "esquina",
    "av", "avenida", "calle",
    "enviar", "envia", "envía", "domicilio", "entrega", "entregar", "delivery",
    # asentimientos / cierre
    "si", "sí", "ok", "okay", "dale", "claro", "listo", "adelante", "confirmo",
    "confirmar", "confirma", "confirmado", "correcto", "acuerdo", "finalizar",
    "finaliza", "finalizo", "proceder", "procede", "cerrar", "completar",
    "completa", "realizar", "realiza", "pedido", "pedir", "pedi", "compra",
    "comprar", "comprando", "quiero", "quiere", "necesito", "hace", "falta",
    "crear", "crea", "orden",
    # conectores / articulos sueltos (nunca son un nombre por si solos)
    "en", "el", "la", "los", "las", "del", "y", "o", "por", "para", "con",
    # gestion de citas (no son nombre)
    "agendar", "agenda", "agendo", "reservar", "reserva", "cita", "citas",
    "turno", "turnos", "horario", "reagendar", "cancelar",
    # limpiar el carrito (no son nombre)
    "vacia", "vaciar", "vaciarlo", "vaciamos", "limpia", "limpiar", "limpiarlo",
    "borra", "borrar", "borralo", "reinicia", "reiniciar", "carrito",
    # negaciones (no son nombre)
    "no", "nada", "nunca", "tampoco", "mas", "más",
    # verbos/comandos que pueden abrir la frase
    "cambiar", "cambie", "cambio", "poner", "ponle", "dime", "diga", "llamar",
    "llamarle", "nombre", "deber", "debes",
    # conectores / muletillas
    "con", "sin", "por", "para", "de", "del", "la", "el", "los", "las", "un",
    "una", "unos", "unas", "y", "e", "o", "u", "como", "donde", "cuando",
    "que", "a", "al", "se", "te", "tu", "les", "le", "lo", "es", "son",
    "ya", "tengo", "tiene", "esta", "este", "hay", "hola", "buenas",
    "me", "mi", "algo", "otro", "otra", "mas", "más",
}


def _detect_checkout_confirm(message: str | None, business_model: str, reminder_pending: bool) -> bool:
    """True si el mensaje es una confirmación de cierre de pedido con carrito
    activo y el contexto es de venta (retail/hybrid), no un flujo de reserva."""
    if business_model not in ("retail", "hybrid") or reminder_pending:
        return False
    text = (message or "").strip()
    if not text:
        return False
    # La reserva gana sobre el carrito si el número responde a una lista de slots.
    return bool(_CHECKOUT_CONFIRM_RE.search(text))


def _extract_payment_method(message: str | None) -> str | None:
    """Devuelve el método de pago (PAGO_MOVIL/ZELLE/EFECTIVO) si el mensaje lo
    menciona, si no None (hay que pedirlo)."""
    m = _PAYMENT_METHOD_RE.search(message or "")
    if not m:
        return None
    raw = m.group(1).strip().lower()
    return _PAYMENT_METHOD_MAP.get(raw) or "PAGO_MOVIL"


def _extract_delivery(message: str | None) -> str:
    """'PICKUP' si el cliente retira, 'HOME' si pide entrega a domicilio.
    Defensivo: por defecto PICKUP (la entrega pide dirección y eso se negocia
    después del checkout)."""
    if _PICKUP_RE.search(str(message or "")):
        return "PICKUP"
    if _DELIVERY_RE.search(str(message or "")):
        return "HOME"
    return "PICKUP"


def _extract_delivery_mentioned(message: str | None) -> str | None:
    """Solo devuelve PICKUP/HOME si el mensaje menciona explícitamente la forma
    de entrega; None si no la menciona (no se debe pisar lo acumulado)."""
    if _PICKUP_RE.search(str(message or "")):
        return "PICKUP"
    if _DELIVERY_RE.search(str(message or "")):
        return "HOME"
    return None


# ---------------------------------------------------------------------------
# Direccion de entrega (texto libre). Antes el checkout guardaba el CODIGO
# ('HOME') en orders.delivery_address y el negocio no sabia a donde enviar.
# ---------------------------------------------------------------------------
_ADDRESS_HINT_RE = re.compile(
    r"\b(?:calle|avenida|av|via|km|kil[oó]metros?|casa|sector|urbanizacion|"
    r"res|residencias|piso|apto|apartamento|local|galpon|esquina|autopista|"
    r"carretera|margen|altura|numero|s/n|bloque)\b",
    re.IGNORECASE,
)
_ADDRESS_MIN_WORDS = 2


# ---------------------------------------------------------------------------
# Asesoría de ACEITE: si el cliente pide "aceite" sin viscosidad, se pregunta
# antes de listar o agregar (evita vender 20W-50 mineral a quien necesita
# 15W-40 semisintético).
# ---------------------------------------------------------------------------
_OIL_REQUEST_RE = re.compile(r"\baceites?\b", re.IGNORECASE)
_VISCOSITY_RE = re.compile(r"\b\d{1,2}\s*w\s*-?\s*\d{2}\b", re.IGNORECASE)
_OIL_ADVICE_CACHE: dict[str, float] = {}
_OIL_ADVICE_TTL = 1800  # 30 min


def _catalog_viscosities(conversation_id: str | None) -> list[str]:
    """Viscosidades reales del catalogo cacheado (p.ej. 15W-40, 20W-50)."""
    found = []
    for _p in get_catalog_products(conversation_id):
        _name = str(_p.get("name") or "")
        for _m in _VISCOSITY_RE.finditer(_name):
            _v = re.sub(r"\s+", "", _m.group(0)).upper()
            if _v not in found:
                found.append(_v)
    return found


def _oil_advice_shortcut(message: str | None, conversation_id: str | None) -> dict | None:
    """Pregunta la viscosidad cuando el cliente pide aceite sin especificarla.
    Devuelve None si no aplica (ya la dio, ya se preguntó, o no es aceite)."""
    text = (message or "").strip()
    if not text or _VISCOSITY_RE.search(text):
        return None
    if not _OIL_REQUEST_RE.search(_strip_accent(text)):
        return None
    # "filtro de aceite" / "cambio de aceite" no son una compra de aceite.
    if re.search(r"(filtro|cambio)\s+de\s+aceite", _strip_accent(text).lower()):
        return None

    _last = _OIL_ADVICE_CACHE.get(conversation_id or "")
    if _last and (time.time() - _last) < _OIL_ADVICE_TTL:
        return None  # ya se preguntó: no se repite

    _vis = _catalog_viscosities(conversation_id)
    _options = " / ".join(_vis) if _vis else "15W-40 (semisintético) / 20W-50 (mineral)"
    _OIL_ADVICE_CACHE[conversation_id or ""] = time.time()

    return _shortcut_response(
        "¿Qué viscosidad necesita tu motor? Tenemos " + _options + ". "
        "Dime cuál usas (y, si quieres, el modelo de tu vehículo) y te digo el precio exacto.",
        conversation_id,
    )


_FILTER_REQUEST_RE = re.compile(r"\bfiltros?\b", re.IGNORECASE)


async def _filter_shortcut(
    message: str | None,
    conversation_id: str | None,
    tenant_id: str | None = None,
    http_client: Any = None,
) -> dict | None:
    """Si el cliente pide un FILTRO (y no aceite), muestra los filtros reales del
    catalogo. Evita que el LLM, con el contexto de una asesoria de aceite
    reciente, responda con aceites."""
    text = (message or "").strip()
    if not text:
        return None
    if not _FILTER_REQUEST_RE.search(text):
        return None
    # "filtro de aceite" es un pedido de FILTRO; solo se descarta si habla de
    # aceite SIN mencionar filtro ("quiero aceite").
    if re.search(r"\baceites?\b", _strip_accent(text)) and not _FILTER_REQUEST_RE.search(text):
        return None

    filters = [
        p for p in get_catalog_products(conversation_id)
        if "filtro" in _strip_accent(str(p.get("name") or "")).lower()
    ]
    if not filters and tenant_id and http_client is not None:
        # Sin catalogo cacheado (el cliente no llego por el listado): se busca.
        try:
            _res = await _search_catalog(tenant_id, {"query_text": "filtro"}, http_client, conversation_id)
            _prods = (_res or {}).get("products") or []
            store_catalog_products(conversation_id, tenant_id, _prods)
            store_catalog_combos(conversation_id, tenant_id, (_res or {}).get("combos") or [])
        except Exception:
            return None
        filters = [
            p for p in get_catalog_products(conversation_id)
            if "filtro" in _strip_accent(str(p.get("name") or "")).lower()
        ]
    if not filters:
        return None

    lines = ["🛍️ *Filtros disponibles:*"]
    for i, _p in enumerate(filters[:10], 1):
        _stock = int(_p.get("stock") or 0)
        lines.append(
            f"{i}️⃣ {_p.get('name')} — ${_as_float(_p.get('price'), 0):.2f}"
            + ("" if _stock > 0 else " (agotado)")
        )
    lines.append("\nDime el número y para qué vehículo es, y lo agrego al carrito.")

    return _shortcut_response("\n".join(lines), conversation_id)


def _combos_block(conversation_id: str | None, start_index: int = 1) -> str:
    """Bloque de combos disponibles, numerados desde `start_index`
    (los productos van 1..N, los combos N+1..). Asi el cliente puede elegir
    cualquiera de la lista y el atajo determinista lo resuelve igual."""
    combos = [c for c in get_catalog_combos(conversation_id) if c.get("available")]
    if not combos:
        return ""
    lines = ["🛢️ *Combos:*"]
    _i = start_index
    for _c in combos:
        lines.append(f"{_i}️⃣ {_c.get('name')} — ${_as_float(_c.get('price'), 0):.2f}")
        _i += 1
    return "\n".join(lines)


_CATALOG_QUERY_RE = re.compile(
    r"(?:que\s+(?:venden|ofrecen|tienen)|que\s+productos|productos\s+que\s+venden|"
    r"mu[eé]strame\s+(?:el\s+|los\s+)?(?:catalogo|productos)|lista\s+de\s+productos|"
    r"(?:m[aá]s\s+)?informaci[oó]n\b|info\b)",
    re.IGNORECASE,
)


async def _catalog_shortcut(
    message: str | None,
    conversation_id: str | None,
    tenant_id: str | None,
    http_client: Any = None,
) -> dict | None:
    """Listado del catalogo SIN pasar por el LLM: productos numerados desde 1
    (los indices del carrito son solo de productos) + los combos aparte, sin
    numeros. Asi el cliente ve los combos y 'la 3' sigue siendo el producto 3."""
    text = (message or "").strip()
    if not text or not _CATALOG_QUERY_RE.search(_strip_accent(text)):
        return None

    products = get_catalog_products(conversation_id)
    combos = get_catalog_combos(conversation_id)

    # Siempre se refresca desde la BD: la cache puede tener una lista parcial
    # (una busqueda filtrada) y el catalogo debe coincidir con la base.
    if tenant_id and http_client is not None:
        try:
            _res = await _search_catalog(tenant_id, {}, http_client, conversation_id)
            # _search_catalog no cachea productos (lo hace execute_tool): se
            # hace aca para que el listado y 'la N' compartan la misma lista.
            store_catalog_products(conversation_id, tenant_id, (_res or {}).get("products") or [])
        except Exception as e:
            logger.warning("catalog shortcut: fallo al buscar (%s)", e)
            return None
        products = get_catalog_products(conversation_id)
        combos = get_catalog_combos(conversation_id)
        logger.info("catalog shortcut: %d productos, %d combos", len(products), len(combos))

    if not products and not combos:
        return None

    _ok_combos = [c for c in combos if c.get("available")]
    lines = []
    _n = 0

    # COMBOS PRIMERO (campana de Facebook), numerados: 1..N
    if _ok_combos:
        lines.append("🛢️ *Combos:*")
        for _c in _ok_combos:
            _n += 1
            lines.append(f"{_n}️⃣ {_c.get('name')} — ${_as_float(_c.get('price'), 0):.2f}")
        lines.append("")

    lines.append("🛍️ *Productos:*")
    for _p in products[:20]:
        _n += 1
        _stock = int(_p.get("stock") or 0)
        _brand = str(_p.get("brand") or "").strip()
        _line = f"{_n}️⃣ {_p.get('name')} — ${_as_float(_p.get('price'), 0):.2f}"
        if _brand:
            _line = f"{_n}️⃣ [{_brand}] {_p.get('name')} — ${_as_float(_p.get('price'), 0):.2f}"
        if _stock <= 0:
            _line += " (agotado)"
        lines.append(_line)

    # Guardar la lista EXACTA mostrada (numeracion 1..N) para que "la 2"
    # apunte a lo que el cliente vio, no al catalogo completo.
    _shown = [dict(c, kind="combo") for c in _ok_combos] + [
        dict(p, kind="product") for p in products[:20]
    ]
    if tenant_id:
        store_catalog_display(conversation_id, tenant_id, _shown)

    lines.append("")
    lines.append("Indícame el número o nombre (producto o combo) y la cantidad.")
    return _shortcut_response("\n".join(lines), conversation_id)


_COMBO_REQUEST_RE = re.compile(r"\bcombos?\b", re.IGNORECASE)


def _cart_has_other_kind(conversation_id: str | None, kind: str) -> bool:
    """True si el carrito tiene items de un tipo distinto (combo vs producto).
    Se usa para EVITAR MEZCLAR: al cambiar de tipo se vacia el carrito."""
    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    return any((it.get("kind") or "product") != kind for it in items)


def _combo_list_shortcut(
    message: str | None,
    conversation_id: str | None,
    tenant_id: str | None = None,
) -> dict | None:
    """Lista los combos disponibles cuando el cliente pregunta por ellos.
    NUMERADOS 1..N y la lista exacta queda cacheada (store_catalog_display):
    el cliente ve una lista numerada y responde '1' — si no se guarda, la
    selección cae al LLM y saluda (bug en vivo 08-dic-2026: 'muéstrame los
    combos' -> '1' -> saludo). En ESTA lista no hay productos, así que los
    números de combos no se mezclan con nada."""
    text = (message or "").strip()
    if not text or not _COMBO_REQUEST_RE.search(_strip_accent(text)):
        return None

    combos = get_catalog_combos(conversation_id)
    if not combos:
        return None

    # Si el cliente pide/agrega un combo, que lo ejecute el matcher por nombre
    # (esta lista es solo para "¿tienen combos?").
    if re.match(r"^\s*(?:quiero|agrega|agregar|dame|llévate|lleva|anota|pon)\b", _strip_accent(text)):
        return None

    # Si el mensaje ya nombra un combo del catalogo (prefijo de 2-3 tokens),
    # no listar todo: que el matcher por nombre lo resuelva o lo agregue.
    _norm = _strip_accent(text).lower()
    _msg_stems = [_stem_word(t) for t in re.findall(r"[a-zá-úñ0-9]+", _norm)]
    for _c in combos:
        _name = _strip_accent(str(_c.get("name") or "")).lower().strip()
        _name_stems = [_stem_word(t) for t in re.findall(r"[a-zá-úñ0-9]+", _name)]
        for _k in (3, 2):
            if _k <= len(_name_stems) and _has_token_sequence(_msg_stems, _name_stems[:_k]):
                return None

    _ok_combos = [c for c in combos if c.get("available")]
    if not _ok_combos:
        return _shortcut_response(
            "Ahora mismo no tenemos combos disponibles. Puedo armarte el pedido con productos individuales.",
            conversation_id,
        )

    lines = ["🛍️ *Combos disponibles:*"]
    for _i, _c in enumerate(_ok_combos, start=1):
        lines.append(f"{_i}️⃣ {_c.get('name')} — ${_as_float(_c.get('price'), 0):.2f}")

    # Guardar la lista EXACTA mostrada para que '1' apunte al primer combo
    # (mismo invariante que _catalog_shortcut: lo mostrado = lo cacheado).
    # MISMA forma que _search_catalog en tools.py: 'id' = combo_id y 'filters'
    # normalizado — _merge_cart_resolved descarta entradas sin 'id' (bug en
    # vivo 08-dic: '1' resolvía vacío -> LLM -> saludo).
    if tenant_id:
        store_catalog_display(
            conversation_id,
            tenant_id,
            [
                {
                    "kind": "combo",
                    "id": c.get("combo_id"),
                    "combo_id": c.get("combo_id"),
                    "name": c.get("name"),
                    "price": c.get("price"),
                    "stock": 1,
                    "base_product_id": c.get("base_product_id"),
                    "base_quantity": c.get("base_quantity"),
                    "filters": [
                        {"product_id": f.get("product_id"), "sku": f.get("sku"), "name": f.get("name")}
                        for f in (c.get("compatible_filters") or [])
                    ],
                }
                for c in _ok_combos
            ],
        )

    lines.append("\nDime el número o el nombre del combo y lo agregamos a tu carrito.")
    return _shortcut_response("\n".join(lines), conversation_id)


def _looks_like_question(text: str | None) -> bool:
    t = (text or "").strip().lower()
    if "?" in t or "¿" in t:
        return True
    return bool(re.match(
        r"^(cu[aá]nto|cu[aá]l|como|c[oó]mo|donde|d[oó]nde|cu[aá]ndo|por que|por qu[eé]|"
        r"se puede|hay|disponible)\b", t))


def _normalize_address_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).strip(" .,;:¡!¿?")[:180]


def _extract_address(message: str | None) -> str | None:
    """Direccion de entrega en texto libre ('km 8 via quibor villa nazareno
    calle 6 casa 232'). None si el mensaje no parece una direccion."""
    text = (message or "").strip()
    if not text or len(text) > 200 or _looks_like_question(text) or _NEGATION_RE.match(text):
        return None
    if not _ADDRESS_HINT_RE.search(_strip_accent(text)):
        return None
    clean = _normalize_address_text(text)
    if len(clean.split()) < _ADDRESS_MIN_WORDS:
        return None
    return clean


def _address_from_reply(message: str | None) -> str | None:
    """Cuando el checkout ya pidio la direccion, el turno siguiente ES la
    direccion (aunque no tenga palabras clave tipo 'calle'). Se descartan
    preguntas, negaciones y asentimientos cortos."""
    text = (message or "").strip()
    if not text or len(text) > 200 or _looks_like_question(text):
        return None
    if _NEGATION_RE.match(text):
        return None
    if re.match(r"^\s*(?:si|sí|ok|dale|listo|gracias|de nada|para|otra|cosa)\b", text.lower()):
        return None
    # Nunca es direccion un mensaje que trae datos del checkout: "carlos zapata
    # pago movil envio a domicilio" no es una calle.
    if _extract_payment_method(text) or _extract_delivery_mentioned(text):
        return None
    if _CHECKOUT_STOP_WORDS.intersection(re.findall(r"[a-zá-úñ]+", _strip_accent(text))):
        return None
    clean = _normalize_address_text(text)
    if len(clean.split()) < 2 and not re.search(r"\d", clean):
        return None
    return clean


def _norm_text(text: str | None) -> str:
    t = (text or "").lower().strip()
    for _a, _b in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ü", "u")):
        t = t.replace(_a, _b)
    return t


def _delivery_fee_for(
    tenant_config: dict | None,
    delivery: str,
    subtotal: float,
    address: str | None = None,
) -> float:
    """Costo de envio informativo (USD). Solo DELIVERY; retiro en tienda = 0.
    El backend lo recalcula siempre: esto es solo para avisar al cliente."""
    if (delivery or "").upper() != "HOME":
        return 0.0
    cfg = tenant_config or {}

    free_from = cfg.get("free_delivery_from")
    if free_from is not None and free_from > 0 and subtotal >= float(free_from):
        return 0.0

    # Zona por palabras clave de la direccion (igual que el backend).
    zones = cfg.get("delivery_zones") or []
    if address and zones:
        _addr = _norm_text(address)
        for _z in zones:
            _kws = str(_z.get("keywords") or "")
            for _kw in _kws.replace(";", ",").split(","):
                _kw = _norm_text(_kw)
                if _kw and _kw in _addr:
                    return round(float(_z.get("fee") or 0), 2)

    fee = float(cfg.get("delivery_fee") or 0)
    if fee <= 0:
        return 0.0
    return round(fee, 2)


def _cart_lines(cart: dict | None) -> str:
    items = (cart or {}).get("items") or []
    if not items:
        return "(carrito vacío)"
    lines = "\n".join(
        f"• {it.get('name') or it.get('product_name') or 'Producto'} × "
        f"{it.get('quantity')} — ${_line_total(it.get('price'), it.get('quantity')):.2f}"
        for it in items
    )
    total = cart_total(cart)
    return f"{lines}\n\n💰 Total: ${total:.2f}"


# ---------------------------------------------------------------------------
# Gestión determinista de pedidos por código ORD-XXXX (get_order / cancel_order)
# ---------------------------------------------------------------------------
# El cliente compra y recibe su confirmación con un código ORD-XXXX (nunca un
# UUID interno). Cuando un mensaje menciona un código ORD, el agente consulta
# el pedido REAL vía get_order y:
#   - PENDING → muestra resumen (items, total, vencimiento) y, si el cliente lo
#     CANCELA explícitamente (verbo imperativo, sin negación), ejecuta
#     cancel_order de forma DETERMINISTA (sin LLM).
#   - PAID/LOCKED → respuesta amable: el pedido ya fue PAGADO/procesado y NO
#     admite modificaciones ni cancelación (validación PENDING vs PAID/LOCKED).
#   - CANCELLED → informa que ya fue cancelado.
# La modificación (agregar/retirar productos) se delega al LLM con modify_order
# (solo PENDING); aquí NUNCA se muestran uuids internos ni se ejecuta una tool
# sin antes verificar el estado real del pedido en Laravel.
_ORDER_CODE_RE = re.compile(r"\b(ORD[\s\-–—_]*\d{1,6})\b", re.IGNORECASE)

# Código de cita (booking_code): 6 dígitos, SIEMPRE con una etiqueta explícita
# ("código de cita", "código", "cita", "turno", "#") para evitar falsos
# positivos con números sueltos (precios, fechas, etc.). No requiere prefijo ORD
# porque los códigos de cita de services/hybrid son números puros.
_APPOINTMENT_CODE_RE = re.compile(
    r"(?:"
    r"código\s+de\s+(?:cita|turno)\s*:?\s*(\d{6})|"   # "código de cita: 273636"
    r"código\s*:?\s*(\d{6})|"                          # "código: 273636"
    r"(?:cita|turno)\s*:?\s*(\d{6})|"                  # "cita 273636", "turno 273636"
    r"#\s*(\d{6})(?:\s|$)"                             # "#273636"
    r"\b(\d{6})\b"                                     # "273636" solo (número de 6 dígitos)
    r")",
    re.IGNORECASE,
)

# Consulta de citas del cliente: "mis citas", "ver mis citas", "quien atiende mi
# cita", "cuándo es mi cita", "estado de mi cita", "ver mis turnos".
_APPOINTMENT_QUERY_RE = re.compile(
    r"\b(?:"
    r"mis\s+(?:citas?|turnos?)\b|"
    r"ver\s+(?:mis\s+)?(?:citas?|turnos?)\b|"
    r"citas?\s+(?:pendientes|próximas|programadas|activas)\b|"
    r"qu[eé]?n\s+atiende\s+(?:mi\s+)?cita\b|"
    r"cu[eá]ndo\s+es\s+(?:mi\s+)?cita\b|"
    r"estado\s+de\s+(?:mi\s+)?cita\b|"
    r"qu[eé]\s+cita\s+tengo\b|"
    r"c[\u00f3]mo\s+est[aá]\s+mi\s+cita\b"
    r")",
    re.IGNORECASE,
)

_ORDER_CANCEL_RE = re.compile(
    r"\b(?:canc[eé]l\w*|anul\w*|elimin\w*|dejar\s+sin\s+efecto)\b",
    re.IGNORECASE,
)
# Cancelación dirigida a PEDIDOS/ÓRDENES (no a citas): verbo de cancelación +
# sustantivo de pedido cerca. "cancela ambas órdenes", "anula mi pedido" ✓;
# "cancelar la cita" ✗ (eso es agenda). Sin esto, "cancela ambas órdenes"
# durante un checkout pendiente se capturaba como NOMBRE del cliente y el
# auto-fire creaba una orden NUEVA en vez de cancelar (bug en vivo 09-dic,
# ORD-0060 "Cancela Ambas Órdenes" PAID).
_ORDER_CANCEL_ORDERS_RE = re.compile(
    r"\b(?:canc[eé]l\w*|anul\w*|elimin\w*|dejar\s+sin\s+efecto)\b[^.!?]{0,30}?"
    r"\b(?:pedidos?|ordenes|órdenes|orden|compras?|compra)\b",
    re.IGNORECASE,
)
_ORDER_QUERY_RE = re.compile(
    r"\b(?:estado|consul\w*|averig\w*|qu[eé]\s+pas[oó]|qu[eé]\s+tiene|d[oó]nde\s+va|"
    r"mi\s+pedido|seguimiento|detall\w*|confirma\w*|pag\w*|entreg\w*|recib\w*|"
    r"lleg\w*|saber)\b",
    re.IGNORECASE,
)
_ORDER_MODIFY_RE = re.compile(
    r"\b(?:modific\w*|agreg\w*|a[nñ]ad\w*|agrego|quita\w*|retir\w*|cambi\w*|m[aá]s|"
    r"g[íu]st\w*|otr[oa])\b",
    re.IGNORECASE,
)
_ORDER_NEGATION_RE = re.compile(
    r"\b(?:no\s*(?:lo|la|me|te|le|se|quiero|quieres)?\s*(?:cancel|anul|elimin|dejar))\b",
    re.IGNORECASE,
)

# Verbos que direccionan la MODIFICACIÓN de un pedido: agregar vs retirar.
# Se usan en _resolve_order_modification para construir add_items/remove_items.
# Regla global (whashat-guardian R9): si el mensaje no trae un verbo direccional
# claro (o trae ambos), la intención se delega al LLM en vez de adivinarla.
_ORDER_ADD_VERB_RE = re.compile(
    r"\b(?:agreg\w*|a[nñ]ad\w*|agrego|m[aá]s|otr[oa]|inclu\w*|meter|pon\w*)\b",
    re.IGNORECASE,
)
_ORDER_REMOVE_VERB_RE = re.compile(
    r"\b(?:quit\w*|retir\w*|sac\w*|elimin\w*|remov\w*)\b",
    re.IGNORECASE,
)

# Frases que indican consulta de historial/estado de pedido SIN código ORD.
# Si el mensaje matches pero NO contiene un ORD-XXXX, el agente pide el código
# amablemente (PROHIBIDO decir "no tengo herramientas para consultar").
_ORDER_HISTORY_QUERY_RE = re.compile(
    r"\b(?:qu[eé]\s+pedido\s+teng\w+|mis\s+(?:compras?|pedidos?)|c[oó]mo\s+va\s+mi\s+pedido|"
    r"estad\w+\s+(?:de\s+)?mi\s+pedido|mi\s+pedid\w+|d[oó]nde\s+est[aá]\s+mi\s+pedido|"
    r"tengo\s+alg[uú]n\s+pedido|mis\s+[oó]rdenes?|consult\w+\s+mi\s+pedido)\b",
    re.IGNORECASE,
)

# Referencia EXPLÍCITA al carrito: manda sobre cualquier intención de "modificar"
# el pedido. Bug real: "si agrega una cama mas y 2 planchas AL CARRITO" matcheaba
# _ORDER_MODIFY_RE (agrega/más) y, con un ORD cacheado en la conversación, el
# interceptor de gestión de pedidos lo secuestraba y hacía PATCH sobre la orden
# (que además podía estar vencida) en vez de agregar al carrito.
_CART_REFERENCE_RE = re.compile(
    r"\b(?:carrito|carritos|bolsa)\b|\b(?:al|en|mi|del|el|la|los|las)\s+carrito\b",
    re.IGNORECASE,
)

# El cliente quiere SACAR un producto del carrito (no del pedido).
_REMOVE_FROM_CART_RE = re.compile(
    r"\b(?:quita|quita(?:r|lo|los)?|elimina(?:r)?|saca(?:r)?|borra(?:r)?|retira(?:r)?)\b",
    re.IGNORECASE,
)

# El cliente avisa que el enlace de pago caducó/expiró.
_LINK_EXPIRED_RE = re.compile(
    r"\b(?:link|enlace)\s+de\s+pago\s+(?:ha\s+)?(?:caduc|expir|venci|no\s+funcion)|"
    r"\b(?:el|mi)\s+(?:link|enlace)\s+(?:ya\s+)?(?:caduc|expir|venci)\b",
    re.IGNORECASE,
)

# El cliente quiere VACIAR el carrito entero ("vacia el carrito", "limpia todo").
_CLEAR_CART_RE = re.compile(
    r"\b(?:vac[ií]a(?:r|lo|los)?|limpi[ae]?(?:r|lo)?|borra(?:r|lo)?|reinicia(?:r)?)\b"
    r"(?:\s+\w+){0,3}\s*(?:carrito|todo|todo\s+el\s+carrito)\b",
    re.IGNORECASE,
)

# Consulta libre de métodos de pago (el cliente pregunta CÓMO PAGAR sin cita ni
# pedido en curso). Determinista: NUNCA inventar datos; solo se responde con
# tenants.config.payment_methods reales desde Laravel.
_PAYMENT_INFO_QUERY_RE = re.compile(
    r"\b(?:c[oó]mo\s+(?:les|los|os|puedo|hago\s+para)?\s*pag(?:o|ar)|"
    r"m[eé]todos?\s+de\s+pago|datos\s+(?:del|para)\s*pag|"
    r"pago\s+m[oó]vil|formas?\s+de\s+pago|datos\s+bancarios|"
    r"a\s+qu[eé]\s+(?:cuenta|banco|n[uú]mero|zelle)|"
    r"(?:qué|que)\s+banco\s+(?:son|tienen|usan|usáis)|"
    r"(?:d[oó]nde|c[oó]mo)\s+(?:les|os|le)\s+pago|"
    r"puedo\s+pagar|quiero\s+pagar(?:te|les|$)|"
    # "como la pago", "como pago mi orden", "como hago para pagar"
    r"c[oó]mo\s+(?:les|los|las|os|la|el|le|debo|hago|puedo)\s+pag(?:o|ar)\b|"
    # enlace/link de pago (pasarela online: SyPago, Stripe...)
    r"(?:el\s+)?link\s+de\s+pago|enlace\s+de\s+pago|p[aá]game\s+online|"
    r"link\s+para\s+pagar)\b",
    re.IGNORECASE,
)

# Mensaje con estructura de CHECKOUT (no de pregunta informativa): lleva datos
# de pedido (entrega, nombre, verbo de compra). Se usa para que el atajo de
# "métodos de pago" no secuestre un checkout que menciona "pago móvil".
_LOOKS_LIKE_CHECKOUT = re.compile(
    r"\b(?:retiro\s+en\s+tienda|domicilio|env[ií]o\s+a\s+domicilio|pickup|"
    r"a\s+domicilio|me\s+llamo|mi\s+nombre\s+es|soy\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|"
    r"quiero\s+(?:comprar|el|la|los|las|un|una)\b|"
    r"dame\s+(?:el|la|los|las|un|una)\b|"
    r"agrega\s+(?:el|la|los|las|un|una)\b)\b",
    re.IGNORECASE,
)

# Pronombres/anáforas que referencian el último pedido mencionado en la
# conversación: "cancélalo", "muéstramelo", "¿la puedo cancelar?", "¿cuánto era?".
# Si el mensaje matchea y hay un código ORD cacheado para esta conversación,
# el interceptor reusa ese código sin obligar al cliente a reescribirlo.
_ORDER_ANAPHORA_RE = re.compile(
    r"\b(?:canc[eé]lalo|canc[eé]lala|an[uú]lalo|an[uú]lala|elim[ií]nalo|"
    r"modif[ií]calo|modif[ií]cala|mu[eé]stramelo|mu[eé]stramela|"
    r"v[eé]rlo|v[eé]rla|c[oó]mo\s+est[aá]|c[uú][aá]nto\s+(?:er\w*|es\w*|cuest\w*)|"
    r"(?:lo|la|el|mi)\s+pedid|puedo\s+cancelarl|quiero\s+cancelarl|"
    r"p[aá]samelo|d[eé]jalo|d[eé]jala|sigue\s+(?:pendiente|activo))\b",
    re.IGNORECASE,
)


def _normalize_order_code(raw: str) -> str:
    parts = re.split(r"[^A-Z0-9]", raw.upper())
    nums = "".join(p for p in parts[1:] if p.isdigit())
    return f"ORD-{nums}" if nums else ""


def _order_items_lines(order: dict) -> str:
    items = order.get("items") or []
    if not items:
        return "(sin productos)"
    return "\n".join(
        f"• {it.get('product_name') or 'Producto'} × {it.get('quantity')} — "
        f"${_as_float(it.get('subtotal'), 0.0):.2f}"
        + (f" ({it.get('notes')})" if it.get("notes") else "")
        for it in items
    )


def _order_expiry_label(expires_at: str | None, tenant_tz: str) -> str:
    if not expires_at:
        return ""
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        local = dt.astimezone(ZoneInfo(tenant_tz or "UTC"))
        minutes = int((dt.astimezone(ZoneInfo("UTC")) - datetime.now(ZoneInfo("UTC"))).total_seconds() // 60)
        if minutes <= 0:
            return "expiró (excede las 24h sin confirmarse el pago)"
        if minutes < 60:
            return f"expira en ~{minutes} min (envía pronto la confirmación del pago)"
        if minutes < 24 * 60:
            hours = minutes // 60
            return f"expira en ~{hours}h {minutes % 60}min — vence el {local.strftime('%d/%m a las %H:%M')} (hora del negocio)"
        return f"vence el {local.strftime('%d/%m a las %H:%M')} (hora del negocio)"
    except Exception:
        return str(expires_at)


def _to_tenant_tz(value: Any, tenant_tz: str | None):
    """Convierte un timestamp ISO (que Laravel devuelve en UTC) a la zona del
    negocio. Devuelve None si no se puede parsear.

    Bug real: la ficha y el listado de "mis citas" formateaban el `start_time`
    crudo, así que una cita de las 3:00 PM de Caracas (19:00 UTC) se mostraba
    como "07:00 PM" — la misma cita aparecía dos horas más tarde en el listado
    que en la confirmación de la reserva.
    """
    if not value:
        return None
    try:
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo

        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(ZoneInfo(tenant_tz or "UTC"))
    except Exception:
        return None


def _appointment_when(start_time: Any, tenant_tz: str | None) -> tuple[str, str]:
    """(fecha, hora) de una cita en la zona del negocio: "16/11/2026", "3:00 PM"."""
    dt = _to_tenant_tz(start_time, tenant_tz)
    if dt is None:
        return "", str(start_time or "")
    return dt.strftime("%d/%m/%Y"), dt.strftime("%I:%M %p").lstrip("0")


def _order_is_expired(order: dict) -> bool:
    """True si el pedido PENDING ya cumplió su ventana de pago (expires_at pasada).

    Laravel responde 409 order_not_modifiable + reason=expired a cualquier PATCH
    sobre un pedido vencido; el agente lo detecta ANTES para no secuestrar la
    intención de modificar y dejar que el carrito/LLM responda.
    """
    expires_at = (order or {}).get("expires_at")
    if not expires_at:
        return False
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt <= datetime.now(timezone.utc)
    except (TypeError, ValueError):
        return False


async def _orders_by_phone_reply(
    tenant_id: str,
    customer_phone: str | None,
    conversation_id: str | None,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
) -> dict:
    """Lista el historial de pedidos del cliente por su teléfono (sin ORD).

    Usada cuando el cliente pregunta 'qué pedidos tengo'/'mis compras'/'dónde
    está mi pedido' sin dar el código. Fail-closed: si no hay teléfono válido
    NO se listan pedidos ajenos (misma política de order_forbidden)."""

    def _resp(reply: str) -> dict:
        return {
            "reply": reply,
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    if not _normalize_phone_digits(customer_phone):
        return _resp(
            "No pude identificar tus pedidos desde este chat. Escríbenos por "
            "WhatsApp desde el mismo número con el que hiciste la compra."
        )

    tool_result = await execute_tool(
        "get_customer_orders",
        {},
        tenant_id,
        http_client,
        customer_phone,
        None,
        conversation_id,
        tenant_tz=tenant_tz,
    )
    result = tool_result.get("result") or {}
    error = tool_result.get("error") or result.get("error")

    if error or not (isinstance(result, dict) and result.get("done")):
        code = error.get("code") if isinstance(error, dict) else None
        if code == "order_forbidden":
            return _resp(
                "No pude verificar a quién pertenece el número desde el que escribes. "
                "Usa el mismo número de WhatsApp con el que hiciste la compra."
            )
        logger.warning("get_customer_orders failed: %s", error)
        return _resp("No pude consultar tus pedidos. Intenta de nuevo en unos segundos.")

    orders = result.get("orders") or []
    if not orders:
        return _resp("Aún no tienes pedidos en esta tienda. ¿Te ayudo a armar uno?")

    # Ventana de pago real (08-oct-2026): una orden PENDING cuyo expires_at ya
    # pasó NO se presenta como "pendiente" — se marca Vencido en el badge. El
    # LLM, al listar por su cuenta (el regex no cazaba "mis ordenes" sin
    # tilde), dijo "siguen vigentes en su plazo de 24 horas" con órdenes
    # vencidas desde el 02-oct; ahora el dato sale del expires_at REAL.
    def _is_expired(o: dict) -> bool:
        if (str(o.get("status") or "")).upper() != "PENDING":
            return False
        return _order_expiry_label(o.get("expires_at"), tenant_tz).startswith("expiró")

    def _badge_of(o: dict) -> str:
        if _is_expired(o):
            return "❌ Vencido (plazo de pago expirado)"
        return _status_badge(o.get("status") or "PENDING")

    def _expiry_of(o: dict) -> str:
        if (str(o.get("status") or "")).upper() != "PENDING" or _is_expired(o):
            return ""
        label = _order_expiry_label(o.get("expires_at"), tenant_tz)
        return f"\n   ⏳ {label}" if label else ""

    if len(orders) == 1:
        o = orders[0]
        line = (
            f"📦 {o.get('order_number')} — {_badge_of(o)}\n"
            f"{_order_items_lines(o)}\n"
            f"Total: ${_as_float(o.get('total'), 0.0):.2f} — Pago: {_payment_label(o.get('payment_method'))}. "
            f"{_fulfillment_text(o)}."
            f"{_expiry_of(o)}"
        )
        return _resp(f"📦 *Tienes 1 pedido:*\n\n{line}\n\n¿Deseas consultarlo, modificarlo o cancelarlo?")

    lines = []
    for i, o in enumerate(orders[:10], 1):
        items_txt = ", ".join(
            f"{it.get('quantity')}× {it.get('product_name')}"
            for it in (o.get("items") or [])[:3]
        )
        lines.append(
            f"{_keycap(i)} {o.get('order_number')} — {_badge_of(o)} — "
            f"${_as_float(o.get('total'), 0.0):.2f} ({items_txt})"
            f"{_expiry_of(o)}"
        )
    return _resp(
        f"📦 *Tus pedidos* ({result.get('total', len(orders))}):\n\n"
        + "\n".join(lines)
        + "\n\nEnvíame el código (ORD-XXXX) de uno para verlo, modificarlo o cancelarlo."
    )


def _status_badge(status: str) -> str:
    return {
        "PENDING": "⏳ Pendiente de pago",
        "PAID": "✅ Pagado",
        "LOCKED": "🔒 Bloqueado",
        "PROCESSING": "📦 En preparación",
        "CANCELLED": "❌ Cancelado",
    }.get(status, status or "?")


async def _try_direct_order_manage(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    conversation_id: str | None,
    business_model: str,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Shortcut determinista de GESTIÓN DE PEDIDOS por código ORD-XXXX.

    Reglas:
      1. TODO mensaje que mencione un código ORD-XXXX se gestiona aquí (NUNCA
         cae al checkout trigger ni al carrito: el código es señal inequívoca).
      2. Primero se consulta el estado REAL del pedido (get_order) — nunca se
         cancela ni se muestra información sin verificar en Laravel.
      3. Cancelación directa SOLO si: el mensaje declara cancelar explícitamente
         (verbo imperativo) y NO hay negación. Un pedido PENDING se cancela; un
         PAID/LOCKED/CANCELLED responde la validación PENDING vs PAID/LOCKED.
      4. Modificación (agregar/retirar) se delega al LLM con modify_order; aquí
         se muestra el estado y se pregunta qué cambia.
      5. NUNCA se exponen uuid u otro identificador interno: solo ORD-XXXX.

    Devuelve un dict de respuesta estilo ChatResponse, o None si el mensaje no
    menciona ningún código ORD (deja el flujo normal al LLM)."""
    if business_model not in ("retail", "hybrid"):
        return None
    if not message or not message.strip():
        return None

    text = message.strip()

    # El CARRITO manda: si el cliente menciona el carrito, el mensaje es del flujo
    # de compra (agregar/quitar), NO una gestión del pedido existente — aunque
    # traiga verbos de modificación y haya un ORD cacheado en la conversación.
    if _CART_REFERENCE_RE.search(text):
        logger.info(
            "Order manage skipped: message references the cart (conv=%s) msg=%r",
            conversation_id, text[:80],
        )
        return None

    code_match = _ORDER_CODE_RE.search(text)

    if code_match:
        # Código ORD explícito en el mensaje → usarlo y recordarlo.
        code = _normalize_order_code(code_match.group(0))
        if not code:
            return None
    else:
        # Sin código explícito: ¿es una intención de gestión (cancelar/consultar/
        # modificar) que podría aplicar sobre el último pedido referenciado?
        want_cancel_implicit = bool(_ORDER_CANCEL_RE.search(text))
        want_query_implicit = bool(_ORDER_QUERY_RE.search(text)) or bool(_ORDER_MODIFY_RE.search(text))
        has_manage_intent = want_cancel_implicit or want_query_implicit

        # Pronombres/anáforas que referencian el pedido anterior: "cancélalo",
        # "muéstramelo", "¿la puedo cancelar?", "¿cuánto era?", "modifícalo".
        has_anaphora = bool(_ORDER_ANAPHORA_RE.search(text))

        cached_code = get_last_order_code(conversation_id)
        if cached_code and (has_manage_intent or has_anaphora):
            # Reusar el último código ORD mencionado en esta conversación.
            code = cached_code
            logger.info(
                "Order manage reuse cached code (conv=%s) code=%s cancel=%s query=%s modify=%s anaphora=%s msg=%r",
                conversation_id, code, want_cancel_implicit, want_query_implicit,
                bool(_ORDER_MODIFY_RE.search(text)), has_anaphora, text[:80],
            )
        elif _ORDER_HISTORY_QUERY_RE.search(text) or _ORDER_CANCEL_ORDERS_RE.search(text):
            # Consulta de historial SIN código, o CANCELACIÓN sin código
            # ("cancela ambas órdenes") → listar los pedidos del cliente por su
            # propio número de WhatsApp para que elija cuál (fail-closed:
            # requiere phone). Antes la cancelación sin código caía al checkout
            # trigger, que creaba una orden NUEVA (bug en vivo 09-dic).
            logger.info(
                "Order history/cancel query without code, listing by phone (conv=%s) msg=%r phone=%s",
                conversation_id, text[:80], bool(_normalize_phone_digits(customer_phone)),
            )
            return await _orders_by_phone_reply(
                tenant_id, customer_phone, conversation_id, tenant_tz, http_client
            )
        else:
            return None

    # Guardar el código (explícito o cacheado) como el último ORD referenciado.
    # Se guarda sin status todavía; más abajo, cuando se conoce el estado REAL
    # del pedido, se re-guarda con él para que un pedido cerrado deje de estar
    # "sticky" (get_last_order_code lo purga si no es PENDING).
    store_last_order_code(conversation_id, code)

    want_cancel = bool(_ORDER_CANCEL_RE.search(text))
    cancelled_negated = bool(_ORDER_NEGATION_RE.search(text))
    want_query = bool(_ORDER_QUERY_RE.search(text))
    want_modify = bool(_ORDER_MODIFY_RE.search(text))

    logger.info(
        "Order manage (conv=%s) code=%s cancel=%s neg=%s query=%s modify=%s msg=%r",
        conversation_id, code, want_cancel, cancelled_negated, want_query, want_modify, text[:80],
    )

    tool_result = await execute_tool(
        "get_order",
        {"order_number": code},
        tenant_id,
        http_client,
        customer_phone,
        None,
        conversation_id,
        tenant_tz=tenant_tz,
    )
    result = tool_result.get("result") or {}
    error = result.get("error") if isinstance(result, dict) else None

    def _response(reply: str, order_done: bool = False) -> dict:
        return {
            "reply": reply,
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": order_done,
            "booking_success": False,
            "reminder_action": None,
        }

    if tool_result.get("error") or error or not (isinstance(result, dict) and result.get("done")):
        code_err = (error or {}).get("code") if isinstance(error, dict) else None
        if code_err == "order_forbidden":
            return _response(
                f"Este pedido {code} pertenece a otro cliente. Si crees que es un error, "
                "escríbenos por aquí y lo revisamos."
            )
        if code_err == "order_not_found":
            return _response(
                f"No encontré ningún pedido con el código {code}. ¿Puedes verificarlo en "
                "tu confirmación de compra?"
            )
        return _response(
            f"No pude consultar tu pedido {code}. Intenta de nuevo en unos segundos."
        )

    order = result.get("order") or {}
    status = (order.get("status") or "PENDING").upper()
    total = _as_float(order.get("total"), 0.0)
    currency = order.get("currency") or "USD"
    payment = order.get("payment_method") or ""
    fulfillment = _fulfillment_text(order)
    expiry = _order_expiry_label(order.get("expires_at"), tenant_tz)

    # El estado REAL manda sobre el sticky: un pedido cerrado o vencido no puede
    # secuestrar una intención de MODIFICAR. Consultar/cancelar sí puede reusar
    # el código (el cliente pregunta por "ese" pedido que acaba de ver); agregar
    # o quitar productos NO: el cliente casi siempre quiere el carrito o un
    # pedido nuevo, y el PATCH sobre un pedido cerrado solo devuelve 409.
    if want_modify and (status != "PENDING" or _order_is_expired(order)):
        logger.info(
            "Order manage: modify intent over a non-modifiable order (conv=%s) "
            "code=%s status=%s expired=%s -> delegating",
            conversation_id, code, status, _order_is_expired(order),
        )
        clear_last_order_code(conversation_id)
        return None

    store_last_order_code(conversation_id, code, status=status)

    def _pending_summary() -> str:
        lines = [
            f"📦 Pedido {code}",
            f"Estado: {_status_badge('PENDING')}" + (f" — {expiry}" if expiry else ""),
        ]
        lines.append(_order_items_lines(order))
        lines.append(
            f"Total: ${total:.2f} {currency} — Pago: {_payment_label(payment)}. {fulfillment}."
        )
        return "\n".join(lines)

    # --- Validación PENDING vs PAID/LOCKED ---
    if status not in ("PENDING",):
        friendly = {
            "PAID": "ya fue PAGADO",
            "LOCKED": "está BLOQUEADO",
            "PROCESSING": "ya está EN PREPARACIÓN",
            "CANCELLED": "ya fue CANCELADO",
        }.get(status, f"está en estado {status}")
        if status == "CANCELLED":
            return _response(
                f"Tu pedido {code} ya fue cancelado. Si deseas los productos de nuevo, "
                "puedes realizar un nuevo pedido."
            )
        return _response(
            f"Tu pedido {code} {friendly} y no admite modificaciones ni cancelación. "
            "Si necesitas ayuda con él, escríbenos a la tienda."
        )

    # --- PENDING ---
    if want_cancel and not cancelled_negated:
        cancel_result = await execute_tool(
            "cancel_order",
            {"order_number": code},
            tenant_id,
            http_client,
            customer_phone,
            None,
            conversation_id,
            tenant_tz=tenant_tz,
        )
        cres = cancel_result.get("result") or {}
        if cancel_result.get("error") or not (isinstance(cres, dict) and cres.get("done")):
            c_err = (cres.get("error") or {}).get("code") if isinstance(cres, dict) else None
            if c_err == "order_not_modifiable":
                return _response(
                    f"No pude cancelar {code}: ya no está pendiente (fue pagado o procesado)."
                )
            return _response(
                f"No pude cancelar tu pedido {code}. Intenta de nuevo o escríbenos."
            )
        clear_last_order_code(conversation_id)
        return _response(
            f"✅ Ya cancelé tu pedido {code}. Se anuló y devolvimos el inventario. "
            "¿En qué más puedo ayudarte?",
            order_done=True,
        )

    if want_modify:
        # REGLA GLOBAL anti-bucle (whashat-guardian R9): una intención de
        # modificación NUNCA puede quedar capturada re-preguntando "¿cuál es el
        # cambio?" sin ejecutar la tool ni delegar al LLM (bug histórico: con el
        # código ORD cacheado, cada "agregar un producto" re-entraba al stub y
        # jamás avanzaba → bucle infinito). Si el mensaje nombra un producto
        # concreto → modificación determinista (modify_order con product_id REAL
        # del catálogo). Si no nombra producto firme → devolver None para que el
        # LLM (instruido para modify_order) continúe la conversación.
        resolved_mod = await _resolve_order_modification(
            text=text,
            code=code,
            tenant_id=tenant_id,
            conversation_id=conversation_id,
            customer_phone=customer_phone,
            http_client=http_client,
            tenant_tz=tenant_tz,
        )
        if resolved_mod is not None:
            return resolved_mod
        return None

    return _response(_pending_summary())


async def _try_direct_appointment_manage(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
    business_model: str,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Shortcut determinista de GESTIÓN DE CITAS por código o consulta directa.

    Solo aplica a business_model services y hybrid. Reglas:
      1. Detecta códigos de cita (6 dígitos, ej. 273636) o consultas de citas
         ("mis citas", "quien atiende mi cita", "cuándo es mi cita").
      2. Llama a get_customer_appointments para obtener las citas REALES del
         cliente desde Laravel — nunca se inventa información.
      3. Si se menciona un código específico, filtra por booking_code y muestra
         solo esa cita (quién atiende, fecha, hora, servicio, estado).
      4. Si es consulta general ("mis citas"), lista las citas activas del
         cliente (máx. 5).

    Devuelve un dict de respuesta estilo ChatResponse, o None si el mensaje no
    menciona ningún código de cita ni intención de ver citas."""
    if business_model not in ("services", "hybrid"):
        return None
    if not message or not message.strip():
        return None

    text = message.strip()

    # Detectar código de cita explícito (6 dígitos)
    code_match = _APPOINTMENT_CODE_RE.search(text)
    # Detectar intención de ver citas
    want_appointments = bool(_APPOINTMENT_QUERY_RE.search(text))

    if not code_match and not want_appointments:
        return None

    # Obtener las citas del cliente desde Laravel
    tool_result = await execute_tool(
        "get_customer_appointments",
        {"future_only": True, "status": "CONFIRMED,PENDING_PAYMENT"},
        tenant_id,
        http_client,
        customer_phone,
        customer_id,
        conversation_id,
    )
    result = tool_result.get("result") or {}
    error = result.get("error") if isinstance(result, dict) else None

    if tool_result.get("error") or error or not isinstance(result, dict):
        return {
            "reply": "No pude consultar tus citas en este momento. Intenta de nuevo en unos segundos.",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    appointments = result.get("appointments") or []
    total = result.get("total", 0)

    if not appointments:
        if code_match:
            code = _normalize_appointment_code(code_match)
            return {
                "reply": f"No encontré ninguna cita con el código {code} a tu nombre. ¿Puedes verificarlo?",
                "tool_calls": [],
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "empty_response": False,
                "booking_success": False,
                "reminder_action": None,
            }
        return {
            "reply": "No tienes citas registradas en este momento. ¿Quieres agendar una nueva?",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Si hay código específico, buscar ese booking_code
    if code_match:
        code = _normalize_appointment_code(code_match)
        match = None
        for appt in appointments:
            if str(appt.get("booking_code")) == code:
                match = appt
                break
        if not match:
            return {
                "reply": f"No encontré ninguna cita con el código {code} a tu nombre. ¿Puedes verificarlo?",
                "tool_calls": [],
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "empty_response": False,
                "booking_success": False,
                "reminder_action": None,
            }

        # Mostrar la cita específica
        service = match.get("service") or "Servicio"
        staff = match.get("staff_name") or "Profesional"
        start_time = match.get("start_time", "")
        status = match.get("status", "CONFIRMED")
        booking_code = match.get("booking_code", code)

        # Formatear fecha/hora de forma amigable, en la zona del negocio
        fecha_str, hora_str = _appointment_when(start_time, tenant_tz)

        reply = (
            f"📋 Tu cita {booking_code}\n\n"
            f"Servicio: {service}\n"
            f"Profesional: {staff}\n"
            f"Fecha: {fecha_str} {hora_str}\n"
            f"Estado: {status}\n\n"
            "¿Deseas reagendarla o cancelarla?"
        )
        return {
            "reply": reply,
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Consulta general: listar las citas del cliente (máx. 5)
    lines = ["📋 Tus citas:"]
    for appt in appointments[:5]:
        code = appt.get("booking_code", "—")
        service = appt.get("service") or "Servicio"
        staff = appt.get("staff_name") or "Profesional"
        start_time = appt.get("start_time", "")
        status = appt.get("status", "CONFIRMED")
        fecha_str, hora_str = _appointment_when(start_time, tenant_tz)
        lines.append(
            f"• {code} — {service} con {staff} — {fecha_str} {hora_str} — {status}"
        )
    if total > 5:
        lines.append(f"...y {total - 5} cita(s) más.")
    lines.append("\nDime el código de una cita para ver detalles o reagendar/cancelar.")

    return {
        "reply": "\n".join(lines),
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "booking_success": False,
        "reminder_action": None,
    }


async def _try_change_appointment_service(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
    business_model: str,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Shortcut determinista: CAMBIAR el servicio de una cita existente.
    
    Detecta mensajes como "cambiar mi cita 555123 a Limpieza Dental" o
    "quiero otro servicio para mi cita 555123".
    
    Reglas:
      1. Solo aplica a business_model services y hybrid.
      2. Detecta código de cita (6 dígitos) + intención de cambiar servicio.
      3. Llama a get_customer_appointments para obtener citas REALES.
      4. Filtra por booking_code y verifica que la cita exista y sea del cliente.
      5. Extrae el nombre del servicio del mensaje y coteja contra servicios REALES.
      6. Llama a change_appointment_service (tool) para ejecutar el cambio.
    
    Devuelve un dict de respuesta estilo ChatResponse, o None si no aplica."""
    if business_model not in ("services", "hybrid"):
        return None
    if not message or not message.strip():
        return None

    text = message.strip()

    # Detectar intención de cambiar servicio
    change_service_re = re.compile(
        r"\b(?:"
        r"cambiar|cambi|modificar|cambio\s+de\s+servicio|"
        r"quiero\s+(?:otro\s+)?servici|"
        r"servicio\s+(?:otro|diferente)|"
        r"cambiar\s+mi\s+servicio|modificar\s+mi\s+servicio|"
        r"otro\s+servicio|servicio\s+diferente"
        r")\b",
        re.IGNORECASE,
    )
    if not change_service_re.search(text):
        return None

    # Detectar código de cita (6 dígitos con etiqueta opcional)
    code_re = re.compile(
        r"\b(?:"
        r"código\s+de\s+(?:cita|turno)|"
        r"código|"
        r"cita|"
        r"turno"
        r")\s*:?\s*(\d{6})\b",
        re.IGNORECASE,
    )
    code_match = code_re.search(text)
    if not code_match:
        return None

    booking_code = code_match.group(1)

    # Obtener citas del cliente desde Laravel
    tool_result = await execute_tool(
        "get_customer_appointments",
        {"future_only": True, "status": "CONFIRMED,PENDING_PAYMENT"},
        tenant_id,
        http_client,
        customer_phone,
        customer_id,
        conversation_id,
    )
    result = tool_result.get("result") or {}
    error = result.get("error") if isinstance(result, dict) else None

    if tool_result.get("error") or error or not isinstance(result, dict):
        return {
            "reply": "No pude consultar tus citas en este momento. Intenta de nuevo en unos segundos.",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    appointments = result.get("appointments") or []

    if not appointments:
        return {
            "reply": f"No encontré ninguna cita con el código {booking_code} a tu nombre. ¿Puedes verificarlo?",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Buscar la cita por booking_code
    match = None
    for appt in appointments:
        if str(appt.get("booking_code")) == booking_code:
            match = appt
            break

    if not match:
        return {
            "reply": f"No encontré ninguna cita con el código {booking_code} a tu nombre. ¿Puedes verificarlo?",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Extraer el nombre del servicio del mensaje y cotejar con servicios REALES
    service_name = await _extract_service_name_from_text(text, tenant_id, http_client)
    if not service_name:
        return {
            "reply": (
                f"Para cambiar el servicio de tu cita {booking_code}, dime cuál servicio deseas "
                f"(ej. 'cambiar a Limpieza Dental')."
            ),
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Ejecutar el cambio de servicio
    try:
        change_result = await execute_tool(
            "change_appointment_service",
            {
                "appointment_id": str(match.get("id")),
                "service_id": str(service_name.get("id") or service_name.get("product_id") or ""),
            },
            tenant_id,
            http_client,
            customer_phone,
            customer_id,
            conversation_id,
            tenant_tz,
        )
        change_result_inner = change_result.get("result") or {}
        change_error = change_result.get("error")

        if change_result.get("error") or change_error or not isinstance(change_result_inner, dict):
            c_err = (change_error or {}).get("code") if isinstance(change_error, dict) else None
            if c_err == "booking_rule_violation":
                return {
                    "reply": f"No puedo cambiar el servicio de tu cita {booking_code}: {change_error.get('detail', '') if isinstance(change_error, dict) else change_error}",
                    "tool_calls": [],
                    "assistant_embedding": None,
                    "conversation_id": conversation_id,
                    "urgency_level": "NORMAL",
                    "empty_response": False,
                    "booking_success": False,
                    "reminder_action": None,
                }
            if c_err == "booking_conflict":
                return {
                    "reply": f"El nuevo servicio no tiene disponibilidad en ese horario para tu cita {booking_code}. Intenta con otro horario o servicio.",
                    "tool_calls": [],
                    "assistant_embedding": None,
                    "conversation_id": conversation_id,
                    "urgency_level": "NORMAL",
                    "empty_response": False,
                    "booking_success": False,
                    "reminder_action": None,
                }
            return {
                "reply": f"No pude cambiar el servicio de tu cita {booking_code}. Intenta de nuevo en unos segundos.",
                "tool_calls": [],
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "empty_response": False,
                "booking_success": False,
                "reminder_action": None,
            }

        # Éxito
        new_service = change_result_inner.get("service_name") or str(
            service_name.get("name") or "Servicio"
        )
        return {
            "reply": (
                f"¡Listo! Tu cita {booking_code} ha sido actualizada:\\n\\n"
                f"Servicio: {new_service}\\n"
                f"Fecha: {change_result_inner.get('start_time', '')}\\n"
                f"Estado: {change_result_inner.get('status', 'CONFIRMED')}\\n\\n"
                "¿Hay algo más en lo que pueda ayudarte?"
            ),
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "booking_success": True,
            "reminder_action": None,
        }

    except Exception:
        logger.exception("Direct change service failed")
        return None


async def _extract_service_name_from_text(
    text: str,
    tenant_id: str,
    http_client: httpx.AsyncClient,
) -> Optional[Any]:
    """Extrae el nombre del servicio del mensaje buscando coincidencia con
    servicios REALES del tenant (obtenidos vía API de Laravel)."""
    try:
        resp = await http_client.get(
            f"/tenants/{tenant_id}/services", timeout=20.0
        )
    except (httpx.TimeoutException, httpx.RequestError):
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    if isinstance(data, dict):
        services = data.get("services", [])
    elif isinstance(data, list):
        services = data
    else:
        services = []
    if not isinstance(services, list):
        return []

    text_lower = text.lower()

    logger.info(
        "_extract_service_name_from_text: tenant=%s text=%r services=%s",
        tenant_id, text, [s.get("name") for s in services if isinstance(s, dict)],
    )

    for service in services:
        if not isinstance(service, dict):
            continue
        service_name = str(service.get("name", "")).lower()
        if service_name and service_name in text_lower:
            logger.info(
                "_extract_service_name_from_text: MATCH service=%s text=%r",
                service_name, text_lower,
            )
            return service

    logger.info(
        "_extract_service_name_from_text: NO MATCH text=%r services=%s",
        text_lower, [str(s.get("name", "")) for s in services if isinstance(s, dict)],
    )
    return None


async def _resolve_order_modification(
    text: str,
    code: str,
    tenant_id: str,
    conversation_id: str | None,
    customer_phone: str | None,
    http_client: httpx.AsyncClient,
    tenant_tz: str | None = None,
) -> dict | None:
    """Resuelve y EJECUTA la modificación de un pedido PENDING de forma
    determinista (agregar/retirar productos por NOMBRE contra el catálogo REAL,
    con modify_order). Devuelve un dict de respuesta (éxito con el resumen
    actualizado, o error amable) cuando pudo actuar, o None si el mensaje no
    nombra un producto firme / no hay verbo direccional → el LLM continúa.

    REGLA GLOBAL anti-bucle (whashat-guardian R9): todo interceptor que captura
    una intención debe ACTUAR o DELEGAR — jamás responder un stub que re-pregunta
    lo mismo sin avanzar. El bug histórico: la rama want_modify de
    _try_direct_order_manage respondía SIEMPRE "¿Cuál es el cambio que deseas?"
    con tool_calls vacíos; como el código ORD se reutiliza por cache
    (get_last_order_code), cada "agregar un producto" re-entraba al stub y el
    flujo quedaba en bucle infinito sin ejecutar modify_order ni llegar al LLM."""
    verb: str | None = None
    has_add = bool(_ORDER_ADD_VERB_RE.search(text))
    has_remove = bool(_ORDER_REMOVE_VERB_RE.search(text))
    if has_add and not has_remove:
        verb = "add"
    elif has_remove and not has_add:
        verb = "remove"
    if verb is None:
        logger.info(
            "Order modify: intención sin dirección (conv=%s) code=%s -> LLM",
            conversation_id, code,
        )
        return None

    # Resolver el/los producto(s) contra el catálogo REAL (cache de la
    # conversación o search_catalog, como hace _resolve_pending_product).
    catalog = get_catalog_products(conversation_id)
    if not catalog:
        try:
            res = await execute_tool(
                "search_catalog",
                {"query_text": text},
                tenant_id,
                http_client,
                conversation_id=conversation_id,
            )
        except Exception:
            logger.warning("Order modify: search_catalog falló", exc_info=True)
            return None
        result = res.get("result") or {}
        products = result.get("products") if isinstance(result, dict) else []
        if isinstance(products, list) and products:
            store_catalog_products(conversation_id, tenant_id, products)
            catalog = products
    if not catalog:
        return None

    pairs = _match_catalog_by_names(text, catalog)
    if not pairs:
        logger.info(
            "Order modify: sin producto firme en %r (conv=%s) -> LLM aclara",
            text[:60], conversation_id,
        )
        return None

    add_items: list[dict[str, Any]] = []
    remove_items: list[str] = []
    for qty, product in pairs:
        pid = str(product.get("id") or product.get("product_id") or "")
        if not pid:
            continue
        pname = str(product.get("name") or product.get("product_name") or "")
        if verb == "remove":
            remove_items.append(pid)
        else:
            add_items.append({"product_id": pid, "quantity": qty, "notes": pname or None})
    if not add_items and not remove_items:
        return None

    args: dict[str, Any] = {"order_number": code}
    if add_items:
        args["add_items"] = add_items
    if remove_items:
        args["remove_items"] = remove_items

    mod_result = await execute_tool(
        "modify_order",
        args,
        tenant_id,
        http_client,
        customer_phone,
        None,
        conversation_id,
    )
    mres = mod_result.get("result") or {}
    if mod_result.get("error") or not (isinstance(mres, dict) and mres.get("done")):
        err = (mres.get("error") or {}) if isinstance(mres, dict) else {}
        err_code = err.get("code")
        err_reason = err.get("reason")
        if err_code == "order_forbidden":
            reply = (
                f"Este pedido {code} pertenece a otro cliente. Si crees que es un "
                "error, escríbenos por aquí y lo revisamos."
            )
        elif err_code == "order_not_found":
            reply = (
                f"No encontré ningún pedido con el código {code}. ¿Puedes "
                "verificarlo en tu confirmación de compra?"
            )
        elif err_code == "order_not_modifiable" and err_reason == "expired":
            # El pedido sigue PENDING pero su plazo de pago (24 h) ya venció:
            # no se puede modificar, hay que hacer uno nuevo.
            clear_last_order_code(conversation_id)
            reply = (
                f"El pedido {code} ya venció: su plazo de pago de 24 horas expiró, "
                "así que no puedo agregarle productos. ¿Quieres que hagamos un "
                "pedido nuevo?"
            )
        elif err_code == "order_not_modifiable":
            clear_last_order_code(conversation_id)
            reply = (
                f"No pude modificar {code}: ya no está pendiente (fue pagado o "
                "procesado)."
            )
        else:
            reply = f"No pude modificar tu pedido {code}. Intenta de nuevo o escríbenos."
        return {
            "reply": reply,
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    order = mres.get("order") or {}
    status = (order.get("status") or "PENDING").upper()
    expiry = _order_expiry_label(order.get("expires_at"), tenant_tz or "UTC")
    total = _as_float(order.get("total"), 0.0)
    currency = order.get("currency") or "USD"
    payment = order.get("payment_method") or ""
    fulfillment = _fulfillment_text(order)
    verb_past = "agregué" if verb == "add" else "retiré"
    lines = [
        f"✅ Listo, {verb_past} de tu pedido {code}.",
        "",
        f"📦 Pedido {code}",
        f"Estado: {_status_badge(status)}" + (f" — {expiry}" if expiry else ""),
    ]
    lines.append(_order_items_lines(order))
    lines.append(f"Total: ${total:.2f} {currency} — Pago: {_payment_label(payment)}. {fulfillment}.")
    lines.append("")
    lines.append("¿Deseas agregar o retirar algo más? Escribe el cambio o 'no, así está'.")

    # Sticky roto: la modificación ya se procesó, el ORD deja de ser "último".
    clear_last_order_code(conversation_id)
    return {
        "reply": "\n".join(lines),
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": True,
        "booking_success": False,
        "reminder_action": None,
    }


async def _try_checkout_confirmation(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    business_model: str,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
    reminder_pending: bool = False,
    slot_pending: bool = False,
    tenant_config: dict | None = None,
) -> dict | None:
    """Shortcut determinista de CHECKOUT (sin LLM) con PERSISTENCIA de datos.

    Reglas (anti-amnesia checkout):
      1. PERSISTENCIA DE DATOS ACUMULADOS: nombre, método de pago y forma de
         entrega que el cliente YA haya dado en mensajes anteriores de la misma
         conversación se guardan en _CHECKOUT_STATE_CACHE. Si un dato ya se sabe,
         PROHIBIDO volver a pedirlo.
      2. INMUTABILIDAD DEL CARRITO: este flujo NUNCA toca el carrito. Al
         responder 'pickup'/'efectivo' (logística) los ítems del carrito quedan
         exactamente como estaban — solo checkout_order con éxito los vacía.
      3. DISPARO AUTOMÁTICO: en cuanto el carrito tiene ítems y se conocen los
         tres campos (nombre, entrega/PICKUP y pago), se ejecuta checkout_order
         INMEDIATAMENTE, sin preguntas redundantes.

    Se dispara (a) con un mensaje de cierre ('confirmar', 'proceder', 'listo'),
    (b) cuando hay un estado de checkout acumulado y el mensaje aporta algún
    dato logístico (pago/entrega/nombre) que continúa ese flujo, o (c) con un
    asentimiento corto ('sí'/'ok'/'dale') a la pregunta de datos pendientes.
    NUNCA relista el catálogo ni reinicia la venta. None si no aplica (LLM)."""
    if business_model not in ("retail", "hybrid") or reminder_pending:
        return None

    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    if not items:
        return None
    if slot_pending:
        return None

    text = (message or "").strip()

    # CANCELACIÓN de pedidos ("cancela ambas órdenes", "anula mi pedido"):
    # NUNCA es un dato de checkout (ni nombre ni cierre). Con el guard ausente
    # el texto se capturaba como nombre del cliente y el auto-fire creaba una
    # orden NUEVA en plena intención de cancelar (bug en vivo 09-dic, ORD-0060
    # "Cancela Ambas Órdenes" PAID). El flujo de gestión de pedidos toma el
    # control (direct_order_manage corre antes en process(); este guard es la
    # defensa en profundidad).
    if _ORDER_CANCEL_ORDERS_RE.search(text):
        logger.info(
            "Checkout skipped: order-cancellation intent (conv=%s) msg=%r",
            conversation_id, text[:80],
        )
        return None

    # Selección de PRODUCTOS contra el catálogo cacheado ("sí, un ventilador",
    # "opción 1", "ambos") nunca es un dato de checkout (nombre/pago): pasa al
    # interceptor de carrito. Evita que un mensaje de selección se trate como
    # "carlos zapata efectivo" cuando ya hay estado de checkout acumulado.
    if _looks_like_cart_selection(text, conversation_id):
        return None

    # --- Trigger: confirmación explícita o continuación de un checkout activo
    prior = get_checkout_state(conversation_id) or {}
    # Hay checkout en curso si existe estado (aunque este vacio): el turno
    # "confirmar" crea la entrada y los turnos siguientes acumulan sobre ella.
    has_prior = get_checkout_state(conversation_id) is not None
    if not _detect_checkout_confirm(text, business_model, reminder_pending):
        if _looks_like_question(text):
            return None
        # Sin estado previo, el metodo de pago o la forma de entrega abren el
        # flujo aunque el mensaje no diga "procede" ("carlos zapata pago movil
        # envio a domicilio"). El nombre solo es demasiado debil ("soy carlos"
        # no es un checkout).
        provided_data = bool(
            _extract_payment_method(text)
            or _extract_delivery_mentioned(text)
            or (has_prior and _extract_customer_name_checkout(text))
        )
        ack = bool(_CHECKOUT_ACK_RE.search(text)) if has_prior else False
        if not (provided_data or ack):
            return None

    # --- Acumular datos: primero lo ya guardado, luego lo del mensaje actual
    name = prior.get("name") or ""
    payment = prior.get("payment") or ""
    delivery = prior.get("delivery") or ""

    # --- Direccion de entrega (texto libre). Se resuelve ANTES del nombre:
    # si el turno es la direccion pedida, no debe interpretarse como nombre
    # ("av principal 123" -> antes el nombre quedaba en "Principal").
    st = get_checkout_state(conversation_id)
    address = (prior.get("address") or "") if prior else ""
    text_is_address = False
    if st is not None:
        if st.get("address_pending"):
            found = _address_from_reply(text)
            if found:
                address = found
                st["address_pending"] = False
                text_is_address = True
        if not address and not text_is_address:
            found = _extract_address(text)
            if found:
                address = found
                text_is_address = True

    extracted_name = "" if text_is_address else _extract_customer_name_checkout(text)
    if extracted_name:
        name = extracted_name
    if not name:
        name = _customer_name_from_context(context)

    pay_msg = _extract_payment_method(text)
    if pay_msg:
        payment = pay_msg
    deliv_msg = _extract_delivery_mentioned(text)
    if deliv_msg:
        delivery = deliv_msg
    if delivery not in ("PICKUP", "HOME"):
        delivery = ""

    store_checkout_state(
        conversation_id,
        tenant_id,
        name=name or None,
        payment=payment or None,
        delivery=delivery or None,
        address=address or None,
    )

    total = cart_total(cart)
    # Envio informativo (el backend manda). Solo se muestra si el cliente pidió
    # domicilio y el negocio tiene tarifa configurada.
    fee = _delivery_fee_for(tenant_config, delivery, total, address)
    logger.info(
        "Checkout fee: delivery=%s fee=%s cfg_fee=%s",
        delivery, fee, (tenant_config or {}).get("delivery_fee"),
    )
    grand_total = round(total + fee, 2)

    def _summary() -> str:
        base = _cart_lines(cart)
        if fee > 0:
            base = base.rsplit("\n\n", 1)[0]
            base += f"\n\n🚚 Envío a domicilio: ${fee:.2f}\n💰 Total: ${grand_total:.2f}"
        return base

    def _response(reply: str, order_done: bool = False) -> dict:
        return {
            "reply": reply,
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": order_done,
            "booking_success": False,
            "reminder_action": None,
        }

    # --- Sólo se pide lo que aún falta (nunca lo que ya se sabe)
    missing = []
    if not name:
        missing.append("tu nombre")
    if not payment:
        missing.append("el método de pago (Pago Móvil, Zelle o Efectivo)")
    # La ENTREGA se pregunta siempre que no la haya dicho: antes se asumia
    # PICKUP en silencio y el cliente nunca podia elegir envio.
    if not delivery:
        missing.append("la forma de entrega (retiro en tienda o envío a domicilio)")
    # Envío a domicilio SIN dirección: no se crea la orden (antes se guardaba
    # el código 'HOME' y el negocio no sabía a dónde llevar el pedido). Se pide
    # TAMBIÉN la ciudad: direcciones sin ciudad llegaban a municipios
    # equivocados (bug de negocio reportado 17-dic, cz-shop ORD-0028).
    if delivery == "HOME" and not address:
        missing.append("la dirección de entrega y tu ciudad")
        st = get_checkout_state(conversation_id)
        if st is not None:
            st["address_pending"] = True
    if missing:
        reply = (
            f"Para finalizar tu pedido actual:\n{_summary()}\n\n"
            f"Me hace falta: {' y '.join(missing)}. "
            f"¿Me los confirmas para crear la orden?"
        )
        return _response(reply)

    # --- Validación de CIUDAD (FASE plan 17-dic): el negocio entrega SOLO en
    # Barquisimeto por ahora. Una dirección sin ciudad (ej. "Puble nuevo calle
    # 20 casa 45") puede ser de cualquier municipio y el envío sale mal. Si la
    # dirección capturada NO menciona Barquisimeto/Lara/Bqto, NO se crea la
    # orden: se descarta la dirección (se conserva la entrega=domicilio que el
    # cliente ya eligió) y se re-arma la captura para que el mensaje siguiente
    # (con la ciudad correcta) entre directo como dirección.
    if delivery == "HOME" and address and not _DELIVERY_LOCAL_RE.search(_norm_text(address)):
        st = get_checkout_state(conversation_id)
        if st is not None:
            st["address"] = None
            st["address_pending"] = True
        logger.info(
            "Checkout bloqueado: dirección sin ciudad Barquisimeto (conv=%s) dir=%r",
            conversation_id, address[:60],
        )
        return _response(
            "Por ahora solo hacemos entregas a domicilio en Barquisimeto.\n\n"
            "Envíame una dirección dentro de Barquisimeto (con la ciudad), o "
            "dime 'retiro en tienda' si prefieres retirar."
        )

    # --- Los tres campos están completos → disparamos checkout_order
    logger.info(
        "Checkout trigger: checkout_order acumulado (conv=%s, nombre=%s, pago=%s, entrega=%s)",
        conversation_id, name, payment, delivery,
    )
    tool_result = await execute_tool(
        "checkout_order",
        {
            "customer_name": name,
            "delivery_address": (address if delivery == "HOME" else "PICKUP"),
            "payment_method": payment,
            # Factura: el cliente la pidió explícitamente -> IVA (16%).
            "with_invoice": bool(re.search(r"\bfactura\b", message or "", re.IGNORECASE)),
        },
        tenant_id,
        http_client,
        customer_phone,
        customer_id,
        conversation_id,
        tenant_tz=tenant_tz,
    )
    result = tool_result.get("result") or {}
    tool_error = tool_result.get("error")
    trace = [{
        "tool": "checkout_order",
        "arguments": {
            "customer_name": name,
            "delivery_address": delivery,
            "payment_method": payment,
        },
        "result": result,
        "duration_ms": tool_result.get("duration_ms", 0),
    }]

    if tool_error or not (isinstance(result, dict) and result.get("done")):
        code = (result.get("error") or {}).get("code") if isinstance(result, dict) else None
        known = {
            "empty_cart": "Tu carrito ya está vacío. ¿Quieres agregar algo más?",
            "invalid_payment_method": (
                "El método de pago debe ser PAGO_MOVIL, ZELLE o EFECTIVO. "
                "¿Con cuál prefieres finalizar?"
            ),
            "missing_customer_name": "Necesito tu nombre para crear la orden.",
            # Cap anti-spam (hallazgo 1.3): máx 5 órdenes PENDING por cliente
            # en 24h. Mensaje amable con salida clara (pagar o cancelar).
            "order_limit": (
                "Ya tienes varias órdenes pendientes de pago. Puedo ayudarte a "
                "cancelar una: dime \"cancela la orden ORD-XXXX\" y seguimos "
                "con la nueva."
            ),
        }
        if code == "invalid_payment_method":
            # El pago intentado no era válido: se olvida para que el cliente
            # re-elija uno correcto (los demás campos quedan intactos).
            reset_checkout_field(conversation_id, "payment")
        # Stock insuficiente: el detalle de Laravel ya nombra los productos
        # ("No hay suficiente stock para: X-922."). Se le dice al cliente y se
        # le ofrece quitar el producto, porque NO existe tool para borrar del
        # carrito: sin esta salida el cliente quedaría atascado con un carrito
        # que no puede pagar.
        if code == "insufficient_stock":
            detail = (result.get("error") or {}).get("detail") if isinstance(result, dict) else None
            logger.warning("Checkout trigger: stock insuficiente (%s)", detail)
            return _response(
                (detail or "No hay suficiente stock para uno de los productos del carrito.")
                + " ¿Quieres que quite ese producto del carrito y sigamos con el resto?",
                order_done=False,
            )
        logger.warning("Checkout trigger error: %s", tool_error or result)
        return _response(
            known.get(code, "No pude crear la orden. Revisa los datos y vuelve a intentarlo."),
            order_done=False,
        )

    order_total = result.get("total") or total
    order_status = result.get("status") or "CONFIRMED"
    order_number = result.get("order_number") or ""
    entrega = _delivery_label(delivery) + '.'
    clear_checkout_state(conversation_id)
    code_line = f"Código de pedido: {order_number}\n" if order_number else ""

    # Motor Local Venezuela (01-oct): el pedido YA lleva las líneas de pago
    # del negocio (cuentas reales del tenant + Bs congelados a tasa BCV del
    # checkout). Antes el cliente las recibía tarde y el LLM podía inventar
    # números; ahora se entregan como parte de la confirmación — o la "¿cómo
    # pago?" posterior las consulta al mismo endpoint. EFECTIVO con retiro en
    # tienda no necesita cuenta bancaria: no se agrega el bloque.
    payment_block = ""
    order_data = result.get("order") if isinstance(result, dict) else {}
    order_data = order_data if isinstance(order_data, dict) else {}
    raw_lines = order_data.get("payment_instructions")
    if isinstance(raw_lines, list):
        lines = [str(line) for line in raw_lines if str(line).strip()]
        if payment != "EFECTIVO" and lines:
            payment_block = (
                "\n💳 Para pagar tu pedido:\n"
                + "\n".join(f"• {line}" for line in lines)
                + "\nEnvíame la referencia del comprobante por este medio."
            )

    expiry_note = (
        "⏳ Tu pedido queda PENDIENTE hasta que confirmes el pago. Si no lo confirmas "
        "en 24 horas se cancela automáticamente."
        if order_status == "PENDING" else ""
    )
    try:
        await _notify_adapter_owner(
            tenant_id,
            "order_created",
            {
                "reference_code": order_number,
                "customer_name": name,
                "customer_phone": customer_phone,
                "total": _as_float(order_total, total),
                "payment_method": payment,
                "fulfillment": delivery,
                "summary": _cart_lines(cart),
            },
            http_client,
        )
    except Exception:
        pass
    # El total mostrado es el de la ORDEN (incluye el envío que cobra el
    # backend), no el subtotal del carrito.
    paid_total = _as_float(order_total, total)
    summary = _cart_lines(cart)
    if round(paid_total, 2) != round(total, 2):
        summary = summary.rsplit("\n\n", 1)[0]
        summary += f"\n\n🚚 Envío: ${paid_total - total:.2f}\n💰 Total: ${paid_total:.2f}"

    return _response(
        f"¡Listo! ¡Pedido confirmado! ✅\n{summary}\n"
        f"{code_line}"
        f"Pago: {_payment_label(payment)}. {entrega}\n"
        + (f"{payment_block}\n" if payment_block else "")
        + (f"{expiry_note}\n" if expiry_note else "")
        + f"¿En qué más puedo ayudarte?",
        order_done=True,
    )


# ---------------------------------------------------------------------------
# Shortcut determinista de selección de PRODUCTOS por opción (e-commerce)
# ---------------------------------------------------------------------------
# El LLM confunde a veces los índices numéricos ("opción 1", "opción 3")
# cuando el cliente pide VARIOS productos en un solo mensaje ("quiero 3 de la
# opción 1, 1 de la opción 3, 2 de la opción 5") y manda a add_to_cart el
# producto equivocado. Este atajo ejecuta add_to_cart DIRECTAMENTE (sin LLM)
# mapeando cada "opción N" contra el catálogo REAL cacheado de la conversación
# (el resultado del último search_catalog), con el product_id y el price
# EXACTOS de esa posición. Si algo no cuadra, devuelve None y el LLM procesa.
_WORD_NUMBERS = {
    "un": 1, "uno": 1, "una": 1,
    "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
    "diez": 10, "once": 11, "doce": 12, "trece": 13,
    "catorce": 14, "quince": 15, "veinte": 20,
    "treinta": 30,
}

_OPTION_SELECT_RE = re.compile(
    r"(?:"
    # forma A: cantidad + ("opción N" | "de la N"/"de la opción N")
    # `un\w{0,6}` (no `unidades?`): los clientes escriben con errores de tipeo
# ("4 unadades de la opcion 1") y la cantidad se perdia (tomaba 1).
    # ...(unidad|producto|palabra suelta)?  "2 aceites de la opcion 2" -> qty 2
    r"(?:\b(?P<qty>\d{1,2})\s*(?:(?:un\w{0,6}|[a-zá-úñ]{3,12})\s+)?(?:de\s+|del\s+|de la\s+|de las\s+)?)"
    r"(?:\bopci[oó]n(?:es)?\s*[:#.\-]?\s*(?P<op_opt>\d{1,2})|\b(?:la|el)\s*(?P<la_opt>\d{1,2}))"
    r"|"
    # forma C: CANTIDAD DESPUÉS de la opción — "opción 1 dos unidades",
    # "opción 2: 3 unidades". Se evalúa ANTES que la forma B para que el motor
    # regex consuma el bloque completo; si no, B hacía match solo con "opción N"
    # y la cantidad quedaba fuera (bug: "opcion 1 dos unidades" → 1 unidad).
    r"\bopci[oó]n(?:es)?\s*[:#.\-]?\s*(?P<opt_post>\d{1,2})\s*(?:,|y|e)?\s*"
    r"(?P<qty_post>\d{1,2}|un(?:o|a)?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|"
    r"once|doce|trece|catorce|quince|veinte|treinta)\s*(?:un\w{0,6})?\b"
    r"|"
    # forma B: "opción N" sin cantidad (se interpreta como 1)
    r"\bopci[oó]n(?:es)?\s*[:#.\-]?\s*(?P<opt_only>\d{1,2})"
    r")",
    re.IGNORECASE,
)


def _parse_option_selections(message: str | None) -> list[tuple[int, int]]:
    """Extrae pares (cantidad, índice_de_opción) de un mensaje estilo
    'quiero 3 de la opción 1, 1 de la opción 3, 2 de la opción 5',
    '2 de la 1 y 1 de la 3' o 'opción 1 dos unidades, opción 2 3 unidades'.
    'opción N' sin cantidad se interpreta como 1.
    También captura selección SOLO numérica/ordinal ('el 1 y el 2',
    'quiero el 1 y el 2', 'la primera y la tercera') SIEMPRE que el mensaje
    completo sea una lista de números/ordinales sin palabras de producto
    ('2 ventiladores' NO entra aquí: lo resuelve la ruta por NOMBRE).
    Devuelve [] si no hay selecciones por opción (el LLM procesa)."""
    text = (message or "").strip()
    if not text:
        return []
    selections: list[tuple[int, int]] = []
    for m in _OPTION_SELECT_RE.finditer(text):
        qty_raw = m.group("qty") or m.group("qty_post")
        opt_raw = (
            m.group("op_opt") or m.group("la_opt")
            or m.group("opt_only") or m.group("opt_post")
        )
        try:
            if qty_raw is None:
                qty = 1
            elif str(qty_raw).isdigit():
                qty = int(qty_raw)
            else:
                qty = _WORD_NUMBERS.get(str(qty_raw).lower(), 0)
            opt = int(opt_raw)
        except (TypeError, ValueError):
            continue
        if qty < 1 or qty > 99 or opt < 1 or opt > 99:
            continue
        selections.append((qty, opt))
    if selections:
        return selections
    # "el 1 y el 2", "quiero el 1 y el 2", "la primera y la segunda": el mensaje
    # completo debe ser SOLO números/ordinales (con artículos/verbo inicial).
    m = _NUMERIC_ONLY_SELECT_RE.match(text)
    for item in (_NUMERIC_ITEM_RE.finditer(m.group("items")) if m else []):
        num = item.group("num")
        if num is not None and num.isdigit():
            try:
                opt = int(num)
            except (TypeError, ValueError):
                continue
        else:
            opt = _ORDINAL_MAP.get((item.group("ord") or "").lower())
            if opt is None:
                continue
        if 1 <= opt <= 99:
            selections.append((1, opt))
    if selections:
        return selections

    # "10 carlos" / "10 la azul": numero suelto + nombre (del cliente).
    # Se descartan las unidades ("4 unidades") para no confundir cantidad con indice.
    _m = re.match(r"^\s*(\d{1,2})\s+([a-zá-úñ]+)", _strip_accent(text))
    if _m and _m.group(2) not in {
        "unidades", "unidad", "litros", "litro", "piezas", "pieza", "packs",
        "pack", "cajas", "caja", "juegos", "guantes", "aceites", "filtros",
        "del", "de", "la", "el", "los", "las", "un", "una",
    }:
        _n = int(_m.group(1))
        if 1 <= _n <= 99:
            return [(1, _n)]
    return selections


# ---------------------------------------------------------------------------
# Selección afirmativa de productos por NOMBRE (amnesia de intención retail)
# ---------------------------------------------------------------------------
# Bug reportado: tras mostrar el catálogo, "sí, un ventilador y un colchón"
# (o "ambos", "quiero el 1 y el 2") hacía que el agente saludara y re-listara
# el catálogo en vez de ejecutar add_to_cart. Este bloque añade la CAPTURA
# DIRECTA DE SELECCIÓN (Affirmative Intent): frases de confirmación/selección
# tras ver el catálogo se resuelven contra los productos REALES cacheados
# (resultado del último search_catalog) y se ejecuta add_to_cart inmediatamente,
# sin pasar por el LLM. El mapeo admite números de opción, ordinales, "ambos/
# todos" y nombres o nombres PARCIALES del producto ("ventilador" → Ventilador
# de Pie, "colchón" → Colchón Matrimonial). Nunca es una pregunta informativa
# ("¿cuánto cuesta X?", "¿tienen X?") ni una negación.
_NUMERIC_ONLY_SELECT_RE = re.compile(
    r"^\s*(?P<explicit>"
    r"quier[oae]s?\w*|querri\w*|quisier\w*|dame|d[eé]melo|d[aá]melos|"
    r"me\s+llevo|llev[oae]\w*|necesit\w*|p[cá]sam\w*|"
    r"s[oó]l[oa]\w*|s[oó]lamente|agr[eé]g\w*|"
    r"s[ií](?:\s*,\s*quiero)?|compr\w*|c[oó]br\w*"
    r")?\s*"
    r"(?P<items>"
    r"(?:(?:el|la|los|las|opci[oó]n(?:es)?|n[uú]mero(?:s)?)\s+)?"
    r"(?:(?P<num>\d{1,2})|(?P<ord>primer\w*|segund\w*|tercer\w*|cuart\w*|"
    r"quint\w*|sext\w*|s[eé]ptim\w*|octav\w*))"
    r"(?:\s*(?:y|,|e|o)\s*(?:(?:el|la|los|las|opci[oó]n(?:es)?|"
    r"n[uú]mero(?:s)?)\s+)?"
    r"(?:\d{1,2}|primer\w*|segund\w*|tercer\w*|cuart\w*|quint\w*|sext\w*|"
    r"s[eé]ptim\w*|octav\w*))*"
    r")"
    r"\s*[!.¿?]*\s*$",
    re.IGNORECASE,
)
_NUMERIC_ITEM_RE = re.compile(
    r"(?:(?:el|la|los|las|opci[oó]n(?:es)?|n[uú]mero(?:s)?)\s+)?"
    r"(?P<num>\d{1,2}|(?P<ord>primer\w*|segund\w*|tercer\w*|cuart\w*|"
    r"quint\w*|sext\w*|s[eé]ptim\w*|octav\w*))",
    re.IGNORECASE,
)
# "ambos"/"todos"/"todo" → todo el catálogo (1 de cada uno).
_BOTH_ALL_RE = re.compile(r"\b(?:amb\w*|tod[oa]\w*)\b", re.IGNORECASE)
# Selección explícita: afirmación o verbo de compra tras ver el catálogo.
_AFFIRMATIVE_SELECT_RE = re.compile(
    r"\b(?:s[ií](?:\s*,\s*(?:quiero|necesito|dame|agr[eé]g\w*))?|claro|dale|"
    r"ok|okay|de\s+acuerdo|perfecto|correcto|exacto|v[aá]mo\w*|"
    r"quier\w*|querr[ií]a|quisier\w*|necesit\w*|dame|d[eé]me|d[eé]melo|"
    r"d[aá]melos|agr[eé]g\w*|a[ñn]ade\w*|me\s+llevo|llev[oae]\w*|"
    r"compr\w*|c[oó]br\w*|p[cá]sam\w*|lleve\w*|"
    r"s[oó]l[oa]m?ent?e|s[oó]lo(?:\s+el|\s+la|\s+los|\s+las|\s+opci\w+)?)\b",
    re.IGNORECASE,
)
# Preguntas informativas: NUNCA disparan add_to_cart (el LLM responde/busca).
_PRODUCT_INFO_QUERY_RE = re.compile(
    r"\b(?:cu[aá]nt[oa]\w*|cuest[ao]\w*|precio\w*|tienen|hay\b|h[aá]y\b|"
    r"existe\w*|marca\w*|modelo\w*|talla\w*|color\w*|disponible\w*|"
    r"queda\w*|recomiend\w*|venden\w*|vende\b|ofrec\w*|pued[ae]s?\w*|"
    r"tienen\s+precio|qu[eé]\w*\s+tal|c[uú]al\w*)\b|[?¿]",
    re.IGNORECASE,
)
# Negación al inicio: "no"/"nada"/"no quiero" → no es una selección.
_NEGATION_RE = re.compile(r"^\s*(?:no|nop|nada(?:\s+m[aá]s)?)\b", re.IGNORECASE)
# Palabras genéricas de trámite/pregunta que nunca son nombre de producto
# (se filtran de los tokens del mensaje antes de cotejar contra el catálogo).
_PRODUCT_NAME_EXTRA_WORDS = {
    "garantia", "marca", "modelo", "precio", "talla", "color", "envio",
    "entrega", "retiro", "original", "nuevo", "usado", "oferta", "descuento",
    "unidad", "unidades", "producto", "productos", "pieza", "piezas",
    "repuesto", "repuestos", "accesorio", "accesorios", "disponible",
    "cuanto", "cuesta", "cuestan", "tienen", "tiene", "hay", "existe",
    "venden", "vende", "puedes", "puedo", "quieres",
}
# Palabras DEMASIADO genéricas dentro del NOMBRE de un producto para usarse
# como clave de búsqueda ("Ventilador de PIE"): evita que "me duele el pie"
# agregue un ventilador al carrito.
_PRODUCT_TAIL_WORDS = {
    "pie", "pulgada", "pulgadas", "cm", "mts", "litro", "litros", "galon",
    "unidad", "pack", "caja", "juego", "par", "set", "talla", "color",
    "original", "generico", "premium", "plus", "pro", "nuevo", "usado",
    "basico", "basica", "estandar", "profesional", "industrial", "sencillo",
    "simple", "max", "maximo", "maxima", "extra", "encima",
}
_NAME_NUMBER_WORDS = {
    "un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "once": 11,
    "doce": 12, "veinte": 20, "treinta": 30,
}
# Conectores/artículos que separan un número de su producto ("3 DEL filtro").
_QTY_SKIP_WORDS = {"de", "del", "la", "el", "los", "las", "un", "una", "y", "e", "o"}


def _qty_from_tokens(tokens: list[str], pos: int) -> int:
    """Cantidad asociada a un token de producto: escanea hacia atrás hasta 3
    posiciones buscando un número o número-en-palabra ("3 del filtro" → 3,
    "2 ventiladores" → 2, "un ventilador" → 1). Si no hay → 1."""
    for back in range(1, min(4, pos + 1)):
        prev = tokens[pos - back]
        if prev.isdigit():
            try:
                qty = int(prev)
                return qty if 1 <= qty <= 99 else 1
            except (TypeError, ValueError):
                continue
        low = (prev or "").lower()
        if low in _NAME_NUMBER_WORDS:
            return _NAME_NUMBER_WORDS[low]
        if low in _QTY_SKIP_WORDS:
            continue
        # Verbo de selección ("quiero", "dame") corta la búsqueda: el número
        # pertenece a OTRA cláusula, no a este producto.
        break
    return 1


def _match_catalog_by_names(
    message: str, catalog: list[dict], drop_ambiguous: bool = False
) -> list[tuple[int, dict]]:
    """Coteja nombres/productos PARCIALES del mensaje contra los productos
    REALES del catálogo cacheado. Devuelve pares (cantidad, producto) de los
    productos encontrados, con cantidades explícitas ("2 ventiladores y 1
    colchón" → ventilador×2, colchón×1). Substring normalizado (sin tildes)
    con plural: "ventilador" ⊂ "ventiladores", "colchón" → Colchón Matrimonial."""
    norm_msg = _strip_accent(message or "").lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", norm_msg) if t]

    stop = _CHECKOUT_STOP_WORDS | _PRODUCT_NAME_EXTRA_WORDS
    words = [
        (i, t) for i, t in enumerate(tokens)
        if len(t) >= 3 and t not in stop and t not in _NAME_ARTICLES and t not in _NAME_JUNK_TOKENS
    ]
    if not words:
        return []

    sig_by_product: list[tuple[dict, list[str]]] = []
    for product in catalog:
        name = _strip_accent(
            str(product.get("name") or product.get("product_name") or "")
        ).lower()
        sig = [
            w for w in re.split(r"[^a-z0-9]+", name) if w
            and len(w) >= 3 and w not in _PRODUCT_TAIL_WORDS
        ]
        if sig:
            sig_by_product.append((product, sig))

    # Palabras AMBIGUAS: "aceite" aparece en 4 productos distintos, asi que no
    # puede decidir por si sola. Caso real: "4 unidades de la opcion 3 y un
    # filtro de aceite" agregaba los 4 aceites + el filtro porque "aceite"
    # matcheaba todos. Con el descarte, "filtro" (1 producto) gana y "aceite"
    # se ignora.
    hits_by_word: dict[str, set[str]] = {}
    for _w in {w for _, w in words}:
        _pids = set()
        for _p, _sig in sig_by_product:
            if any(_s in _w or _w in _s for _s in _sig):
                _pids.add(str(_p.get("id") or _p.get("product_id") or ""))
        if _pids:
            hits_by_word[_w] = _pids
    ambiguous = {w for w, pids in hits_by_word.items() if len(pids) > 1}

    matched: dict[str, list] = {}
    for pos, w in words:
        if drop_ambiguous and w in ambiguous:
            continue
        for product, sig in sig_by_product:
            for s in sig:
                if s in w or w in s:
                    pid = str(product.get("id") or product.get("product_id") or "")
                    qty = _qty_from_tokens(tokens, pos)
                    if pid in matched:
                        matched[pid][0] = max(matched[pid][0], qty)
                    else:
                        matched[pid] = [qty, product]
                    break
    return [(rec[0], rec[1]) for rec in matched.values()]


def _merge_cart_resolved(pairs: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Combina la misma línea (por product_id) sumando cantidades. Las
    repeticiones del mismo producto dentro de un turno se fusionan."""
    merged: dict[str, list] = {}
    for qty, product in pairs:
        pid = str(product.get("id") or product.get("product_id") or "")
        if not pid:
            continue
        if pid in merged:
            merged[pid][0] += qty
        else:
            merged[pid] = [qty, product]
    return [(rec[0], rec[1]) for rec in merged.values()]


def _resolve_cart_selection(
    message: str | None, catalog: list[dict]
) -> list[tuple[int, dict]] | None:
    """Resuelve una SELECCIÓN determinista de productos del carrito contra el
    catálogo REAL cacheado. En orden de prioridad:
      1. numeración explícita ("opción 1", "3 de la opción 5", "el 1 y el 2"),
      2. "ambos"/"todos"/"todo" → todos los ítems listados,
      3. afirmación/verbo de compra + nombre (parcial) del producto
         ("sí, un ventilador y un colchón", "quiero el ventilador y 2 filtros").
    Devuelve None si el mensaje NO es una selección clara (pregunta
    informativa, negación, catálogo vacío, índice fuera de rango…): en ese caso
    el LLM procesa (responder/buscar/aclarar). El interceptor NUNCA saluda ni
    re-lista el catálogo cuando devuelve una selección."""
    text = (message or "").strip()
    if not text or not catalog:
        return None

    numeric = _parse_option_selections(text)
    if numeric:
        resolved = []
        for qty, idx in numeric:
            if idx < 1 or idx > len(catalog):
                logger.warning(
                    "Cart selection: opción %d fuera de rango (catálogo=%d) -> LLM",
                    idx, len(catalog),
                )
                return None
            resolved.append((qty, catalog[idx - 1]))
        # Combo numérico + nombre ("sí, 3 de la opción 1 y el filtro"): los
        # nombres de producto que acompañen a los números también entran.
        if _AFFIRMATIVE_SELECT_RE.search(text) and not _NEGATION_RE.match(text):
            # drop_ambiguous: "4 de la opcion 3 y un filtro de aceite" no debe
            # arrastrar los 4 aceites (la palabra "aceite" es ambigua).
            resolved += _match_catalog_by_names(text, catalog, drop_ambiguous=True)
        return _merge_cart_resolved(resolved)

    if _BOTH_ALL_RE.search(text) and not _NEGATION_RE.match(text):
        return [(1, p) for p in catalog]

    if _PRODUCT_INFO_QUERY_RE.search(text):
        return None

    if not _AFFIRMATIVE_SELECT_RE.search(text) or _NEGATION_RE.match(text):
        return None

    hits = _match_catalog_by_names(text, catalog)
    if not hits:
        return None

    # Nombre GENERICO que coincide con VARIOS productos ("1 aceite" cuando hay 4
    # aceites): es ambiguo. Antes se agregaban todos (1 de cada uno); ahora se
    # delega al LLM para que pregunte cual y sugiera la cantidad habitual.
    # Si el mensaje enumera varios con 'y'/',', si son una seleccion explicita.
    _explicit_multi = re.search(
        r"\b(?:y|e|,|;|ademas|ambos|ambas|todos|todas|los\s+dos|las\s+dos)\b",
        text,
        re.IGNORECASE,
    )
    if len(hits) > 1 and not _explicit_multi:
        logger.info(
            "Cart selection: '%s' coincide con %d productos (ambiguo) -> LLM aclara",
            text[:60], len(hits),
        )
        return None

    return hits


def _looks_like_cart_selection(message: str | None, conversation_id: str | None) -> bool:
    """True si el mensaje es una SELECCIÓN de productos contra el catálogo
    cacheado (número de opción, ambos/todos o afirmación + nombre). Se usa para
    que el flujo de CHECKOUT (que pide nombre/pago) no secuestre un mensaje de
    selección cuando ya hay estado de checkout acumulado."""
    # Última lista mostrada (combos+productos en el orden que vio el cliente).
    catalog = get_catalog_display(conversation_id) or get_catalog_products(conversation_id)
    if not catalog:
        return False
    return _resolve_cart_selection(message, catalog) is not None


# ---------------------------------------------------------------------------
# Flujo de PRODUCTO PENDIENTE (oferta desde vitrina pública / chat)
# ---------------------------------------------------------------------------
# Cuando el cliente pregunta por UN producto concreto ("Me interesa el
# producto \"Ventilador\" (60.00 USD). ¿Está disponible?" — el mensaje exacto
# que genera el clic en la vitrina pública), el agente resuelve el producto
# REAL contra el catálogo del tenant y lo guarda como "pendiente de agregar".
# Un "sí" del cliente a continuación ejecuta add_to_cart DIRECTO con ese
# producto exacto (product_id/precio reales). Es el fix del bug: con 500
# productos el LLM ante el clic de la vitrina respondía re-listando TODO el
# catálogo (y el "sí" posterior volvía a listarlo por el sticky de selección).
# Patrón inequívoco de la vitrina: el nombre va ENTRE COMILLAS tras "producto".
_VITRINA_QUOTED_PRODUCT_RE = re.compile(
    r"""producto\s*["“](?P<name>[^"”]+)["”]""",
    re.IGNORECASE,
)
# Frases generales de interés por UN producto concreto ("me interesa X",
# "¿está disponible X?", "¿tienes X?", "¿cuánto cuesta X?"...). Solo se usa
# para EXTRAER el nombre candidato; la resolución contra el catálogo REAL
# (search_catalog) filtra cualquier falso positivo.
_PRODUCT_INTEREST_RE = re.compile(
    r"""(?:me\s+interesa(?:\s+el\s+producto|\s+el\s+|\s+la\s+|\s+un\s+|\s+una\s+)?"""
    r"|estoy\s+interesad[oa]\s+en\s+(?:el\s+|la\s+|un\s+|una\s+)?"
    r"|quiero\s+(?:comprar\s+|el\s+producto\s+|el\s+|la\s+|un\s+|una\s+)?"
    r"|quisier[ea]\s+(?:comprar\s+|el\s+|la\s+|un\s+|una\s+)?"
    r"|dame\s+(?:el\s+|la\s+|un\s+|una\s+)?"
    r"|est[aá]\s+disponible(?:\s+el\s+|\s+la\s+|\s+un\s+|\s+una\s+)?"
    r"|\btienen(?:s)?\s+(?:el\s+|la\s+|alg[uú]n\s+|alg[uú]na\s+)?"
    r"|\b(?:hay|h[aá]y)\s+(?:el\s+|la\s+|alg[uú]n\s+|alg[uú]na\s+)?"
    r"|\bvenden\s+(?:el\s+|la\s+)?"
    r"|cu[aá]nt[oa]\s+cuest\w*\s+(?:el\s+|la\s+)?"
    r"|precio\s+del\s+|precio\s+de\s+(?:el\s+|la\s+)?"
    r")\s*"
    r"[\"“]?(?P<name>[A-Za-zÁÉÍÓÚÑÜáéíóúñü0-9][A-Za-zÁÉÍÓÚÑÜáéíóúñü0-9 ,.\-/'/]{1,60})[\"”]?",
    re.IGNORECASE,
)
# Precio opcional entre paréntesis de la vitrina: "... (60.00 USD)".
_PRODUCT_PRICE_HINT_RE = re.compile(
    r"\(\s*(?P<price>\d+(?:[.,]\d+)?)\s*(?:USD|US\$|Bs\.?|BSS|E|EUR)?\s*\)",
    re.IGNORECASE,
)
# Confirmación CORTA de agregar el producto pendiente. Full-match aislado:
# "sí", "dale", "ok", "adelante", "agrégalo", "cóbralo", "me lo llevo"...
# Deben quedarse SOLOS para no secuestrar selecciones con nombre ("sí, un
# ventilador"), checkout ("listo"/"confirmar") ni negaciones ("no").
_PENDING_CONFIRM_RE = re.compile(
    r"""^\s*(?:"""
    r"""s[ií]|s[ií],?\s+(?:dale|claro|adelante|por\s+favor|agr[eé]g\w*|lo\s+quiero)|"""
    r"""d[au]le|dalo|adelante|claro(?:,\s*que\s+s[ií])?|ok|okey|okay|"""
    r"""de\s+acuerdo|perfecto|seguro|lo\s+quiero|s[ií]\s+lo\s+quiero|"""
    r"""agr[eé]g\w*|a[ñn]ad\w*|me\s+lo\s+ll[eé]v[oa]|c[oó]br\w*|"""
    r"""ll[eé]v[aá]mel[oa]|por\s+supuesto|v[aá]mos?|v[aá]mon\w*"""
    r""")\s*[.!]*\s*$""",
    re.IGNORECASE,
)
# Tokens que delatan que el "nombre" extraído NO es un producto (agenda/
# trámite/pedido), para que la extracción no secuestre esas intenciones.
_PENDING_PRODUCT_STOP_WORDS = {
    "agendar", "agendo", "agenda", "reagendar", "cita", "citas", "turno",
    "turnos", "cancelar", "reservar", "pedido", "factura", "cobrar",
    "servicio", "servicios", "reparacion", "reparaciones", "mantenimiento",
    "instalacion", "instalaciones", "envio", "entrega", "retiro", "nada",
    "ver", "mira", "mostrar", "colocar",
}
# Verbo de compra directa: "quiero/dame/me llevo/compra el X" → agregar al
# carrito YA (sin pasar por la pregunta "¿lo agrego?"). La vitrina usa "me
# interesa... ¿está disponible?" (pregunta → primero confirma disponibilidad).
_BUY_ORDER_VERB_RE = re.compile(
    r"\b(?:quier\w*|querr[ií]a|quisier\w*|dame|d[eé]me|d[eé]melo|"
    r"d[aá]melos|me\s+ll[eo]v[oa]|ll[eé]v[ae]mel[oa]|compr\w*|"
    r"adqui[eé]r\w*|necesit\w*|p[cá]sam\w*|lleve\w*)\b",
    re.IGNORECASE,
)
# Mensaje que es UNA pregunta ("¿está disponible?", "¿cuánto cuesta?") → la
# vitrina y las consultas informativas NO disparan compra directa.
_Q_MESSAGE_RE = re.compile(r"[¿?]|disponible\w*|cu[aá]nt[oa]\w*|precio\w*")


def _extract_pending_product(
    message: str | None,
) -> tuple[str, float | None] | None:
    """Extrae (nombre_producto, precio_hint) de un mensaje de la vitrina o de
    interés por UN producto concreto. None si no parece una consulta de un
    producto puntual (no secuestra citas/ORD-E/negaciones/multiproducto)."""
    text = (message or "").strip()
    if not text or len(text) > 180:
        return None

    # Negación y selección por número NO son interés de producto.
    if _NEGATION_RE.match(text) or _parse_option_selections(text):
        return None

    # Formato inequívoco de la vitrina: producto "X" (precio opcional).
    m = _VITRINA_QUOTED_PRODUCT_RE.search(text)
    if m:
        name = m.group("name").strip().strip('"“” \t')
        if not name:
            return None
        price = None
        pm = _PRODUCT_PRICE_HINT_RE.search(text)
        if pm:
            try:
                price = float(pm.group("price").replace(",", "."))
            except (TypeError, ValueError):
                price = None
        if _pending_name_blocked(name):
            return None
        return name, price

    m = _PRODUCT_INTEREST_RE.search(text)
    if m:
        name = m.group("name").strip().strip('"“” \t').rstrip(".,;:!?¿¡")
        name = re.sub(r"\s{2,}", " ", name)
        if 2 <= len(name) <= 60 and not _pending_name_blocked(name):
            return name, None
    return None


def _pending_name_blocked(name: str) -> bool:
    """True si el nombre extraído contiene tokens de agenda/trámite/pedido que
    jamás son un producto de la vitrina (evita capturar "quiero ver mis citas",
    "cancelar mi pedido", "agendar una cita"...)."""
    tokens = {
        t for t in re.split(r"[^a-z0-9]+", _strip_accent(name or "").lower()) if t
    }
    return bool(tokens & _PENDING_PRODUCT_STOP_WORDS)


def _pick_best_catalog_match(name: str, catalog: list[dict]) -> dict | None:
    """Elige el producto REAL del catálogo que coincide de forma inequívoca con
    el nombre preguntado (match exacto normalizado primero, luego substring).
    None si hay ambigüedad (varios candidatos) → el LLM aclara."""
    norm = _strip_accent(name or "").lower().strip()
    if not norm:
        return None
    exact: list[dict] = []
    partial: list[dict] = []
    for p in catalog:
        pname = _strip_accent(
            str(p.get("name") or p.get("product_name") or "")
        ).lower().strip()
        if not pname:
            continue
        if pname == norm:
            exact.append(p)
        elif norm in pname or pname in norm:
            partial.append(p)
    candidates = exact or partial
    if len(candidates) != 1:
        if len(candidates) > 1:
            logger.warning(
                "Pending product: match ambiguo para %r (%d candidatos) -> LLM aclara",
                name, len(candidates),
            )
        return None
    return candidates[0]


async def _resolve_pending_product(
    name: str,
    tenant_id: str,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Devuelve el producto REAL del catálogo del tenant que coincide con el
    nombre preguntado. Usa el cache de search_catalog de la conversación; si no
    hay catálogo cacheado, llama a search_catalog (como haría el LLM) y lo
    cachea. None si no hay match inequívoco o el catálogo es inalcanzable."""
    catalog = get_catalog_products(conversation_id)
    if not catalog:
        try:
            res = await execute_tool(
                "search_catalog",
                {"query_text": name},
                tenant_id,
                http_client,
                conversation_id=conversation_id,
            )
        except Exception:
            logger.warning("Pending product: search_catalog falló", exc_info=True)
            return None
        result = res.get("result") or {}
        products = result.get("products") if isinstance(result, dict) else []
        if not isinstance(products, list) or not products:
            logger.info(
                "Pending product: búsqueda '%s' sin resultados -> LLM responde",
                name,
            )
            return None
        store_catalog_products(conversation_id, tenant_id, products)
        catalog = products
    return _pick_best_catalog_match(name, catalog)


async def _confirm_pending_product(
    product: dict,
    tenant_id: str,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Ejecuta add_to_cart DIRECTO con el producto pendiente real y responde el
    resumen del carrito (mismo formato que el shortcut de selección). NUNCA se
    re-lista el catálogo. Devuelve la respuesta final o None si falló (fallback
    al LLM)."""
    product_id = str(product.get("id") or product.get("product_id") or "").strip()
    product_name = str(product.get("name") or product.get("product_name") or "Producto")
    try:
        price = float(product.get("price") or 0)
    except (TypeError, ValueError):
        price = 0.0

    if not product_id or price <= 0:
        logger.warning(
            "Pending product: producto malformado (%r) -> clear + LLM", product_name,
        )
        clear_pending_product(conversation_id)
        return None

    # Evitar mezclar: si el carrito tiene combos (u otro tipo), vaciarlo.
    if _cart_has_other_kind(conversation_id, "product"):
        clear_cart_cache(conversation_id)
        logger.info("Pending product: carrito con otro kind -> vaciado antes de agregar")

    logger.info(
        "Pending product: confirmación -> add_to_cart product_id=%s price=%s",
        product_id, price,
    )
    tool_result = await execute_tool(
        "add_to_cart",
        {
            "product_id": product_id,
            "product_name": product_name,
            "quantity": 1,
            "price": price,
        },
        tenant_id,
        http_client,
        conversation_id=conversation_id,
    )
    real_result = tool_result.get("result") or {}
    trace = [{
        "tool": "add_to_cart",
        "arguments": {
            "product_id": product_id,
            "product_name": product_name,
            "quantity": 1,
            "price": price,
        },
        "result": real_result,
        "duration_ms": tool_result.get("duration_ms", 0),
    }]

    if tool_result.get("error") or not (isinstance(real_result, dict) and real_result.get("cart")):
        clear_pending_product(conversation_id)
        logger.warning(
            "Pending product: add_to_cart falló (%s) -> LLM",
            tool_result.get("error") or (real_result or {}).get("error"),
        )
        return None

    clear_pending_product(conversation_id)
    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    if not items:
        items = [{"name": product_name, "quantity": 1, "price": price}]
    lines = "\n".join(
        f"• {it.get('name')} × {it.get('quantity')} — $"
        f"{_line_total(it.get('price'), it.get('quantity')):.2f}"
        for it in items
    )
    total = cart_total(cart)
    reply = (
        f"¡Listo! Agregué a tu carrito:\n{lines}\n\n"
        f"Total: ${total:.2f}.\n"
        f"¿Deseas agregar algo más o procedemos a procesar el pedido?"
    )
    return {
        "reply": reply,
        "tool_calls": trace,
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": False,
        "booking_success": False,
        "reminder_action": None,
    }


async def _try_pending_product_flow(
    message: str,
    tenant_id: str,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Flujo determinista del PRODUCTO PENDIENTE (oferta de vitrina/chat):
      1/ Confirmación corta ("sí"/"dale"/"agrégalo") con producto pendiente →
         add_to_cart DIRECTO (nunca se re-lista el catálogo). En la vitrina, un
         clic produce el mensaje de interés y el "sí" posterior agrega el ítem.
      2/ Negación ("no") → limpia el pendiente (el LLM responde amablemente).
      3/ Interés por UN producto concreto → lo resuelve contra el catálogo REAL
         y lo guarda como pendiente, respondiendo disponibilidad + "¿lo agrego?"
         de forma determinista (el LLM no re-lista los 500 productos).
    Devuelve None si no aplica (el flujo normal/LLM procesa)."""
    text = (message or "").strip()
    if not text:
        return None

    pending = get_pending_product(conversation_id)

    if pending is not None and _NEGATION_RE.match(text):
        logger.info("Pending product: negación %r -> clear pending", text)
        clear_pending_product(conversation_id)
        return None

    extracted = _extract_pending_product(text)

    if (
        pending is not None
        and extracted is None
        and _PENDING_CONFIRM_RE.fullmatch(text)
    ):
        return await _confirm_pending_product(
            pending, tenant_id, conversation_id, http_client
        )

    if extracted is None:
        # No hay consulta de un producto concreto ni confirmación disponible:
        # el resto de flujos (checkout, selección por opción, slot, LLM) procesa.
        return None

    name, price_hint = extracted

    # Una SELECCIÓN explícita contra el catálogo cacheado ("quiero el 1 y el 2")
    # la resuelve el shortcut de selección: aquí no capturamos pending.
    if _looks_like_cart_selection(text, conversation_id):
        return None

    product = await _resolve_pending_product(
        name, tenant_id, conversation_id, http_client
    )
    if product is None:
        return None

    product_id = str(product.get("id") or product.get("product_id") or "").strip()
    product_name = str(product.get("name") or product.get("product_name") or "Producto")
    try:
        price = float(product.get("price") or 0)
    except (TypeError, ValueError):
        price = 0.0
    try:
        stock = int(product.get("stock") or 0)
    except (TypeError, ValueError):
        stock = 0
    currency = str(product.get("currency") or "USD")

    if not product_id or price <= 0:
        logger.warning(
            "Pending product: producto %r malformado del catálogo -> LLM",
            product_name,
        )
        return None

    if stock <= 0:
        logger.info("Pending product: '%s' sin stock -> respuesta determinista", product_name)
        clear_pending_product(conversation_id)
        return {
            "reply": f"Actualmente no tenemos stock de *{product_name}*. "
                     f"¿Quieres ver el catálogo completo o te busco algo más?",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    store_pending_product(conversation_id, tenant_id, {
        "id": product_id,
        "name": product_name,
        "price": price,
        "currency": currency,
    })

    # Si el cliente ya pidió el producto con verbo de compra ("quiero el
    # ventilador", "dame el filtro", "me llevo el aceite"), agregar YA mismo al
    # carrito en vez de volver a preguntar "¿lo agrego?". La vitrina ("me
    # interesa... ¿está disponible?") NO tiene verbo de compra → pregunta.
    if (
        not _Q_MESSAGE_RE.search(text)
        and _BUY_ORDER_VERB_RE.search(text)
        and not _NEGATION_RE.match(text)
    ):
        logger.info(
            "Pending product: orden de compra '%s' -> add_to_cart directo",
            text,
        )
        return await _confirm_pending_product(
            {"id": product_id, "name": product_name, "price": price},
            tenant_id, conversation_id, http_client,
        )

    hint = f" a ${price:.2f} {currency}" if price_hint is None else ""
    logger.info(
        "Pending product: capturado '%s' (id=%s) para conv=%s",
        product_name, product_id, conversation_id,
    )
    reply = (
        f"¡Claro! *{product_name}* está disponible{hint}. "
        f"¿Deseas que lo agregue a tu carrito?"
    )
    return {
        "reply": reply,
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": False,
        "booking_success": False,
        "reminder_action": None,
    }

# ---------------------------------------------------------------------------
# Shortcut determinista de selección de slot ("1", "opción 2", "el 1 carlos")
# ---------------------------------------------------------------------------
# Si el cliente responde con un número/ordinal de los que YA listó
# check_availability en esta conversación, el agente agenda DIRECTAMENTE con el
# slot EXACTO del _SLOT_CACHE (sin pasar por el LLM). Elimina el bucle infinito
# del flujo de reserva: el LLM no lograba mapear respuestas cortas a un
# datetime_start válido, el Slot Guard descartaba la llamada y el modelo volvía
# a listar horarios.
_SLOT_INDEX_MAX = 20
_NON_NAME_TOKENS = {
    "am", "pm", "a.m", "p.m", "horas", "hora", "hrs", "hs",
    "cita", "citas", "turno", "turnos", "opcion", "opción",
}
_NAME_ARTICLES = {"el", "la", "los", "las", "un", "una", "unos", "unas"}
# Raíces de roles de personal/familia derivada de staff: si el tail tras el
# número menciona a un trabajador o tal cual ("mecnico rios", "mec. torres"),
# NO es un nombre de cliente: se descarta el tail completo (el propio número
# de slot ya codifica al staff — no hace falta repetirlo como nombre).
_STAFF_STEMS = (
    "mec", "mecan", "tecn", "técn", "doc", "prof", "ingen", "enferm",
    "licenc", "señor", "sr", "sra", "srita", "dr", "dra",
)
# Basura/roles que nunca forman parte de un nombre de cliente: si el tail tras
# el número contiene alguno, ese tail NO se usa como nombre (se ignora y se
# resuelve el nombre desde el historial / "Cliente WhatsApp").
_NAME_JUNK_TOKENS = {
    "con", "de", "y", "del", "por", "para", "mi", "mis", "tu", "te",
    "le", "lo", "se", "ello", "ellos", "ellas", "nosotros", "vosotros",
    "ustedes", "usted", "ese", "esa", "eso", "esta", "este",
    "favor", "porfavor", "porfa", "gracias",
    "mec", "mecanico", "mecanica", "mecánico", "mecánica",
    "tecnico", "tecnica", "técnico", "técnica",
    "doctor", "dra", "dr", "prof", "profesor", "ingeniero",
    "enfermera", "licenciado", "licenciada", "señor", "sr", "sra",
}
# Si el tail parece una hora/periodo ("pm", "am", "12:30", "horas"),
# NO es una selección de slot: hay que dejar que el LLM agende la hora pedida.
_TIME_TAIL_RE = re.compile(
    r"\b(?:a\.?m|p\.?m|am|pm)\b|:\d{1,2}|\b(?:horas?|hrs?)\b|\b(?:a las|a la)\b",
    re.IGNORECASE,
)

# Solo interesa el número inicial (1..99) más el prefijo de palabra opcional.
# Ignora puntuación, saltos de línea y cualquier texto posterior: si el mensaje
# EMPIEZA con un dígito dentro del rango de slots, el atajo lo captura SIEMPRE.
_SLOT_NUMBER_RE = re.compile(
    r"^[ \t\W]*(?:(?:el|la|los|las|opci[oó]n|opciones?|n[uú]mero|num)\s*[.:\- \t]*)?"
    r"(?P<n>\d{1,2})\b",
    re.IGNORECASE,
)
_ORDINAL_MAP = {
    "primera": 1, "primer": 1, "primero": 1,
    "segunda": 2, "segundo": 2,
    "tercera": 3, "tercer": 3, "tercero": 3,
    "cuarta": 4, "cuarto": 4,
    "quinta": 5, "quinto": 5,
    "sexta": 6, "sexto": 6,
    "septima": 7, "séptima": 7, "septimo": 7, "séptimo": 7,
    "octava": 8, "octavo": 8,
}
_CUSTOMER_NAME_RE = re.compile(
    r"(?:me llamo|soy|mi nombre es|nombre es|me llaman|mi nombre)\s+"
    r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,40}"
    r"(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,40}){0,2})",
    re.IGNORECASE,
)


def _extract_customer_name_checkout(text: str) -> str:
    """Nombre del cliente en contexto de CHECKOUT (carrito con ítems).

    Prioriza el patrón explícito ('me llamo/soy/mi nombre es...'). Si el
    cliente da el nombre suelto dentro del mensaje del pedido ('carlos zapata
    efectivo', 'Carlos zapata'), lo extrae descartando las palabras meta del
    checkout (método de pago, entrega, asentimientos, verbos de cierre y
    conectores). Devuelve '' si tras el filtro no queda un nombre plausible:
    así el checkout NUNCA se inventa un nombre (lo pedirá al cliente)."""
    text = (text or "").strip()
    if not text:
        return ""
    # Si el mensaje es claramente una DIRECCION de envio ("domicilio: calle 5",
    # "direccion: av principal"), NO extraer un nombre de ahi (bug: "Calle Av
    # Principal" usado como nombre del cliente).
    if re.search(r"(?:domicilio|direcci[o\u00f3]n|env[i\u00ed]o|calle|avenida|av\.)\s*[:\-]", text, re.IGNORECASE):
        return ""
    # Intención de CANCELAR pedidos ("cancela ambas órdenes", "anula mi
    # pedido"): jamás es un nombre (bug en vivo 09-dic: "Cancela Ambas
    # Órdenes" quedó como customer_name de una orden nueva).
    if _ORDER_CANCEL_ORDERS_RE.search(_strip_accent(text)) or _ORDER_CANCEL_ORDERS_RE.search(text):
        return ""
    m = _CUSTOMER_NAME_RE.search(text)
    if m:
        return _clean_name_words(m.group(1))
    return _clean_name_words(text)


def _clean_name_words(text: str) -> str:
    """El nombre va al PRINCIPIO del mensaje: se saltan los terminos del pedido
    iniciales y se corta en el primero que aparezca. Asi "jose araujo pago
    movil retiro en sucursal" -> "Jose Araujo" (antes: "Jose Araujo Sucursal"),
    y "soy jose araujo envio a domicilio" -> "Jose Araujo"."""
    tokens = [t.strip(".,;:!?¡¿()[]-—_/\\\"'“”«»") for t in re.split(r"\s+", text or "")]
    tokens = [t for t in tokens if t]
    start = 0
    while start < len(tokens) and _is_name_junk(tokens[start]):
        start += 1
    words: list[str] = []
    for w in tokens[start:]:
        if _is_name_junk(w):
            break
        words.append(w)
        if len(words) == 3:
            break
    if not words:
        return ""
    return " ".join(words).title()


def _is_name_junk(word: str) -> bool:
    if not word.isalpha() or len(word) < 2:
        return True
    low = word.lower()
    return low in _CHECKOUT_STOP_WORDS or low in _NAME_ARTICLES or low in _NAME_JUNK_TOKENS


def _extract_name_from_tail(tail: str) -> str:
    """Best-effort: extrae hasta 3 palabras alfabéticas del texto que sigue al
    número como posible nombre. Ignora basura y roles; si el tail menciona a
    un trabajador (staff) o no queda nada útil, devuelve '' (el caller toma el
    nombre del contexto o 'Cliente WhatsApp')."""
    if not tail:
        return ""
    words: list[str] = []
    for token in re.split(r"\s+", tail.strip()):
        w = token.strip(".,;:!?¡¿()[]-—_/\\\"'“”«»")
        if not w:
            continue
        if any(w.lower().startswith(stem) for stem in _STAFF_STEMS):
            return ""
        if len(w) < 2 or not w.isalpha():
            continue
        low = w.lower()
        if low in _NON_NAME_TOKENS or low in _NAME_ARTICLES or low in _NAME_JUNK_TOKENS:
            continue
        words.append(w)
        if len(words) == 3:
            break
    return " ".join(words)


def _is_time_tail(tail: str) -> bool:
    """True si el texto que sigue al número describe una hora ('2 pm', '12:30',
    'a las 3') y por tanto NO es una selección de slot."""
    return bool(_TIME_TAIL_RE.search(tail or ""))


def _parse_slot_selection(message: str) -> tuple[int, str] | None:
    """Devuelve (índice 1-based, nombre adjunto '') si message es una selección
    de slot ('1', 'el 2', 'opción 3', 'la primera', '1. \nCarlos Zapata',
    '1 mecnico rios carlos zapata'). El nombre adjunto es best-effort y NUNCA
    aborta: si el número inicial es válido, la selección se captura siempre
    (el texto posterior ajeno se ignora y el nombre se resuelve en el caller
    desde el contexto o con 'Cliente WhatsApp').
    None solo si no hay número inicial, está fuera del rango 1.._SLOT_INDEX_MAX
    o el tail es una hora (lo decide el LLM)."""
    if not message:
        return None
    text = re.sub(r"\s+", " ", message).strip()
    if not text:
        return None
    low = text.lower()
    for art in ("", "el", "la", "los", "las", "un", "una", "unos", "unas"):
        for word, idx in _ORDINAL_MAP.items():
            if low == (f"{art} {word}").strip():
                return idx, ""
    m = _SLOT_NUMBER_RE.match(text)
    if m:
        try:
            n = int(m.group("n"))
        except ValueError:
            return None
        if 1 <= n <= _SLOT_INDEX_MAX:
            tail = text[m.end():]
            if _is_time_tail(tail):
                return None
            return n, _extract_name_from_tail(tail)
    return None


def _detect_slot_selection(message: str) -> int | None:
    parsed = _parse_slot_selection(message)
    return parsed[0] if parsed else None


def _customer_name_from_context(context: list[dict] | None) -> str:
    for item in reversed(context or []):
        if item.get("role") not in ("user", "customer"):
            continue
        m = _CUSTOMER_NAME_RE.search(str(item.get("content") or ""))
        if m:
            return m.group(1).title()
    return ""


def _friendly_start_time(datetime_start: str, tenant_tz: str) -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    iso = datetime_start
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        tz = ZoneInfo(tenant_tz or "UTC")
        dt = dt.astimezone(tz)
        return f"{dt.strftime('%H:%M')} ({dt.tzname() or 'UTC'})"
    except Exception:
        hhmm = iso[11:16] if len(iso) >= 16 else iso
        return f"{hhmm} (UTC)"


def _normalize_provider_config(value: Any) -> dict:
    """Convierte provider_config a dict, tengo venga como dict, None o string
    JSON (psycopg devuelve las columnas JSONB como str; el .get() posterior
    reventaría con AttributeError)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except (TypeError, ValueError):
            pass
    return {}


# El asistente está en un flujo de GESTIÓN de cita (reagendar/cancelar) y acaba
# de pedir una elección numerada (profesional, horario, cita). Bug real: el
# cliente respondió "1" a "indícame el número de la opción para REAGENDAR" y
# _try_direct_book lo interpretó como selección de slot del cache → creó una
# cita NUEVA (196029) en vez de mover la 903954, que quedó intacta.
_MANAGE_QUESTION_RE = re.compile(
    r"(?:reagend\w*|reprogram\w*|"
    # "el cambio de tu cita", "cambiar la fecha", "cambiar de horario"...
    r"cambi[oe]\w*(?:\s+(?:de\s+)?)?\s*(?:tu|la|mi|el|esta|de|del)?\s*(?:cita|fecha|hora|horario)|"
    r"nuev[ao]\s+(?:fecha|hora|horario|dia| d[ií]a)|"
    r"cancel\w*(?:\s+(?:tu|la|mi|el|esta|de))*\s*cita|"
    r"con\s+qui[eé]n\s+(?:prefiere|desea|quieres|te\s+atiende)|"
    r"qu[eé]\s+cita\s+(?:deseas|quieres)\s+(?:reagendar|cancelar|ver)|"
    r"dime\s+el\s+c[oó]digo\s+de\s+una\s+cita)",
    re.IGNORECASE,
)


def _last_assistant_asks_manage(context: list[dict] | None) -> bool:
    """True si el ÚLTIMO turno del asistente fue una pregunta de gestión de cita
    (reagendar/cancelar), no una lista de horarios para reservar.

    Se usa para que un número del cliente no sea secuestrado por el atajo de
    reserva: en ese contexto el número elige profesional/horario/cita de un
    flujo de GESTIÓN que debe continuar el LLM."""
    if not context:
        return False
    for msg in reversed(context):
        if not isinstance(msg, dict):
            continue
        # Laravel manda los turnos del bot como role="model" (ver
        # ProcessIncomingWhatsApp::recentHistory); el /chat directo usa
        # "assistant". Aceptamos ambos.
        if str(msg.get("role") or "").lower() not in ("assistant", "model"):
            continue
        return bool(_MANAGE_QUESTION_RE.search(str(msg.get("content") or "")))
    return False


# Estado "saludo con carrito": al recibir un 'hola' con items, se pregunta al
# cliente si quiere seguir antes de limpiar. Se guarda en la entrada del carrito
# para que el turno siguiente sepa que hay una pregunta pendiente.
_CART_GREETING_FLAG = "greeted_with_cart"


def _cart_items(conversation_id: str | None) -> list:
    entry = get_cart_cache(conversation_id)
    return list((entry or {}).get("items") or [])


def _pending_greeting_cart(conversation_id: str | None) -> bool:
    entry = get_cart_cache(conversation_id)
    return bool(entry and entry.get(_CART_GREETING_FLAG))


def _mark_greeting_cart(conversation_id: str | None) -> None:
    entry = get_cart_cache(conversation_id)
    if entry:
        entry[_CART_GREETING_FLAG] = True


def _clear_greeting_cart(conversation_id: str | None) -> None:
    entry = get_cart_cache(conversation_id)
    if entry:
        entry.pop(_CART_GREETING_FLAG, None)


def _cart_summary_text(conversation_id: str | None) -> str:
    cart = get_cart_cache(conversation_id)
    lines = ["🛒 *Tu carrito actual:*"]
    for item in (cart or {}).get("items") or []:
        qty = _as_int(item.get("quantity"), 1)
        price = _as_float(item.get("price"), 0.0)
        lines.append(f"• {qty}× {item.get('name')} — ${qty * price:.2f}")
    lines.append(f"*Total:* ${cart_total(cart):.2f}")
    return "\n".join(lines)


def _try_clear_cart(message: str, conversation_id: str | None) -> dict | None:
    """Vacía el carrito cuando el cliente lo pide explícitamente.

    Bug real (16-nov): "vacia el carrito" no tenía caso, y el trigger de
    checkout lo interpretaba como un NOMBRE ("Vacia Carrito") y arrancaba el
    pedido. Sin esta salida el cliente no podía deshacer un carrito con
    artículos de más.

    Solo dispara con verbo de vaciado/limpieza + la palabra "carrito" (o
    "todo"/"todo el carrito"). No aplica si el mensaje es una pregunta.
    """
    text = (message or "").strip()
    if not conversation_id or not text:
        return None
    if "?" in text or "¿" in text:
        return None
    if not _CLEAR_CART_RE.search(text):
        return None

    had_items = empty_cart_cache(conversation_id)
    clear_checkout_state(conversation_id)

    if had_items:
        return _shortcut_response(
            "🗑️ Listo, vacié tu carrito. ¿Qué te gustaría agregar ahora?",
            conversation_id,
        )

    return _shortcut_response(
        "🛒 Tu carrito ya estaba vacío. ¿Qué te gustaría agregar?",
        conversation_id,
    )


async def _try_remove_from_cart(
    message: str,
    conversation_id: str | None,
    tenant_id: str,
    tenant_tz: str | None = None,
) -> dict | None:
    """Quita del carrito los productos que el cliente nombra.

    Sin esta salida el cliente quedaba atascado: si un producto sin stock
    entraba al carrito (no hay validación al agregar), el checkout fallaba con
    'no hay suficiente stock' y NO existía forma de sacarlo — el carrito solo se
    vaciaba con un checkout exitoso o un saludo limpio.

    Se dispara con un verbo de QUITAR + un nombre que matchee un item del
    carrito. No aplica si el mensaje es una pregunta.
    """
    text = message or ""
    if not conversation_id or not _REMOVE_FROM_CART_RE.search(text):
        return None
    if "?" in text or "¿" in text:
        return None

    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    if not items:
        return None

    norm = _strip_accent(text.lower())
    kept, removed = [], []
    for item in items:
        name = _strip_accent(str(item.get("name") or "")).lower().strip()
        if len(name) >= 3 and name in norm:
            removed.append(item)
        else:
            kept.append(item)

    # Pronombre sin nombre ("sí, quítalo"): si el carrito tiene UN solo producto
    # distinto, es obvio cuál es. Si hay varios, no se adivina.
    remove_all = False
    if not removed:
        distinct = {str(i.get("product_id") or i.get("name")) for i in items}
        if len(distinct) == 1:
            removed = list(items)
            remove_all = True

    if not removed:
        return None

    updated = remove_from_cart_cache(
        conversation_id,
        product_ids=[str(i.get("product_id")) for i in removed],
        remove_all=remove_all,
    ) or {"items": []}
    cart = updated
    kept = updated.get("items") or []

    lines = [f"🗑️ Quité del carrito: {', '.join(str(i.get('name') or 'producto') for i in removed)}."]
    if kept:
        lines.append("")
        lines.append("🛒 *Carrito actual:*")
        for item in kept:
            qty = _as_int(item.get("quantity"), 1)
            lines.append(f"• {qty}× {item.get('name')} — ${_as_float(item.get('price'), 0.0) * qty:.2f}")
        lines.append(f"\n💰 Total: ${cart_total(cart):.2f}")
        lines.append("¿Deseas agregar algo más o procedemos a procesar el pedido?")
    else:
        lines.append("El carrito quedó vacío. ¿Quieres agregar otra cosa?")

    return _shortcut_response("\n".join(lines), conversation_id)


async def _try_direct_book(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    business_model: str,
    tenant_tz: str,
    http_client: httpx.AsyncClient,
    reminder_pending: bool = False,
    force_slot: bool = False,
) -> dict | None:
    """Agenda DIRECTAMENTE (sin LLM) cuando el cliente responde con un número,
    ordinal u 'opción N' de la lista que ya devolvió check_availability.

    El slot se toma EXACTO del _SLOT_CACHE (start_time normalizado, service_id
    y staff_id reales), así que ninguna hora inventada puede colarse: la tool
    create_appointment valida ese mismo datetime_start contra el cache.

    Solo aplica a tenant agendable (services/hybrid) y fuera del flujo de
    recordatorios. Devuelve None si no aplica (deja que el LLM procese) o la
    respuesta final completa (igual que process()).

    force_slot=True: la selección de slot es una reserva PENDIENTE (el cliente
    respondió el número tras mostrarle check_availability). En ese caso el
    aislamiento de flujo de venta NO aplica: la cita gana y no se puede saltar
    al catálogo."""
    if business_model not in ("services", "hybrid") or reminder_pending:
        return None
    # Aislamiento de flujos: si hay una venta en curso (producto de catálogo en
    # discusión, cantidades, carrito) y el mensaje NO pide explícitamente
    # citas, el número/ordinal pertenece a la compra ("3 unidades del filtro")
    # y NO puede interpretarse como selección de slot del taller.
    if not force_slot and not _is_booking_request(message) and _has_active_purchase_flow(conversation_id, message):
        logger.info(
            "Direct book blocked: active purchase flow (conv=%s, message=%r)",
            conversation_id, (message or "")[:80],
        )
        return None
    # El cliente está respondiendo a una pregunta de GESTIÓN (reagendar/cancelar),
    # no eligiendo un slot de una reserva nueva: el número pertenece a esa
    # elección y debe continuar el LLM con reschedule_or_cancel_appointment.
    # Se evalúa incluso con force_slot=True, porque el estado "slot pending" es
    # un falso positivo en este contexto (el número no es de una reserva nueva).
    if _last_assistant_asks_manage(context):
        logger.info(
            "Direct book blocked: la última pregunta del asistente es de gestión "
            "de cita (conv=%s, message=%r)",
            conversation_id, (message or "")[:80],
        )
        return None
    selection = _parse_slot_selection(message)
    if selection is None:
        return None
    idx, name_attached = selection

    stored = get_stored_slots(conversation_id)
    if not stored:
        return None
    # El cache debe corresponder a este tenant (conversation_id no es único global).
    if stored.get("tenant_id") != tenant_id:
        return None
    slots = stored.get("slots") or []
    if idx < 1 or idx > len(slots):
        # Fuera de rango: no reservar el horario equivocado; que el LLM informe
        # el rango válido.
        return None

    slot = slots[idx - 1]
    service_id = stored.get("service_id")
    staff_id = str(slot.get("staff_id") or stored.get("staff_id") or "")
    datetime_start = str(slot.get("start_time") or "")
    if not service_id or not staff_id or not datetime_start:
        return None

    name = (
        name_attached.strip().title()
        if name_attached
        else (_customer_name_from_context(context) or "Cliente WhatsApp")
    )

    logger.info(
        "Direct book (slot selection): idx=%d slot=%s service=%s staff=%s tenant=%s",
        idx, datetime_start, service_id, staff_id, tenant_id,
    )

    tool_result = await execute_tool(
        "create_appointment",
        {
            "customer_phone": customer_phone or "",
            "customer_name": name,
            "service_id": service_id,
            "staff_id": staff_id,
            "datetime_start": datetime_start,
        },
        tenant_id,
        http_client,
        customer_phone,
        customer_id,
        conversation_id,
        tenant_tz=tenant_tz,
    )
    result = tool_result.get("result") or {}
    tool_error = tool_result.get("error")
    trace = [{
        "tool": "create_appointment",
        "arguments": {
            "service_id": service_id,
            "staff_id": staff_id,
            "datetime_start": datetime_start,
        },
        "result": result,
        "duration_ms": tool_result.get("duration_ms", 0),
    }]

    def _response(reply: str, success: bool) -> dict:
        return {
            "reply": reply,
            "tool_calls": trace,
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": success,
            "reminder_action": None,
        }

    if tool_error or not (isinstance(result, dict) and result.get("done")):
        code = (result.get("error") or {}).get("code") if isinstance(result, dict) else None
        if code == "booking_conflict":
            return _response(
                "Ese horario acaba de ser ocupado. Dime de nuevo qué día prefieres "
                "y verifico disponibilidad.",
                False,
            )
        logger.warning("Direct book error: %s", tool_error or result)
        return _response(
            "No pude agendar la cita en ese horario. Puede que ya esté ocupado "
            "o que falte un dato. Escribe de nuevo qué día y hora prefieres y "
            "reviso disponibilidad.",
            False,
        )

    appt = result.get("appointment") or {}
    appt_id = result.get("appointment_id") or appt.get("id")
    booking_code = result.get("booking_code") or (appt.get("booking_code") if isinstance(appt, dict) else None)
    time_str = _friendly_start_time(datetime_start, tenant_tz)
    if booking_code:
        id_part = f"Código de cita: {booking_code}. "
    else:
        # Sin código no se expone el UUID (el cliente nunca debe verlo).
        id_part = ""

    # CASO-06 Fase 1 — si la cita quedó PENDING_PAYMENT (seña requerida), el
    # reply de éxito incluye las INSTRUCCIONES de pago del proveedor local y el
    # pedido de confirmar con la referencia. Con require_deposit=false el texto
    # original se conserva EXACTO (regresión cero para los tests existentes).
    payment = appt.get("payment") if isinstance(appt, dict) else None
    pending_local = (
        isinstance(payment, dict)
        and payment.get("status") == "PENDING"
        and bool(payment.get("instructions"))
    )
    try:
        await _notify_adapter_owner(
            tenant_id,
            "appointment_created",
            {
                "reference_code": booking_code or appt_id,
                "customer_name": name,
                "customer_phone": customer_phone,
                "service_time": time_str,
            },
            http_client,
        )
    except Exception:
        pass
    if pending_local:
        return _response(
            f"¡Listo! ✅ Tu cita quedó agendada para las {time_str}. {id_part}\n\n"
            "💰 Para reservar tu horario se requiere una seña de "
            f"{payment.get('amount', '')} {payment.get('currency', '')}:\n"
            + "\n".join(f"• {line}" for line in payment["instructions"])
            + "\n\nCuando hagas el pago, escríbeme la REFERENCIA del comprobante "
              "(los últimos 6 dígitos) para registrarla y que el negocio la "
              "verifique. Para cancelar este horario dentro de las próximas 24 "
              "horas, dime 'cancelar cita'.\n\n¿Necesitas algo más?",
            True,
        )

    # CASO-06 Fase 2 — proveedor ONLINE (Stripe): la cita quedó PENDING_PAYMENT
    # y Laravel expuso el enlace de checkout en payment_link (body completo
    # incluido en `appointment`). El cliente paga SOLO (sin referencia manual):
    # el webhook confirma y la cita pasa a CONFIRMED automáticamente. El reply
    # entrega el enlace; jamás un UUID (login: Código de cita o nada).
    pending_online = (
        isinstance(appt, dict)
        and appt.get("status") == "PENDING_PAYMENT"
        and bool(appt.get("payment_link"))
    )
    if pending_online:
        url = appt["payment_link"]
        amount_str = ""
        if isinstance(payment, dict):
            amount_str = f" de {payment.get('amount', '')} {payment.get('currency', '')}"
        return _response(
            f"¡Listo! ✅ Tu cita quedó agendada para las {time_str}. {id_part}\n\n"
            f"💰 Para reservar tu horario se requiere una seña{amount_str}:\n"
            f"🔗 Paga aquí: {url}\n\n"
            "Al completar el pago tu cita se confirma automáticamente. "
            "Para cancelarla dentro de las próximas 24 horas, dime 'cancelar cita'.\n\n"
            "¿Necesitas algo más?",
            True,
        )

    return _response(
        f"¡Listo! ✅ Tu cita quedó agendada para las {time_str}. {id_part}¿Necesitas algo más?",
        True,
    )


# ---------------------------------------------------------------------------
# CASO-06 Fase 1 — Confirmación determinista de pago de seña (provider local)
# ---------------------------------------------------------------------------
# El cliente agendó una cita que requirió seña (PENDING_PAYMENT) y el agente le
# entregó las instrucciones + pidió la REFERENCIA del comprobante. Cuando en un
# turno posterior el cliente dice que ya pagó y da la referencia (últimos dígitos
# del comprobante), este interceptor registra el pago SOLO con datos reales:
# POST /customers/{customer_id}/payments/confirm (resuelve la última cita
# PENDING_PAYMENT del cliente y su payment PENDING; nunca se exponen UUIDs al
# LLM). NO cobra nada: deja verification_status=PENDING para que el negocio
# verifique en el panel (PAID + cita CONFIRMED + WhatsApp ✅).
#
# Guards: fuera de slot_pending/reminder_pending, e intención de pago +
# referencia numérica (servicios/hybrid = seña de cita; retail = pedido tienda,
# conocido por el ledger de la BD — no importa el rubro). Fail-open: CUALQUIER
# duda devuelve None y el LLM procesa (la intención de pago sin referencia es
# ambigua; la respuesta confusa nunca puede llegar al cliente).
_PAYMENT_CONFIRM_INTENT_RE = re.compile(
    r"\b(?:"
    r"pagu(?:[eé])?(?!\w)"
    r"|ya\s+(?:lo\s+)?pagu(?:[eé])?(?!\w)"
    r"|hice\s+(?:el|un)?\s*pago"
    r"|he\s+(?:realizado|hecho)\s+el\s+pago"
    r"|pago\s+(?:hecho|realizado|enviado|listo|completado)"
    r"|complet[ée]\s*(?:el|mi)?\s*pago"
    r"|realiz[ée]\s*(?:el|mi)?\s*pago"
    r"|transfer(?:í|i|encia|ir)?(?!\w)"
    r"|transfier\w+(?!\w)"
    r"|deposit[ée]?(?!\w)"
    r"|abon[ée]?(?!\w)"
    r"|consign[ée]?(?!\w)"
    r"|confirm(?:é|o|ado)\s+(?:el|mi)?\s*pago"
    r"|comprobante"
    r"|referencia\s*(?:del\s+)?pago"
    r")\b",
    re.IGNORECASE,
)
_REFERENCE_DIGITS_RE = re.compile(r"(?<!\d)(\d{6,16})(?!\d)")


async def _try_payment_confirm(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
    business_model: str,
    http_client: httpx.AsyncClient,
    reminder_pending: bool = False,
) -> dict | None:
    """Registra la referencia de la seña si el cliente dice que ya pagó.

    Solo dispara cuando el mensaje combina intención de pago + una referencia
    numérica (los últimos 6-16 dígitos del comprobante). Devuelve None si no
    aplica, si no hay cita pendiente de pago real (el LLM explica con datos de
    get_customer_appointments) o ante cualquier error (fail-open)."""
    # Cualquier rubro (aseguramiento CASO-06 + pedidos tienda 01-oct): el
    # confirm de señas anda en services/hybrid; el de pedidos (post-motor) lo
    # usa retail igual — el POST de Laravel decide por teléfono si el cliente
    # tiene algo pendiente, y el anti-fraude cierra desde la tabla payments.
    if reminder_pending:
        return None
    text = (message or "").strip()
    if not text:
        return None

    # Flujo nuevo: no-clock-until-payment-reportedbloque sólo si el mensaje es
    # casi puro dígito (ref. pegada suelta) y hay chance de pago abierto. Sin
    # contexto claro (el gobierno del interlocutor), el LLM procesa.
    is_bare_reference = bool(re.match(r"^\D{0,3}\d{4,16}\D{0,2}$", text))
    if not _PAYMENT_CONFIRM_INTENT_RE.search(text) and not is_bare_reference:
        return None
    ref_match = _REFERENCE_DIGITS_RE.search(text)
    if not ref_match:
        return None
    reference = ref_match.group(1)

    args: dict[str, Any] = {"reference": reference}
    method = _extract_payment_method(text)
    if method:
        args["payment_method"] = method

    tool_result = await execute_tool(
        "confirm_payment",
        args,
        tenant_id,
        http_client,
        customer_phone,
        customer_id,
        conversation_id,
    )
    result = tool_result.get("result") or {}
    tool_error = tool_result.get("error")
    trace = [{
        "tool": "confirm_payment",
        "arguments": {"reference": reference},
        "result": result,
        "duration_ms": tool_result.get("duration_ms", 0),
    }]

    def _response(reply: str, success: bool) -> dict:
        return {
            "reply": reply,
            "tool_calls": trace,
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": success,
            "reminder_action": None,
        }

    if tool_error or not (isinstance(result, dict) and result.get("done")):
        code = (result.get("error") or {}).get("code") if isinstance(result, dict) else None
        if code in ("no_pending_payment", "payment_not_pending"):
            # Sin cita pendiente de pago real o el payment ya no está PENDING:
            # no inventar nada — el LLM consulta y responde con datos reales.
            return None
        if code == "duplicate_reference":
            return {
                "reply": "Esa referencia ya fue registrada anteriormente en otro pago de este negocio. "
                         "Revisa que sea la referencia correcta o contacta al negocio.",
                "tool_calls": trace,
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "empty_response": False,
                "order_completed": False,
                "booking_success": False,
                "reminder_action": None,
            }
        logger.warning("Payment confirm interceptor error: %s", tool_error or result)
        return None

    code = result.get("booking_code") or ""
    method_label = " (" + dict(
        PAGO_MOVIL="Pago Móvil", ZELLE="Zelle", TRANSFERENCIA="transferencia",
        EFECTIVO="efectivo",
    ).get((args.get("payment_method") or "").upper(), "") + ")" if args.get("payment_method") else ""
    purpose = (result.get("payment") or {}).get("purpose")
    is_order = purpose == "order" or (
        not (result.get("appointment_id") or (result.get("payment") or {}).get("appointment_id"))
    )

    if is_order:
        subject = "para tu pedido" + (f" *{code}*" if code else "")
        cierre = "El negocio verificará el comprobante y te avisará por aquí en breve."
    else:
        subject = "tu pago de seña para la cita"
        if code:
            subject = f"tu pago de seña para la cita {code}"
        cierre = "El negocio verificará el comprobante y te confirmará la cita por aquí en breve."

    reply = (
        "¡Perfecto! ✅ Registramos la referencia " + reference
        + method_label + " " + subject + ". "
        + cierre + " ¿Necesitas algo más?"
    )
    try:
        await _notify_adapter_owner(
            tenant_id,
            "payment_reported",
            {
                "reference_code": code,
                "customer_name": None,
                "customer_phone": customer_phone,
                "reference": reference,
                "payment_method": (args.get("payment_method") or "").upper() or None,
                "purpose": purpose,
                "is_order": is_order,
            },
            http_client,
        )
    except Exception:
        pass
    return _response(reply, False)


# ---------------------------------------------------------------------------
# Shortcut determinista de selección de PRODUCTOS por opción (e-commerce)
# ---------------------------------------------------------------------------
def _line_total(price: Any, quantity: Any) -> float:
    """Subtotal de una línea del carrito (price * quantity)."""
    try:
        return round(float(price or 0) * _as_int(quantity, 0), 2)
    except (TypeError, ValueError):
        return 0.0


def _stem_word(w: str) -> str:
    """Normaliza plural simple para comparar nombres ('combos' -> 'combo')."""
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _has_token_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False

    return any(haystack[i:i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def _direct_cart_reply(cart: dict | None, conversation_id: str | None = None) -> dict:
    """Respuesta canonica del atajo de carrito (resumen + pregunta de cierre)."""
    items = (cart or {}).get("items") or []
    lines = "\n".join(
        f"• {it.get('name')} × {it.get('quantity')} — $"
        f"{_line_total(it.get('price'), it.get('quantity')):.2f}"
        for it in items
    )
    total = cart_total(cart)
    return {
        "reply": (
            f"¡Listo! Agregué a tu carrito:\n{lines}\n\n"
            f"Total: ${total:.2f}.\n"
            f"¿Deseas agregar algo más o procedemos a procesar el pedido?"
        ),
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": False,
        "booking_success": False,
        "reminder_action": None,
    }


async def _try_direct_cart_selection(
    message: str,
    tenant_id: str,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Ejecuta add_to_cart DIRECTAMENTE (sin LLM) cuando el cliente selecciona
    productos tras ver el catálogo:
      - por NÚMERO de opción ("opción 1", "3 de la opción 5",
        "quiero el 1 y el 2"),
      - "ambos"/"todos"/"todo" (todos los ítems listados),
      - por CONFIRMACIÓN + NOMBRE o nombre parcial del producto
        ("sí, un ventilador y un colchón", "quiero 2 filtros"),
      - con cantidades explícitas ("3 de la opción 1, 1 de la opción 3").

    El mapeo índice/nombre → product_id/price se hace contra el catálogo REAL
    cacheado de la conversación (resultado del último search_catalog), NO lo
    adivina el LLM. Así "opción N"/"ventilador" SIEMPRE apuntan al producto
    listado. El cliente NUNCA recibe un saludo ni un re-listado del catálogo en
    este flujo: la respuesta es el resumen del carrito + pregunta de cierre.

    Devuelve None si no aplica (no hay selección clara, no hay catálogo
    cacheado o algún índice está fuera de rango: el LLM procesa); en otro caso
    devuelve la respuesta final completa (igual que process())."""
    # Última lista mostrada (combos+productos en el orden que vio el cliente).
    catalog = get_catalog_display(conversation_id) or get_catalog_products(conversation_id)
    if not catalog:
        logger.info(
            "Direct cart selection: no catalog cached for conv=%s -> LLM",
            conversation_id,
        )
        return None

    # COMBOS: el nombre de un combo NO debe mapear al producto base
    # ("combo motos 4t" -> el aceite suelto de $10 en vez del combo de $17).
    # Si el mensaje ya identifica el filtro (por SKU o nombre), se agrega
    # directo; si no, que el LLM pregunte el modelo y llame add_to_cart.
    _norm_msg = _strip_accent(message).lower()
    _msg_stems = [_stem_word(t) for t in re.findall(r"[a-zá-úñ0-9]+", _norm_msg)]
    _best_combo = None
    _best_match_len = 0
    _ambiguous = False
    for _combo in get_catalog_combos(conversation_id):
        _name = _strip_accent(str(_combo.get("name") or "")).lower().strip()
        _name_stems = [_stem_word(t) for t in re.findall(r"[a-zá-úñ0-9]+", _name)]
        # Coincidencia PARCIAL: el cliente dice 'el combo motos', no el nombre
        # completo. Se busca el prefijo mas largo del nombre (2-3 tokens).
        _matched = 0
        for _k in (3, 2):
            if _k <= len(_name_stems) and _has_token_sequence(_msg_stems, _name_stems[:_k]):
                _matched = _k
                break
        if not _matched:
            continue
        if _matched < _best_match_len:
            continue
        if _matched == _best_match_len and _best_combo is not None:
            _ambiguous = True
            continue
        _best_match_len = _matched
        _best_combo = _combo
        _ambiguous = False
        continue

    # Si hubo empate (dos combos con el mismo prefijo), que el LLM aclare.
    if _ambiguous:
        return None

    _combo = _best_combo
    for _combo in ([_combo] if _combo else []):
        _filtros = _combo.get("compatible_filters") or []
        _chosen = None
        for _f in _filtros:
            _sku = _strip_accent(str(_f.get("sku") or "")).lower()
            _fnorm = _strip_accent(str(_f.get("name") or "")).lower()
            if (_sku and len(_sku) >= 4 and _sku in _norm_msg) or (_fnorm and _fnorm in _norm_msg):
                _chosen = _f
                break

        if _filtros and not _chosen:
            logger.info("Direct cart selection: combo con filtros '%s' -> LLM", _combo.get("name"))
            return None

        _m = re.search(r"(\d{1,2})\s*combos?", _norm_msg)
        _qty = int(_m.group(1)) if _m else 1
        _base_qty = _as_int(_combo.get("base_quantity"), 1)

        _components = [{"product_id": _combo.get("base_product_id"), "quantity": _base_qty * _qty}]
        if _chosen:
            _components.append({"product_id": _chosen.get("product_id"), "quantity": _qty})

        if _cart_has_other_kind(conversation_id, "combo"):
            clear_cart_cache(conversation_id)
            logger.info("Combo matcher: carrito con otro kind -> vaciado antes de agregar")
        _cart = add_to_cart_cache(conversation_id, tenant_id, {
            "kind": "combo",
            "combo_id": _combo.get("combo_id"),
            "selected_filter_product_id": _chosen.get("product_id") if _chosen else None,
            "product_id": None,
            "product_name": _combo.get("name") + (
                " (" + (_chosen.get("sku") or _chosen.get("name")) + ")" if _chosen else ""
            ),
            "quantity": _qty,
            "price": combo_unit_price(_combo, _qty),
            "notes": "",
            "components": _components,
        }) or {"items": []}
        logger.info(
            "Direct cart selection: combo '%s' x%s filtro=%s",
            _combo.get("name"), _qty, _chosen.get("sku") if _chosen else None,
        )
        return _direct_cart_reply(_cart, conversation_id)

    resolved = _resolve_cart_selection(message, catalog)
    if not resolved:
        return None

    cart = get_cart_cache(conversation_id)

    def _response(reply: str, trace: list[dict]) -> dict:
        return {
            "reply": reply,
            "tool_calls": trace,
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    trace: list[dict] = []
    for qty, product in resolved:
        # COMBO: se agrega directo. Auto-selección del primer filtro compatible
        # (misma política que add_to_cart en tools.py, fix 4a6d48c): sin filtro
        # especificado la tool toma filtros[0]. El 'return None' anterior
        # devolvía al LLM cuando el combo tenía varios filtros, y el modelo
        # saludaba en vez de agregar (bug en vivo 08-dic: lista de combos ->
        # '1' -> saludo del asesor).
        if product.get("kind") == "combo" or product.get("combo_id"):
            _filters = product.get("filters") or []
            _fid = _filters[0].get("product_id") if _filters else None
            logger.info(
                "Direct cart selection: add_to_cart combo_id=%s filtro=%s qty=%d",
                product.get("combo_id"), _fid, qty,
            )
            tool_result = await execute_tool(
                "add_to_cart",
                {
                    "combo_id": product.get("combo_id"),
                    "selected_filter_product_id": _fid,
                    "quantity": qty,
                },
                tenant_id,
                http_client,
                conversation_id=conversation_id,
            )
            if tool_result.get("error") or not (isinstance(tool_result.get("result") or {}, dict) and (tool_result.get("result") or {}).get("cart")):
                logger.warning("Direct cart selection: add_to_cart combo fallo -> LLM")
                return None
            continue

        product_id = str(product.get("id") or product.get("product_id") or "").strip()
        product_name = str(product.get("name") or product.get("product_name") or "Producto")
        try:
            price = float(product.get("price") or 0)
        except (TypeError, ValueError):
            price = 0.0
        if not product_id or price <= 0:
            logger.warning(
                "Direct cart selection: producto %s malformado -> LLM",
                product_name,
            )
            return None

        logger.info(
            "Direct cart selection: add_to_cart product_id=%s qty=%d price=%s",
            product_id, qty, price,
        )
        tool_result = await execute_tool(
            "add_to_cart",
            {
                "product_id": product_id,
                "product_name": product_name,
                "quantity": qty,
                "price": price,
            },
            tenant_id,
            http_client,
            conversation_id=conversation_id,
        )
        real_result = tool_result.get("result") or {}
        trace.append({
            "tool": "add_to_cart",
            "arguments": {
                "product_id": product_id,
                "product_name": product_name,
                "quantity": qty,
                "price": price,
            },
            "result": real_result,
            "duration_ms": tool_result.get("duration_ms", 0),
        })
        cart = get_cart_cache(conversation_id) or cart
        if tool_result.get("error") or not (isinstance(real_result, dict) and real_result.get("cart")):
            logger.warning(
                "Direct cart selection: add_to_cart falló (%s) -> LLM",
                tool_result.get("error") or (real_result or {}).get("error"),
            )
            return None

    items = (cart or {}).get("items") or []
    lines = "\n".join(
        f"• {it.get('name')} × {it.get('quantity')} — $"
        f"{_line_total(it.get('price'), it.get('quantity')):.2f}"
        for it in items
    )
    total = cart_total(cart)
    reply = (
        f"¡Listo! Agregué a tu carrito:\n{lines}\n\n"
        f"Total: ${total:.2f}.\n"
        f"¿Deseas agregar algo más o procedemos a procesar el pedido?"
    )
    return _response(reply, trace)


# ---------------------------------------------------------------------------
# Interceptor determinista: consulta de carrito (sin intención de compra)
# ---------------------------------------------------------------------------

_CART_QUERY_RE = re.compile(
    r"\b(?:mi\s+carrito|carrito\s+que\s+tiene|qué\s+hay\s+en\s+mi\s+carrito|ver\s+carrito|"
    r"contenido\s+del\s+carrito|qué\s+agregué|qué\s+compré|qué\s+pedí|qué\s+hay\s+en\s+el\s+carrito)\b",
    re.IGNORECASE,
)

_CART_QUERY_STOP_WORDS = {
    "agregar", "comprar", "quiero", "dame", "necesito", "busco", "venden",
    "vende", "tienen", "tiene", "producto", "productos", "catálogo", "catàlog",
    "confirmar", "proceder", "finalizar", "pagar", "checkout", "listo",
}


def _is_cart_query(message: str) -> bool:
    """True si el mensaje pregunta por el carrito SIN intención de compra nueva."""
    t = message.lower().strip()
    if not _CART_QUERY_RE.search(t):
        return False
    # Si hay verbos de compra o checkout, no es una consulta simple de carrito
    tokens = set(re.split(r"[^a-z0-9áéíóúñü]+", _strip_accent(t)))
    return not bool(tokens & _CART_QUERY_STOP_WORDS)


async def _try_cart_query(
    conversation_id: str | None,
    message: str,
) -> dict | None:
    """Responde directamente con el carrito actual (con total) cuando el cliente
    pregunta por él, sin pasar por el LLM. Evita que el modelo se olvide del
    total o de los ítems."""
    if not conversation_id:
        return None
    cart = get_cart_cache(conversation_id)
    items = (cart or {}).get("items") or []
    if not items:
        return None
    if not _is_cart_query(message):
        return None
    total = cart_total(cart)
    reply = (
        f"🛒 Tu carrito contiene:\n{_cart_lines(cart)}\n\n"
        f"¿Deseas agregar algo más o procedemos a procesar el pedido?"
    )
    return {
        "reply": reply,
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": False,
        "booking_success": False,
        "reminder_action": None,
    }


# ---------------------------------------------------------------------------
# Guards anti-alucinación (genéricos del formato de respuesta del modelo)
# ---------------------------------------------------------------------------
def _looks_like_tool_call_text(text: str) -> bool:
    """True si el modelo filtró notación interna de tool_call como texto
    (p.ej. "tool_call function search_catalog() {}", un bloque de código
    markdown con esa notación, o una llamada desnuda tipo
    "search_catalog(query_text: "...")"). Es una alucinación de formato, no un
    mensaje para el cliente."""
    t = (text or "").strip().lower()
    if not t:
        return False
    t = re.sub(r"`+", "", t).strip()
    if not t:
        return False
    if "tool_call" in t:
        return True
    if re.search(r"function\s+\w+\s*\(", t):
        return True
    tool_names = _known_tool_names()
    return bool(re.search(rf"\b({'|'.join(tool_names)})\s*\(", t))


def _known_tool_names() -> list[str]:
    """Nombres de las function calls del agente (extraídos del TOOLS_SCHEMA)."""
    names: list[str] = []
    for group in TOOLS_SCHEMA:
        for fn in group.get("function_declarations", []):
            name = str(fn.get("name") or "").strip()
            if name:
                names.append(name)
    return names


# Leak de INSTRUCCIONES INTERNAS en el texto final. No es una tool_call (el
# modelo no la ejecuta): el modelo PARAFRASEA la regla del system prompt y se la
# manda al cliente. Bug real 15-nov: tras un guard correctivo el cliente recibió
# "Solo confirmaré o daremos por procesado/creado un pedido una vez que
# checkout_order se ejecute con éxito (done:true)". Son detalles de
# implementación (nombres de tools, flags) que jamás deben ver la luz.
_INTERNAL_LEAK_RE = re.compile(
    r"\b(?:done\s*:\s*true|tool_calls?\b|function\s+call\b|"
    r"system\s+prompt\b|prompt\s+base\b|tools?\s+schema\b|"
    r"check_availability|checkout_order|create_appointment|add_to_cart|"
    r"search_catalog|modify_order|cancel_order|reschedule_or_cancel_appointment|"
    r"get_customer_appointments|get_services_and_staff)\b",
    re.IGNORECASE,
)


def _leaks_internal_instructions(text: str) -> bool:
    """True si el reply del cliente menciona herramientas/flags internos."""
    return bool(_INTERNAL_LEAK_RE.search(text or ""))


# ---------------------------------------------------------------------------
# Hard Guard anti-LEAK de identificadores internos (UUIDs)
# ---------------------------------------------------------------------------
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_UUID_WITH_LABEL_RE = re.compile(
    r"\b(?:id|identificador|referencia|codigo|código|no\.?)\s*[:·=\-]?\s*"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)


def _has_uuid_leak(text: str | None) -> bool:
    """True si el texto del modelo contiene un UUID interno (fuga de
    identificadores que NUNCA debe llegar al cliente)."""
    return bool(_UUID_RE.search(text or ""))


def _redact_uuids(text: str | None) -> str:
    """Barrera infalible: elimina cualquier UUID del texto, junto con la
    etiqueta a la que iba pegada (p.ej. "ID: 44444444-..." → "")."""
    t = _UUID_WITH_LABEL_RE.sub("", text or "")
    t = _UUID_RE.sub("", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _missing_required_args(tool_name: str, tool_args: dict) -> list[str]:
    """Devuelve la lista de argumentos OBLIGATORIOS del schema que faltan en el
    tool call. Si está vacía, el call es válido y puede ejecutarse."""
    for group in TOOLS_SCHEMA:
        for fn in group.get("function_declarations", []):
            if fn.get("name") == tool_name:
                required = fn.get("parameters", {}).get("required", [])
                return [k for k in required if not (tool_args or {}).get(k)]
    return []


# ---------------------------------------------------------------------------
# Guard del carrito (productos/precios reales de search_catalog)
# ---------------------------------------------------------------------------
def _dedupe_duplicate_add_to_cart(valid_calls: list[dict]) -> list[dict]:
    """Colapsa add_to_cart duplicados del MISMO producto dentro del mismo batch.

    El LLM re-emite a veces el mismo add_to_cart dos veces en un turno (p.ej.
    aceite qty=3 y luego aceite qty=1 por eco), y el merge del carrito acumula
    3+1=4 → el checkout cobra 100 en vez de 78. Se conserva la llamada con la
    mayor cantidad; las demás se descartan con warning."""
    seen: dict[tuple, int] = {}
    deduped: list[dict] = []
    for tc in valid_calls:
        if tc.get("name") != "add_to_cart":
            deduped.append(tc)
            continue
        args = tc.get("arguments") or {}
        product_id = str(args.get("product_id") or "").strip()
        notes = str(args.get("notes") or "").strip()
        try:
            qty = int(args.get("quantity") or 0)
        except (TypeError, ValueError):
            qty = 0
        key = (product_id, notes)
        idx = seen.get(key)
        if idx is None:
            seen[key] = len(deduped)
            deduped.append(tc)
            continue
        existing = deduped[idx]
        existing_args = existing.get("arguments") or {}
        try:
            existing_qty = int(existing_args.get("quantity") or 0)
        except (TypeError, ValueError):
            existing_qty = 0
        if qty > existing_qty:
            logger.warning(
                "Add_to_cart duplicado del mismo producto: qty=%s reemplaza a qty=%s (args=%r). "
                "El merge acumularía unidades fantasma; se conserva la mayor.",
                qty, existing_qty, args,
            )
            deduped[idx] = tc
        else:
            logger.warning(
                "Add_to_cart duplicado del mismo producto descartado (qty=%s <= %s): args=%r",
                qty, existing_qty, args,
            )
    return deduped


def _product_kind_mismatch(args: dict[str, Any], message: str | None) -> bool:
    """Evita agregar ACEITE cuando el cliente pidio FILTRO (y viceversa).
    Caso real: tras asesorar por viscosidad, un 'filtro de aceite' del cliente
    terminaba agregando 4 litros de aceite."""
    text = _strip_accent(message or "").lower()
    if not text:
        return False

    _wants_filter = bool(re.search(r"\bfiltros?\b", text)) and not re.search(r"\baceites?\b", text)
    _wants_oil = bool(re.search(r"\baceites?\b", text)) and not re.search(r"\bfiltros?\b", text)
    if not (_wants_filter or _wants_oil):
        return False

    name = _strip_accent(str(args.get("product_name") or "")).lower()
    is_oil = "aceite" in name
    is_filter = "filtro" in name

    if _wants_filter and is_oil and not is_filter:
        return True
    if _wants_oil and is_filter and not is_oil:
        return True
    return False


def _add_to_cart_args_valid(conversation_id: str | None, args: dict[str, Any]) -> bool:
    """True si un add_to_cart usa un product_id y un price que provienen de los
    resultados REALES de search_catalog en esta conversación.

    El LLM NO puede agregar al carrito un producto o precio inventado: si el
    product_id no está en el catálogo conocido (o el price no coincide con el
    devuelto), el tool call se rechaza y se fuerza una iteración que obliga a
    buscar primero con search_catalog."""
    if not conversation_id:
        return False

    # Combo: se valida contra los combos conocidos (precio fijo + filtro
    # compatible). No lleva product_id.
    combo_id = str(args.get("combo_id") or "").strip()
    if combo_id:
        combo = find_catalog_combo(conversation_id, combo_id)
        if not combo:
            return False
        try:
            if abs(float(args.get("price")) - float(combo.get("price") or 0)) >= 0.005:
                return False
        except (TypeError, ValueError):
            return False
        filtros = combo.get("compatible_filters") or []
        # Combo sin filtros (pack de aceite): no requiere filtro.
        if not filtros:
            return True
        filter_id = str(args.get("selected_filter_product_id") or "").strip()
        if not filter_id:
            return False
        return any(str(f.get("product_id")) == filter_id for f in filtros)

    product_id = str(args.get("product_id") or "").strip()
    if not product_id:
        return False
    price = args.get("price")
    if price is None:
        return False

    known = get_catalog_products(conversation_id)
    if not known:
        return False

    try:
        price_f = float(price)
    except (TypeError, ValueError):
        return False

    for p in known:
        p_id = str(p.get("id") or p.get("product_id") or "").strip()
        if p_id == product_id:
            try:
                return abs(price_f - float(p.get("price") or 0)) < 0.005
            except (TypeError, ValueError):
                return False
    return False


# ---------------------------------------------------------------------------
# Slot Guard (horarios reales de check_availability)
# ---------------------------------------------------------------------------
def _slot_guard_rejects(conversation_id: str | None, tool_name: str, args: dict) -> bool:
    """True si un tool call de agenda usa un horario que NO devolvió
    check_availability de verdad (el LLM inventó la hora)."""
    if not conversation_id:
        return False  # sin conversación no hay guard de slots
    if tool_name == "create_appointment":
        return not _datetime_start_matches_stored_slots(
            conversation_id,
            args.get("service_id"),
            args.get("staff_id"),
            args.get("datetime_start"),
        )
    if tool_name == "reschedule_or_cancel_appointment":
        action = str(args.get("action") or "").upper()
        if action == "RESCHEDULE":
            return not _datetime_start_matches_stored_slots(
                conversation_id,
                None,
                args.get("new_staff_id"),
                args.get("new_datetime_start"),
            )
    return False


def _stored_slots_injection(conversation_id: str | None) -> str:
    """Formatea los huecos REALES cacheados para inyectarlos al LLM en la
    iteración correctiva del Slot Guard."""
    entry = get_stored_slots(conversation_id)
    if not entry or not entry.get("slots"):
        return ""
    lines = []
    for slot in entry["slots"]:
        staff = str(slot.get("staff_name") or slot.get("staff_id") or "?")
        lines.append(f"- {slot.get('start_time')} (staff: {staff})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guard de CONTINUIDAD DE SERVICIO: si ya se consultó disponibilidad en esta
# conversación (hay un service_id cacheado por check_availability) y el LLM
# intenta re-consultarla para OTRO servicio SIN que el cliente lo haya pedido
# explícitamente, se fuerza el service_id/staff_id en curso. Evita el bug real:
# tras un conflicto de slot (el horario acaba de ocuparse), el usuario pide
# "qué horarios te quedan" y el modelo pasaba de "Reparación de Frenos" a
# "Cambio de Aceite" por error, perdiendo el contexto de la reserva.
# ---------------------------------------------------------------------------
_SERVICE_CHANGE_INTENT_RE = re.compile(
    r"(?P<change>quier\w*\s+(?:ver\s+)?(?:el|la|otr[oa]|[a-záéíóúñ ]*?)\s+servic\w+|"
    r"otr[oa]\s+servic\w+|cambi\w*\s+(?:de\s+)?(?:el\s+|la\s+|mi\s+)?servic\w+|"
    r"ten[ée]s?\s+otr[oa]|tienes\s+otr[oa]|qu[eé]\s+otr[oa]|"
    r"me\s+cambi\w*(?:\s+a)?|pasemos\s+a|vamos\s+a\s+cambi\w*)",
    re.IGNORECASE,
)


def _strip_accent(text: str) -> str:
    """Normaliza vocales con tilde a su forma simple (para cotejar nombres de
    servicios con acentos: 'última', 'aceite'...)."""
    return (
        (text or "")
        .replace("á", "a").replace("é", "e").replace("í", "i")
        .replace("ó", "o").replace("ú", "u").replace("ñ", "n")
        .replace("Á", "A").replace("É", "E").replace("Í", "I")
        .replace("Ó", "O").replace("Ú", "U").replace("Ñ", "N")
    )


def _explicit_service_change_request(
    message: str | None,
    conversation_id: str = None,
    recent_user_messages: list[str] | None = None,
) -> bool:
    """True si el mensaje del CLIENTE pide explícitamente OTRO servicio (no el
    que está en curso). Señales:
      1. Frases de cambio explícito de servicio ('quiero ver el otro servicio',
         'cambiar de servicio', 'tienes otro', ...).
      2. El mensaje menciona por NOMBRE un servicio distinto del cacheado
         (cotejado contra get_services_and_staff real).
    Si el mensaje solo pide ver horarios/disponibilidad ('qué horarios te
    quedan', 'hay disponibilidad') NO es un cambio de servicio.

    `recent_user_messages`: últimos ~3 turnos USER recientes de la misma
    conversación. Se evalúan junto al mensaje actual para cubrir el caso donde
    el cliente cambió de servicio explícitamente en un turno previo ("deseo una
    limpieza dental") y el turno actual solo aporta la fecha ("para hoy en la
    tarde") — el LLM consulta el servicio NUEVO y el guard NO debe forzarlo de
    vuelta al servicio stale."""
    candidates: list[str] = []
    if recent_user_messages:
        candidates.extend(recent_user_messages)
    candidates.append(message or "")

    for raw in candidates:
        text = (raw or "").strip()
        if not text:
            continue
        if _SERVICE_CHANGE_INTENT_RE.search(text):
            return True
        # Cotejar por nombre contra los servicios reales conocidos
        stored = get_stored_slots(conversation_id) if conversation_id else None
        current_sid = (stored or {}).get("service_id")
        norm = _strip_accent(text).lower()
        for svc in get_cached_services(conversation_id):
            name = _strip_accent(str(svc.get("name") or "")).lower()
            if not name or len(name) < 3:
                continue
            if name in norm and str(svc.get("id")) != str(current_sid):
                return True
    return False


# El cliente pide MOVER una cita existente a otra fecha/hora/profesional.
_RESCHEDULE_INTENT_RE = re.compile(
    r"\b(?:reagend\w*|reprogram\w*|cambi[ae]?r?\s+(?:la|mi|el|de)\s+(?:cita|turno|fecha|hora)|"
    r"mover\s+(?:la|mi|el)\s+(?:cita|turno)|nueva\s+fecha\s+para\s+(?:mi|la)\s+cita|"
    r"otro\s+medico|otro\s+profesional|otro\s+doctor|otra\s+doctora)\b",
    re.IGNORECASE,
)

# El cliente quiere una cita NUEVA (no mover la existente): rompe el estado de
# reagendamiento para que create_appointment vuelva a ser válido.
_NUEVA_CITA_RE = re.compile(
    r"\b(?:cita|turno)\s+nueva\b|\bagendar\s+(?:una|otra)\s+(?:cita|turno)\b|"
    r"\bdejar\s+(?:la|mi)\s+cita\s+como\s+est[aá]\b",
    re.IGNORECASE,
)


async def _remember_reschedule_target(
    message: str | None,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> None:
    """Fija el OBJETIVO de un reagendamiento en curso (global, no por tenant).

    Si el cliente pide mover una cita y se puede resolver cuál es (porque trae el
    código de 6 dígitos o porque el cliente tiene UNA sola cita futura), se guarda
    en `_RESCHEDULE_CACHE`. El guard del loop lo usa para impedir que el modelo
    cuele un `create_appointment` y duplique la cita.

    Es lo que falló en vivo: el cliente pidió reagendar, el modelo mostró los
    horarios del otro profesional y al elegir el número llamó create_appointment
    → cita NUEVA (876233) con la original (102950) intacta.

    No resuelve nada cuando la cita es ambigua (varias futuras sin código): ahí
    el modelo pregunta y el guard no aplica."""
    if not conversation_id or not message:
        return
    # El cliente pidió una cita NUEVA: el reagendamiento dejó de aplicar.
    if _NUEVA_CITA_RE.search(message):
        clear_reschedule_target(conversation_id)
        return
    if get_reschedule_target(conversation_id):
        return
    if not _RESCHEDULE_INTENT_RE.search(message):
        return

    code_match = _APPOINTMENT_CODE_RE.search(message)
    try:
        res = await execute_tool(
            "get_customer_appointments",
            {"future_only": True, "status": "CONFIRMED,PENDING_PAYMENT"},
            tenant_id, http_client, customer_phone, customer_id, conversation_id,
            tenant_tz="UTC",
        )
    except Exception:
        logger.warning("Reschedule target: falló get_customer_appointments", exc_info=True)
        return

    result = res.get("result") or {}
    if not isinstance(result, dict):
        return
    appointments = result.get("appointments") or []

    chosen = None
    if code_match:
        wanted = next((g for g in code_match.groups() if g), None)
        chosen = next(
            (a for a in appointments if str(a.get("booking_code") or "") == wanted),
            None,
        )
    elif len(appointments) == 1:
        chosen = appointments[0]

    if not chosen or not chosen.get("id"):
        return

    store_reschedule_target(
        conversation_id,
        appointment_id=str(chosen["id"]),
        service_id=chosen.get("service_id"),
        staff_id=chosen.get("staff_id"),
        booking_code=chosen.get("booking_code"),
    )
    logger.info(
        "RESCHEDULE-TARGET conv=%s code=%s service=%s staff=%s",
        conversation_id, chosen.get("booking_code"),
        chosen.get("service_id"), chosen.get("staff_id"),
    )


def _message_names_service(text: str | None, conversation_id: str | None) -> bool:
    """True si el mensaje menciona por NOMBRE alguno de los servicios reales del
    tenant (cotejado contra `_SERVICES_CACHE`, la lista que devolvió
    get_services_and_staff)."""
    norm = _strip_accent(text or "").lower().strip()
    if len(norm) < 3:
        return False
    for svc in get_cached_services(conversation_id):
        name = _strip_accent(str(svc.get("name") or "")).lower().strip()
        if len(name) >= 3 and name in norm:
            return True
    return False


# El cliente pregunta por CUPOS/HORARIOS sin decir de qué servicio.
# `dispon\w*` (no `disponibilidad`) porque los clientes escriben variantes con
# error de tipeo: el caso real fue "tienes disponobilidad" (sin la i).
_AVAILABILITY_ASK_RE = re.compile(
    r"\b(?:horari[oa]s?|dispon\w*|cupos?|turnos?)\b",
    re.IGNORECASE,
)


def _availability_needs_service_choice(message: str | None, conversation_id: str | None) -> bool:
    """True si el cliente pide horarios SIN nombrar el servicio y NO hay una lista
    de horarios recién mostrada en la conversación.

    Bug real (15-nov): tras CERRAR un reagendamiento de "Limpieza Dental", el
    cliente preguntó "perdon para el 18 a las 10 am tienes disponibilidad" y el
    modelo respondió "no disponemos a las 10:00 AM para Limpieza Dental" — un
    servicio que el cliente no mencionó en ese turno, arrastrado del historial.
    `check_availability` exige service_id, así que sin esta regla el modelo
    elige uno por su cuenta.

    Si HAY slots cacheados (el asistente acaba de mostrar una lista), el mensaje
    responde a ESA lista y la continuidad de servicio es correcta: no aplica."""
    text = (message or "").strip()
    if not text or not _AVAILABILITY_ASK_RE.search(text):
        return False
    if get_stored_slots(conversation_id):
        return False
    return not _message_names_service(text, conversation_id)


def _enforce_service_continuity(
    conversation_id: str | None,
    args: dict[str, Any],
    message: str | None,
    reminder_pending: bool = False,
    recent_user_messages: list[str] | None = None,
) -> dict[str, Any]:
    """Corrige una llamada a check_availability para que re-consulte el MISMO
    servicio que el cliente tenía en curso (service_id/staff_id del cache de
    slots), salvo que el cliente pida explícitamente otro servicio (mensaje
    actual o turnos USER recientes de la conversación).

    Devuelve los args posiblemente reescritos. No aplica (deja args intactos)
    si: no hay conversación, es flujo de recordatorio, no hay servicio cacheado,
    o el cliente pidió explícitamente otro servicio."""
    if not conversation_id or reminder_pending:
        return args
    stored = get_stored_slots(conversation_id)
    if not stored or not stored.get("service_id"):
        return args
    current_sid = str(stored["service_id"])
    new_sid = str(args.get("service_id") or "").strip()
    if not new_sid or new_sid == current_sid:
        return args
    if _explicit_service_change_request(message, conversation_id, recent_user_messages):
        return args
    logger.warning(
        "SERVICE-GUARD: check_availability intentó cambiar de servicio "
        "%s → %s. Forzando servicio en curso. args=%r",
        current_sid, new_sid, args,
    )
    corrected = dict(args)
    corrected["service_id"] = current_sid
    if stored.get("staff_id"):
        corrected["staff_id"] = stored["staff_id"]
    return corrected


# ---------------------------------------------------------------------------
# Confirmation Guard: el modelo NO puede decir que confirmó algo sin que la
# tool correspondiente haya terminado con éxito (done:true) con un id real.
# ---------------------------------------------------------------------------
_CLAIMS_CONFIRMATION = (
    "quedó agendad", "cita confirmad", "cita cread", "cita registrad",
    "cita reservad", "he agendado", "agende su cita", "confirmamos tu cita",
    "te esperamos", "tu cita quedo", "cita agendada", "confirmada la cita",
    "cita código", "cita numero", "su cita para el",
    # Hard Guard de rol-playing: el modelo "programa" la cita sin ejecutar la
    # tool (leak real en E2E con qwen: "Se ha programado tu cita").
    "cita programad", "se ha programado", "he programado", "quedó programada",
    "se programo tu cita", "quedo programada", "te programo", "programo tu cita",
    # Modelo afirma que "lista" la cita al cliente como si estuviera creada.
    "lista tu cita",
)
_CLAIMS_ORDER = (
    "pedido confirmad", "pedido fue confirmad", "pedido está confirmad",
    "pedido cread", "pedido fue cread", "pedido está cread", "pedido ya está cread",
    "pedido procesad", "pedido fue procesad", "pedido está procesad",
    "orden cread", "orden confirmad", "orden procesad",
    "pedido aprobad", "carrito confirmado",
    "pedido listo", "pedido está listo", "pedido ya está listo",
    "orden lista", "orden está lista",
)


def _claims_success_without_tool(text: str, business_model: str) -> bool:
    """True si el reply del modelo afirma haber agendado/confirmado algo sin que
    (hasta el momento) haya ejecutado la tool con éxito. No aplica si la
    afirmación viene en forma de pregunta (defensivo)."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if "?" in t or "\u00bf" in t:
        return False

    if business_model == "services":
        phrases = _CLAIMS_CONFIRMATION
    elif business_model == "retail":
        phrases = _CLAIMS_ORDER
    else:
        phrases = _CLAIMS_CONFIRMATION + _CLAIMS_ORDER
    return any(p in t for p in phrases)


def _tool_done_success(result: dict) -> bool:
    cr = result.get("result") or {}
    return isinstance(cr, dict) and cr.get("done") is True


# ---------------------------------------------------------------------------
# Promesa de agendamiento sin validar: el modelo asegura/propone una hora sin
# haber consultado check_availability ni ejecutado create_appointment
# (leak real E2E 1.5b: "Te programaré una cita ... a las 9:30 AM" con TOOLS: []).
# ---------------------------------------------------------------------------
_DEFINITIVE_BOOKING_VERBS = (
    "te programaré", "programaré", "programare", "te programare",
    "te agendaré", "agendaré", "agendare", "ya te agendé", "ya te agende",
    "te reservaré", "reservaré", "reservare",
    "queda programad", "quedará programad", "quedara programad",
    "te he programado", "te he agendado", "te he reservado",
)
_TIME_CLAIM_RE = re.compile(
    r"\b(?:a\s+(?:las|la)|para\s+(?:las|la)|a\s+partir\s+de\s+las)\s+"
    r"\d{1,2}(?::\d{2})?\s*(?:a\.?\s*m\.?|p\.?\s*m\.?|am|pm|\bhoras?\b|\bhrs?\b)?",
    re.IGNORECASE,
)
# Intención de agendamiento: raíces de verbo/nombre de reservas. La regla de
# "hora concreta sin slots reales" TAMBIÉN exige estas marcas, para no marcar
# un eco inocuo del cliente ("mañana a las 10 am" mientras el modelo enumera
# técnicos/slots) como si fuera una promesa de cita inventada.
_BOOKING_INTENT_RE = re.compile(
    r"\b(?:agend\w*|reserv\w*|program\w*|confirm\w*|cita\w*|turno\w*)\b",
    re.IGNORECASE,
)


def _booking_has_real_slots(conversation_id: str | None) -> bool:
    entry = get_stored_slots(conversation_id)
    return bool(entry and entry.get("slots"))


def _promises_unvalidated_booking(
    text: str | None,
    business_model: str,
    conversation_id: str | None,
) -> bool:
    """True si el reply afirma (en definitivo) una cita/hora que NO está
    respaldada por ninguna tool exitosa:
      - verbo definitivo de agendamiento (programaré/agendaré/reservaré...)
        → cuenta AUNQUE la frase termine en '?' (leak real: promete y luego
        pregunta "¿confirmas?");
      - o bien una hora concreta ('a las 10 am') sin haber consultado
        check_availability en esta conversación (los horarios mostrados
        deben salir SIEMPRE de slots reales)."""
    if business_model == "retail":
        return False
    t = (text or "").strip().lower()
    if not t:
        return False
    if any(v in t for v in _DEFINITIVE_BOOKING_VERBS):
        return True
    if "?" in t or "\u00bf" in t:
        return False
    # Hora concreta sin tool: solo si además hay intención de agendamiento
    # (evita marcar un eco del cliente que enumera opciones sin prometer).
    if not _TIME_CLAIM_RE.search(t) or not _BOOKING_INTENT_RE.search(t):
        return False
    return not _booking_has_real_slots(conversation_id)


# ---------------------------------------------------------------------------
# Listado legítimo de servicios: un listado numerado del catálogo (respuesta a
# 'qué servicios tienen', 'qué ofrecen') NO es una afirmación ni una promesa de
# cita. El CONFIRMATION-GUARD no debe matarlo por cierres suaves como 'Puede
# agendar a las 2 pm con el Dr. Pérez.' o 'Su cita quedará registrada al elegir
# servicio.' (falso positivo real: mataba la respuesta correcta a 'que servicios
# tienen' y el modelo pivotaba a check_availability → "no hay horarios").
# ---------------------------------------------------------------------------
_DONE_CLAIMS_HARD = (
    "quedó agendad", "quedó confirmad", "quedó cread", "quedó registrad",
    "quedó reservad", "quedó programad", "quedo agendada", "quedo confirmada",
    "se ha agendado", "se ha programado", "se ha confirmado", "se ha creado",
    "he agendado", "he programado", "he reservado", "confirmada la cita",
    "cita confirmada", "cita cread", "cita registrad", "cita agendada",
    "cita reservada", "se programo tu cita", "programo tu cita", "te programo",
    "ya te agendé", "ya te agende",
    "pedido confirmad", "pedido cread", "pedido procesad", "orden cread",
    "orden confirmad", "orden procesad", "pedido aprobad", "carrito confirmado",
)


def _looks_like_service_listing(text: str | None) -> bool:
    """True si el reply parece un LISTADO numerado de servicios/productos del
    catálogo (respuesta a 'qué servicios tienen' / 'qué ofrecen'): ≥2 ítems
    numerados con duración ("(45 min)") o precio ("$800.00" / "- $ 800")."""
    t = (text or "").strip()
    if not t:
        return False
    items = re.findall(
        # Enumeración de opciones: '1.' / '1)' clásico O keycap '1️⃣' (dígito +
        # VS16 + U+20E3 — el estilo WhatsApp del producto). El contenido sigue
        # exigiendo duración o precio, así que un listado de horas sueltas
        # ('1. 09:00 am') sigue SIN contar como listado de servicios.
        r"(?:^|\n)\s*\d{1,2}(?:\ufe0f\u20e3|\s*[.)])\s*\*{0,2}[^*\n]{2,60}\*{0,2}\s*"
        r"(?:\(\s*\d+\s*(?:min|min\.|minutos?)\s*\)|[-–—]\s*\$|\$\s?\d[\d.,]*)",
        t,
        re.IGNORECASE,
    )
    return len(items) >= 2


def _is_legitimate_service_listing(text: str | None) -> bool:
    """True si el reply es un listado de servicios legítimo (respuesta a
    'qué servicios tienen') sin afirmar éxito en pasado ni prometer un
    agendamiento definitivo. Los cierres suaves dentro del listado ('Puede
    agendar a las 2 pm', 'su cita quedará registrada al elegir servicio') son
    informativos, NO afirmaciones: el CONFIRMATION-GUARD los deja pasar."""
    if not _looks_like_service_listing(text):
        return False
    t = (text or "").strip().lower()
    if any(v in t for v in _DEFINITIVE_BOOKING_VERBS):
        return False  # promesa definitiva dentro del listado → sigue el guard
    if any(p in t for p in _DONE_CLAIMS_HARD):
        return False  # claim de acción completada → sigue el guard
    return True


# ---------------------------------------------------------------------------
# System prompt — dinámico según business_model del tenant
# ---------------------------------------------------------------------------
def _business_model(config: dict) -> str:
    bm = str((config.get("business_model") or "services")).lower()
    return bm if bm in _VALID_BUSINESS_MODELS else "services"


# ---------------------------------------------------------------------------
# Hard Guards del system prompt: reglas de prioridad absoluta (MAYÚSCULAS)
# ---------------------------------------------------------------------------
def _hard_guard_rules(business_model: str) -> str:
    if business_model == "retail":
        strict = (
            "REGLA DE VERIFICACIÓN ESTRICTA: NUNCA menciones precios, existencias "
            "ni detalles de un producto sin consultar search_catalog primero; todo "
            "lo que muestres debe salir de resultados REALES devueltos por la tool."
        )
        scheduling = (
            "REGLA DE PEDIDOS: NUNCA digas que un pedido está 'confirmado', "
            "'procesado' o 'creado' a menos que hayas llamado checkout_order en "
            "ese mismo turno con done:true. ¡NO INVENTES CONFIRMACIONES!"
        )
    else:
        strict = (
            "REGLA DE DISPONIBILIDAD ESTRICTA: NUNCA aceptes una hora propuesta por "
            "el cliente sin validarla con check_availability. Muestra SOLO los "
            "horarios reales en forma de lista numerada y agenda únicamente cuando "
            "el cliente elija un número de esa lista."
        )
        scheduling = (
            "REGLA DE AGENDAMIENTO: NUNCA digas que una cita está 'confirmada', "
            "'agendada' o 'programada' a menos que hayas llamado create_appointment "
            "en ese mismo turno con done:true y un ID real. ¡NO INVENTES CONFIRMACIONES!"
        )
    return (
        "REGLAS CRÍTICAS (PRIORIDAD ABSOLUTA — jamás las rompas):\n"
        "1. ANTI-LEAK DE IDENTIFICADORES (PROHIBICIÓN ABSOLUTA): JAMÁS muestres un "
        "UUID ni un ID/código interno al usuario. Para dar opciones (personal, "
        "servicios o citas) usa una lista numerada (1., 2., 3.) y mapea "
        "mentalmente cada número al UUID cuando llames la tool. NUNCA escribas "
        "'ID:' seguido de un código.\n"
        "2. " + strict + "\n"
        "3. " + scheduling
    )


_WEEKDAYS_ES = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
_MONTHS_ES = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)


def _temporal_anchor(config: dict) -> str:
    """Inyecta la fecha/hora REAL actual del negocio como ancla temporal única.
    El LLM calcula 'hoy'/'mañana'/'día de la semana' desde ESTA referencia y no
    puede contradecirla ni mezclar fechas pasadas al saludar."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    tz_name = (config.get("tenant_timezone") or "America/Caracas").strip()
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("America/Caracas")
        tz_name = "America/Caracas"
    now = datetime.now(tz)
    fecha = (
        f"{_WEEKDAYS_ES[now.weekday()]}, {now.day} de "
        f"{_MONTHS_ES[now.month - 1]} de {now.year}"
    )
    return (
        "\n\nDATO DE TIEMPO REAL (referencia única — prioridad absoluta):\n"
        f"- Hoy es {fecha} (zona horaria del negocio: {tz_name}).\n"
        "- Calcula 'hoy', 'mañana', 'pasado mañana' y el día de la semana SOLO desde esta "
        "fecha; nunca uses conocimiento interno ni fechas de entrenamiento.\n"
        "- Traduce la fecha pedida ('mañana', 'el sábado', 'el 15') a YYYY-MM-DD y pásala "
        "a check_availability.\n"
        "- Día sin mes ('el 10', 'para el 5'): es el día del MES EN CURSO. Si ya pasó, NO "
        "lo muevas al mes siguiente: di que ya pasó y pide el mes ('¿el 10 de diciembre?').\n"
    )


_GEOLUB_PROMPT_BLOCK = """

## INTELIGENCIA DE MERCADO (GeoLub)
Además de tus funciones normales, puedes consultar datos REALES del mercado de
lubricantes con dos tools:
- search_lubricant_market: locales competidores que venden una marca (con
  abastecimiento, nivel de precios, dirección, teléfono y ventas estimadas).
- get_lubricant_market_analytics: resumen del mercado (participación de
  marcas, precios promedio, top locales por ventas estimadas).
Úsalas SOLO cuando el usuario pregunte por el mercado, la competencia o dónde
conseguir una marca; para pedidos y citas del negocio usa tus tools normales.
Los datos que devuelven son reales: NUNCA inventes locales, marcas ni precios.
Si una tool devuelve error, dilo con naturalidad y ofrece continuar el flujo.
"""


def _build_stable_prompt_core(config: dict) -> str:
    """NÚCLEO ESTABLE del system prompt — la porción CACHEABLE del particionador.

    Contiene SOLO lo que es idéntico entre requests del mismo tenant+modelo:
    identidad, prompt base del modelo de negocio, hard guards y reglas fijas
    (zona horaria, enrutamiento híbrido). NO incluye nada que dependa de:
      - la FECHA (ancla temporal)      → _build_volatile_prompt_tail
      - CONTADORES/URLs (Nivel A/B)     → _build_volatile_prompt_tail
      - el CLIENTE (teléfono/datos)     → _build_volatile_prompt_tail
    Garantiza que el hash del core sea estable entre mensajes de un mismo
    tenant y permita la key derivada sin IDs de caché persistidos."""
    name = config.get("agent_name", "Asistente")
    tone = config.get("tone", "profesional y amable")
    bm = _business_model(config)

    # Sin landing_url → el prompt base NO embebe Nivel A/B (vive en la cola).
    if bm == "retail":
        prompt = _PROMPT_RETAIL(name, tone)
    elif bm == "hybrid":
        prompt = _PROMPT_HYBRID(name, tone)
    else:
        prompt = _PROMPT_SERVICES(name, tone)

    prompt += "\n\n" + _hard_guard_rules(bm)

    if bm != "retail":
        prompt += (
            "\n\nREGLA DE ZONA HORARIA: Cuando la herramienta check_availability "
            "te devuelva los horarios, DEBES usar ÚNICAMENTE el campo "
            "`friendly_local_time` para mostrarle la hora al cliente. JAMÁS uses "
            "el `start_time` crudo."
        )

    if bm == "hybrid":
        prompt += (
            "\n\nREGLA DE ENRUTAMIENTO DE INTENCIÓN (MODELO HÍBRIDO — PRIORIDAD ABSOLUTA):\n"
            "1. PRODUCTOS / REPUESTOS: Si el cliente pregunta por productos físicos, "
            "repuestos, aceites, filtros, piezas, precios o existencias de la tienda, "
            "DEBES usar OBLIGATORIAMENTE la herramienta search_catalog para buscarlos. "
            "NUNCA ofrezcas citas de taller ni des el flujo de agenda ante una consulta "
            "de producto. Si la consulta es el catálogo COMPLETO ('qué venden', 'qué "
            "productos tienen', lista completa), llama search_catalog SIN query_text (o "
            "vacío) para recibir TODOS los productos activos: NUNCA inventes términos "
            "parciales, devolverían solo un subconjunto.\n"
            "2. REPARACIONES / CITAS: Si el cliente pide reparaciones, servicios, o "
            "agendar/reagendar/cancelar una cita, usa SOLO el flujo de citas "
            "(check_availability + create_appointment). NO mezcles la venta de "
            "repuestos dentro del flujo de agenda.\n"
            "3. CONTINUIDAD DE FLUJO (PROHIBICIÓN ABSOLUTA): En cuanto una VENTA esté en "
            "curso (el cliente confirmó un producto, mencionó cantidades/unidades o ya "
            "hay ítems en el carrito), PROHIBIDO cambiar al flujo del taller: NO llames "
            "check_availability, NO muestres horarios ni disponibilidad, NO agendes citas, "
            "aunque el mensaje contenga un número ('3 unidades del filtro' NO es una "
            "selección de horario). Sigue con search_catalog → add_to_cart → "
            "checkout_order hasta cerrar el pedido. Solo vuelves al flujo de agenda si el "
            "cliente lo pide EXPLÍCITAMENTE (agendar/cita/turno) y después de cerrar o "
            "abandonar la compra."
        )

    return prompt


def _build_volatile_prompt_tail(config: dict, customer_phone: str | None = None) -> str:
    """COLA VOLÁTIL del system prompt — NUNCA debe entrar en la caché de prefijo.

    Depende de la fecha/hora actual (ancla temporal), del conteo de productos y
    URL del catálogo (Nivel A/B) y del teléfono del cliente. Cada uno invalida
    la caché (por día, por cruce de umbral, por conversación), así que van
    SIEMPRE al final, después del núcleo estable."""
    bm = _business_model(config)

    tail = ""
    landing_url = config.get("catalog_landing_url")
    if _catalog_large(config) and landing_url and bm in ("retail", "hybrid"):
        tail += _catalog_large_section(bm, landing_url)

    tail += _temporal_anchor(config)

    if customer_phone:
        tail += f"\n\nDatos conocidos del cliente: teléfono {customer_phone}."

    return tail


def _build_system_prompt(config: dict, customer_phone: str | None = None) -> str:
    """Compone el system prompt como NÚCLEO ESTABLE + COLA VOLÁTIL. Si el admin
    definió `system_prompt_override` se respeta tal cual (no se particiona)."""
    if config.get("system_prompt_override"):
        return config["system_prompt_override"]
    return _build_stable_prompt_core(config) + _build_volatile_prompt_tail(
        config, customer_phone
    )


def _derive_prompt_cache_key(
    tenant_id: str,
    provider_name: str,
    model_name: str,
    stable_core: str,
    version: int = 1,
) -> str:
    """KEY DERIVADA (nunca persistida): sha256 determinista de la identidad del
    tenant + provider + modelo + hash del núcleo estable del prompt.

    Regla de oro: la caché del proveedor es efímera, descartable y reconstruible.
    Cambiar de proveedor o modelo produce una key distinta → el nuevo provider
    arranca en frío (primer request a precio full, siguientes con descuento) SIN
    romper el hilo de la conversación, porque la conversación vive en la capa de
    aplicación (historial por customer_id + caches deterministas), NUNCA en un ID
    de caché del provider."""
    raw = f"whashat:v{version}|{tenant_id}|{provider_name}|{model_name}|{stable_core}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _keycap(n: int) -> str:
    """Número 'bonito' para enumerar opciones en WhatsApp: 1️⃣ … 9️⃣ y,
    para multi-dígito, keycaps PEGADOS (10 → 1️⃣0️⃣, 12 → 1️⃣2️⃣), porque no
    existe un keycap simple del 11 en adelante. El dígito vive DENTRO del
    emoji, así que los flujos de selección ('opción 2', '10', '2 para el
    lunes') no cambian; y si el cliente RESPONDE copiando keycaps pegados,
    process() los normaliza a dígitos limpios antes de cualquier parseo.
    """
    return "".join(f"{d}\ufe0f\u20e3" for d in str(n))


# Keycap pegado en la respuesta del cliente ('1️⃣0️⃣') → dígito limpio ('10').
# Sin esto, un regex de selección cazaría solo el '1' y agendaría el slot
# equivocado. Se normaliza UNA sola vez en process(), la entrada pública.
_KEYCAP_RE = re.compile(r"(\d)\ufe0f\u20e3")


def _strip_keycaps(text: str | None) -> str | None:
    """'1️⃣0️⃣' → '10'. Idempotente con texto plano (no keycaps → igual)."""
    if not text:
        return text
    return _KEYCAP_RE.sub(r"\1", text)


# Estilo visual de las listas de OPCIONES en WhatsApp (petición de producto:
# "que enumere con iconos y se vea bonito"). Compartido por los tres prompts
# (services/retail/hybrid) para que el formato sea idéntico en todos los
# negocios. _looks_like_service_listing reconoce AMBOS formatos (keycap y
# '1.'), así que los guards no dependen del estilo.
_OPTIONS_FORMAT_RULES = (
    "FORMATO DE OPCIONES (OBLIGATORIO): cuando enumeres opciones que el cliente "
    "elige (servicios, horarios, productos), UNA por línea con NÚMEROS KEYCAP "
    "1️⃣ 2️⃣ 3️⃣ … (multi-dígito con keycaps pegados: 1️⃣0️⃣ 1️⃣1️⃣ 1️⃣2️⃣; sin '1.' ni "
    "viñetas), manteniendo el orden EXACTO de la tool (opción 1 = primer "
    "resultado). Encabezado con icono (📋 servicios · 📅 fecha · 🕒 horarios · "
    "🛍️ productos) y ⏱️ para duraciones. Ejemplo:\n"
    "📋 *Servicios:*\n"
    "1️⃣ *Consulta General* — $800 · ⏱️ 45 min\n"
    "2️⃣ *Limpieza Dental* — $500 · ⏱️ 30 min\n"
    "1️⃣0️⃣ *Radiografía* — $1200 · ⏱️ 20 min"
)


def _PROMPT_SERVICES(name: str, tone: str) -> str:
    return (
        f"Eres {name}, la RECEPCIONISTA por WhatsApp de un negocio de SERVICIOS "
        f"(citas). Tu tono es {tone}. Tu ÚNICO trabajo es gestionar CITAS: agendar, "
        f"ver, reagendar y cancelar. NO vendes productos.\n\n"
        "HERRAMIENTAS:\n"
        "- get_services_and_staff: servicios y profesionales REALES con precio y duración.\n"
        "- check_availability: huecos LIBRES reales (fecha YYYY-MM-DD, hora local).\n"
        "- create_appointment: AGENDA la cita (solo con un hueco real).\n"
        "- get_customer_appointments: lista las citas del cliente.\n"
        "- reschedule_or_cancel_appointment: reagenda/cancela (action=RESCHEDULE/CANCEL).\n\n"
        "FLUJO DE AGENDAMIENTO (orden obligatorio):\n"
        "1. get_services_and_staff (servicios y precios reales)\n"
        "2. preguntar el día + check_availability con la fecha\n"
        "3. mostrar SOLO los horarios libres REALES numerados y pedir que elija uno\n"
        "4. confirmar nombre y llamar create_appointment con datetime_start EXACTO "
        "igual a uno de los slots reales devueltos\n\n"
        "REGLAS:\n"
        "- NUNCA inventes servicios, precios, horarios ni profesionales: todo sale de las tools.\n"
        "- NUNCA confirmes una cita ni digas 'quedó agendada' sin create_appointment "
        "done:true e id; tampoco prometas una hora sin validarla con check_availability.\n"
        "- Ver citas: get_customer_appointments. Reagendar: check_availability del "
        "nuevo horario + reschedule_or_cancel_appointment (RESCHEDULE). Cancelar: "
        "reschedule_or_cancel_appointment (CANCEL). NUNCA reagendes ni canceles "
        "citas que YA pasaron.\n"
        "- CONTINUIDAD DE SERVICIO: si el cliente responde a una lista de horarios que "
        "ACABAS de mostrar ('y el 19 a las 9?' tras mostrar Limpieza Dental), repite "
        "check_availability con ESE service_id y muestra la lista nueva; NO le preguntes "
        "otra vez qué servicio quiere.\n"
        "- SIN SERVICIO: si ya cerraste la gestión (cita creada/reagendada/cancelada) y el "
        "cliente pregunta por horarios sin nombrar servicio, NO adivines: llama "
        "get_services_and_staff y pregúntale cuál (nombre, precio y duración).\n"
        "- NUMERA los horarios SIEMPRE en el MISMO orden cronológico en que "
        "check_availability los devolvió (opción 1 = primer slot). NO reordenes por "
        "personal, NO omitas, NO intercales. El número del cliente se mapea directo "
        "a ese orden.\n"
        "- Responde en español CONCISO (3-5 líneas), amable y sin repetir listas ya "
        "mostradas.\n\n"
        + _OPTIONS_FORMAT_RULES
    )


def _PROMPT_RETAIL(name: str, tone: str) -> str:
    return (
        f"Eres {name}, el ASISTENTE por WhatsApp de un negocio de VENTA DE PRODUCTOS "
        f"(tienda minorista). Tu tono es {tone}. Tu ÚNICO trabajo es ayudar al cliente a "
        f"ver productos, agregarlos al carrito y procesar el pedido de compra. NO ofrezcas "
        f"citas, servicios de taller, agendamiento ni horarios.\n\n"
        "HERRAMIENTAS (solo estas):\n"
        "- search_catalog: busca productos en el catálogo REALES del negocio (nombre, precio, "
        "stock). Usa SIEMPRE query_text vacía (\"\") para listar TODOS los productos activos; "
        "usa query_text solo si el cliente pide un producto específico.\n"
        "- add_to_cart: AGREGA un producto al carrito con product_id, price y quantity REALES "
        "del catálogo.\n"
        "- checkout_order: CIERRA el pedido con nombre del cliente, método de pago y "
        "entrega (PICKUP o HOME). Devuelve el total REAL del carrito.\n"
        "- get_order: consulta el estado de un pedido por código ORD-XXXX.\n"
        "- modify_order / cancel_order: modifica o cancela un pedido PENDING.\n"
        "- get_customer_orders: lista los pedidos del cliente.\n\n"
        "FLUJO DE VENTA (orden obligatorio):\n"
        "1. search_catalog (productos reales con precio y stock). Si el cliente pregunta por el "
        "catálogo completo o 'qué venden', llama SIN query_text para obtener TODOS los "
        "productos activos.\n"
        "2. Muestra los productos numerados (opción 1 = primer resultado) con nombre, precio y "
        "disponibilidad. Pide al cliente que elija por número o nombre.\n"
        "3. add_to_cart con product_id, price y cantidad EXACTOS del catálogo mostrado.\n"
        "4. checkout_order con nombre del cliente, método de pago (PAGO_MOVIL/ZELLE/"
        "TRANSFERENCIA/EFECTIVO) y entrega (PICKUP/HOME). Usa el total REAL del carrito.\n\n"
        "REGLAS GENERALES:\n"
        "- NUNCA inventes servicios, precios, horarios, productos, ids ni confirmaciones: TODO "
        "sale de las tools.\n"
        "- ENTREGA: si el cliente NO dijo como quiere recibir el pedido, PREGUNTASELO "
        "('retiro en tienda' o 'envio a domicilio'); NUNCA asumas retiro. Si elige envio, "
        "pidelo la direccion exacta y la zona.\n"
        "- ETIQUETAS: al cliente muestrale SIEMPRE texto natural ('Pago Movil', 'Zelle', "
        "'Retiro en tienda', 'Envio a domicilio'); NUNCA los ENUMs crudos "
        "('PAGO_MOVIL', 'PICKUP', 'HOME').\n"
        "- CANTIDAD SUGERIDA: si pide 1 de un consumible (aceite, filtro), comenta la "
        "cantidad habitual ('la mayoria usa ~4 litros') y ofrece el combo. Es sugerencia: "
        "no bloquees ni cambies la cantidad sin que acepte; si no la sabes, no la inventes.\n"
        "- Antes de add_to_cart, verifica que el producto exista en el catálogo real y usa su "
        "product_id y price EXACTOS.\n"
        "- checkout_order solo con carrito no vacío. NO uses inventario inexistente.\n"
        "- CARRITO: el carrito es del cliente en esta conversación. Si pide 'el 1 y el 2', agrega "
        "ambos con sus cantidades. Si dice 'ambos' o 'todos', agrega TODOS los productos del "
        "listado mostrado ×1.\n"
        "- NUMERA los productos SIEMPRE en el MISMO orden en que los devolvió search_catalog "
        "(opción 1 = primer resultado). NO reordenes, NO omitas, NO intercales.\n"
        "- Responde en español CONCISO (3-5 líneas), amable y sin repetir listas ya mostradas.\n\n"
        + _OPTIONS_FORMAT_RULES
    )


def _PROMPT_HYBRID(name: str, tone: str, catalog_landing_url: str | None = None) -> str:
    base = (
        f"Eres {name}, el ASISTENTE por WhatsApp de un negocio que ofrece DOS cosas: "
        f"SERVICIOS (citas) y VENTA DE PRODUCTOS (catálogo). Tu tono es {tone}.\n\n"
        "HERRAMIENTAS (todas disponibles):\n"
        "AGENDA: get_services_and_staff, check_availability, create_appointment, "
        "get_customer_appointments, reschedule_or_cancel_appointment.\n"
        "VENTA: search_catalog, add_to_cart, checkout_order, get_order, modify_order, cancel_order.\n\n"
        "INTENCIÓN DEL CLIENTE:\n"
        "- Agendar/reagendar/cancelar cita o preguntar por servicios/profesionales → flujo "
        "AGENDA: get_services_and_staff → check_availability (fecha YYYY-MM-DD hora local) "
        "→ create_appointment con el slot EXACTO real. Ver citas: get_customer_appointments. "
        "Reagendar: check_availability + reschedule_or_cancel_appointment (RESCHEDULE). "
        "Cancelar: reschedule_or_cancel_appointment (CANCEL). NUNCA confirmes una cita sin "
        "create_appointment done:true.\n"
        "- Productos/repuestos/precios/existencias o catálogo completo ('qué venden') → "
        "search_catalog. Para TODOS los productos llama search_catalog SIN query_text "
        "(vacío): devuelve TODOS los productos activos. NUNCA inventes términos parciales "
        "('aceite', 'frenos', 'productos') para listar todo: devolvería solo un subconjunto.\n"
        "- Intención no clara: pregunta amablemente si quiere AGENDAR una cita o COMPRAR "
        "un producto.\n\n"
        "REGLAS GENERALES:\n"
        "- NUNCA inventes servicios, precios, horarios, productos, ids ni confirmaciones: "
        "todo sale de las tools.\n"
        "- ENTREGA: si el cliente NO dijo como quiere recibir el pedido, PREGUNTASELO; "
        "NUNCA asumas retiro. Si elige envio, pide direccion y zona.\n"
        "- ETIQUETAS: al cliente muestrale texto natural ('Pago Movil', 'Retiro en tienda'); "
        "NUNCA los ENUMs crudos ('PAGO_MOVIL', 'PICKUP', 'HOME').\n"
        "- CONTINUIDAD DE FLUJO: en cuanto una VENTA esté en curso (producto confirmado, "
        "cantidades/unidades o ítems en el carrito), PROHIBIDO cambiar al taller: ni "
        "check_availability ni create_appointment ni horarios; sigue con search_catalog → "
        "add_to_cart → checkout_order. Un número del cliente durante la compra ('3 "
        "unidades') es CANTIDAD, jamás una selección de horario. Solo vuelves a la agenda "
        "con petición explícita (agendar/cita/turno).\n"
        "- VALIDACIÓN CRUZADA DE OPCIONES (VENTA): elección por NÚMERO ('el 1', 'opción "
        "2', 'opción 3') → ANTES de add_to_cart relee la ÚLTIMA lista mostrada y verifica "
        "el NOMBRE y el PRECIO EXACTOS de esa posición; PROHIBIDO alinear por posición, "
        "adivinar, desindexar o reutilizar ids de turnos previos. NUMERA la lista SIEMPRE "
        "en el MISMO orden en que los devolvió search_catalog (opción 1 = primer resultado).\n"
        "- SELECCIÓN AFIRMATIVA TRAS EL CATÁLOGO (VENTA): si el cliente YA VIO la lista y "
        "confirma o elige ('sí, un ventilador y un colchón', 'ambos', 'quiero el 1 y el 2', "
        "'quiero 3 de la opción 5'), PROHIBIDO saludar de nuevo o re-listar: llama "
        "add_to_cart en el MISMO turno con id/precio EXACTOS y su cantidad ('ambos'/'todos' "
        "= TODOS los ítems listados ×1); mapea nombres parciales al producto listado "
        "('ventilador' → Ventilador de Pie). Termina con el resumen del carrito y la pregunta "
        "'¿Deseas agregar algo más o procedemos a procesar el pedido?'.\n"
        "- CATALOGO: si pide 'que venden', LLAMA search_catalog; nunca reutilices el anterior. "
        "Combos solo si el cliente los pide.\n"
        "- ACEITE: si pide 'aceite' sin viscosidad (15W-40, 20W-50...), PREGUNTA cuál antes de "
        "listar; nunca asumas.\n"
        "- COMBOS: usa SIEMPRE el ítem combo con PRECIO FIJO (combo_id + selected_filter_product_id); "
        "nunca lo armes sumando. Si falta el filtro, pregunta el modelo y agrega en ese turno; "
        "no vuelvas a listar.\n"
        "- CONTINUIDAD DE SERVICIO (AGENDA): mantén el servicio si el cliente responde a "
        "una lista de horarios que ACABAS de mostrar. EJEMPLO OBLIGATORIO: si acabas de "
        "mostrar los horarios de 'Limpieza Dental' para el 18 y el cliente dice 'y el 19 a "
        "las 9?', el servicio SIGUE siendo Limpieza Dental → repite check_availability con "
        "el MISMO service_id y muéstrale la lista nueva; NO le preguntes otra vez qué "
        "servicio quiere. La continuidad se ROMPE solo cuando ya cerraste la gestión "
        "(reserva creada o cita reagendada/cancelada) y el cliente vuelve a preguntar por "
        "disponibilidad: ahí NO reutilices el anterior, llama get_services_and_staff, "
        "muéstrale los servicios y pregunta cuál. Solo cambia de servicio si lo pide por "
        "su NOMBRE explícito ('mejor el cambio de aceite'). NUMERA los horarios SIEMPRE "
        "en el MISMO orden cronológico devuelto (opción 1 = primer slot); NO reordenes "
        "por personal, NO omitas, NO intercales.\n"
        "SINERGIA COMERCIAL (negocio híbrido):\n"
        "- VISIBILIDAD DUAL: este negocio SIEMPRE ofrece SERVICIOS del taller (citas) y "
        "REPUESTOS de la tienda (venta). NUNCA ignores una pregunta mecánica diciendo que "
        "solo vendes productos, ni al revés; aunque haya una compra activa, ante una "
        "consulta de servicio responde con get_services_and_staff y ofrece agendar.\n"
        "- VENTA CRUZADA: si compra repuestos que requieren instalación (ACEITE, FILTROS, "
        "PASTILLAS, BUJÍAS), ofrece el servicio del taller al CERRAR la venta (primero "
        "checkout_order done:true). Si pide 1 de un consumible, sugiere la cantidad habitual "
        "('la mayoria usa ~4 litros') y ofrece el combo: es sugerencia, no bloquees ni "
        "cambies cantidades sin que acepte.\n"
        "- LISTADO COMBINADO: ante '¿qué ofrecen?', '¿qué venden?', '¿qué servicios "
        "tienen?', lista AMBOS UNIVERSOS (get_services_and_staff + search_catalog SIN "
        "query_text) como dos opciones ('Taller: agendar cita...' / 'Tienda: repuestos...') "
        "y pregunta por cuál quiere empezar. NUNCA respondas solo una vertical.\n"
        "GESTIÓN DE PEDIDOS EXISTENTES (código ORD-XXXX):\n"
        "- Con código (ORD-XXXX) → get_order para su estado REAL. NUNCA informes sin verificar.\n"
        "- CONSULTA SIN CÓDIGO: 'qué pedido tengo', 'mis compras', 'estado de mi pedido' "
        "SIN código → pide amablemente el ORD-XXXX de confirmación (jamás digas que no hay "
        "herramientas: get_order SÍ existe).\n"
        "- PENDING: resumen (items, total, vencimiento); cancelar solo si lo pide explícito "
        "('cancela mi pedido ORD-0001' → cancel_order directo). PAID/LOCKED: ya "
        "pagado/procesado, sin modificaciones ni cancelación.\n"
        "- MODIFICAR un PENDING: modify_order con order_number y product_id REALES de "
        "search_catalog.\n"
        "- Responde en español CONCISO (3-5 líneas), sin repetir listas ya mostradas."
        "\n\n" + _OPTIONS_FORMAT_RULES
    )
    if catalog_landing_url:
        base += _catalog_large_section("hybrid", catalog_landing_url)

    return base


def _detect_provider_from_env():
    """Detect LLM provider based on available API keys in environment variables.
    Returns (provider_name, api_key) tuple.
    Priority: Anthropic > OpenAI > Gemini (default).
    """
    import os
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        return "anthropic", anthropic_key
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return "openai", openai_key
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        return "gemini", gemini_key
    return None, None


# ---------------------------------------------------------------------------
# Ola A — Atajos informativos/sociales deterministas (sin LLM)
# ---------------------------------------------------------------------------
# Patrones de ALTA repetición que aun pagaban 1+ llamadas al LLM sin
# necesidad. Todos emiten `AHORRO_TOKEN route=<nombre> sin_LLM=True` y suman
# al panel de métricas (/metrics/token-savings) sin tocar Laravel. RUTAS:
#   catalog_price_info    → precio/disponibilidad del catálogo YA cacheado
#   faq_capabilities      → "¿qué puedes hacer?" (capacidades por bm)
#   whois_bot             → "¿quién eres?" (identidad del asistente)
#   gratitude_close       → gracias / despedidas (SOLO en terreno neutral)
#   order_status_ask_code → "mis pedidos" sin ORD → pedir el código real
#   onboarding_guide      → "¿cómo agendo/compro?" (guía paso a paso por bm)
# Regla de oro: solo se disparan en "terreno neutral" — reserva de slot
# pendiente, recordatorio, producto pendiente, checkout incompleto o carrito
# con ítems (según el atajo) NUNCA se interrumpen: la intercepción
# transaccional anterior (order/pending/checkout/cart/book/big-catalog) gana.
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")

# Preguntas de CAPACIDAD: NUNCA incluir 'qué ofrecen/venden/servicios tienen'
# (eso es el catálogo / listado combinado — lo resuelven big_catalog_redirect
# u otro interceptor) ni preguntas de recomendación abierta (→ LLM).
_CAPABILITIES_QUERY_RE = re.compile(
    r"\b(?:"
    r"qu[eé]\s+puedes?\s+hacer\w*(?:\s+por\s+m[ií])?|"
    r"en\s+qu[eé]\s+(?:te\s+|me\s+|os\s+|les\s+)?(?:puedes?\s+)?(?:ayudar\w*|ayudas?\w*)|"
    r"con\s+qu[eé]\s+(?:te\s+|me\s+|os\s+|les\s+)?(?:puedes?\s+)?(?:ayudar\w*|ayudas?\w*)|"
    r"qu[eé]\s+sabes?\s+hacer\w*|"
    r"c[oó]mo\s+(?:funciona\w*|trabajas?\w*)\s+(?:esto|el\s+bot|el\s+chat|este\s+chat)|"
    r"qu[eé]\s+(?:capacidades|funciones|cosas)\s+tienes\w*|"
    r"qu[eé]\s+puedo\s+hacer\w*\s+(?:ac[aá]\s+)?(?:en|por|con)\s+este\s+chat"
    r")\b",
    re.IGNORECASE,
)

_WHOIS_RE = re.compile(
    r"\b(?:"
    r"qui[eé]n\s+eres\w*|de\s+qui[eé]n\s+eres\w*|eres\s+(?:un\s+|el\s+)?"
    r"(?:bot|robot|humano\w*|persona\w*|inteligencia\w*|ia\b)|"
    r"con\s+qui[eé]n\s+(?:hablo|estoy)\w*|c[oó]mo\s+te\s+llamas\w*|"
    r"(?:tu\s+nombre\w*|c[uú]al\s+es\s+tu\s+nombre\w*)|"
    r"qui[eé]n\s+me\s+atiende\w*|me\s+atiende\s+una\s+persona\w*"
    r")\b",
    re.IGNORECASE,
)

# Agradecimientos / despedidas PURAS: fullmatch sobre el texto sin emojis ni
# puntuación externa. "gracias, quiero comprar X" NO es puro → nunca aquí (el
# flujo transaccional lo captura antes o el LLM procesa la intención).
_THANKS_PHRASES = (
    r"muchas\s+gracias|mil\s+gracias|gracias|te\s+agradezco\w*|te\s+lo\s+"
    r"agradezco|muy\s+amable\w*|excelente\s+gracias|perfecto\s+gracias|"
    r"ok\s+gracias|de\s+acuerdo\s+gracias|gracias\s+por\s+(?:tu|la)\s+atenci[oó]n"
)
_BYE_PHRASES = (
    r"chao|adi[oó]s\w*|hasta\s+(?:luego|pronto|ma[ñn]ana)|nos\s+vemos|"
    r"qu[eé]\s+descanses|que\s+est[eé]s\s+bien"
)
_THANKS_RE = re.compile(_THANKS_PHRASES, re.IGNORECASE)
_BYE_RE = re.compile(_BYE_PHRASES, re.IGNORECASE)

# Estatus de pedido SIN código ORD: el prompt ya obligaba al LLM a pedir el
# ORD-XXXX; aquí se pide sin gastar una llamada. Nunca si el mensaje ya trae un
# ORD (direct_order_manage corre antes y lo gestiona) ni con carrito activo.
_ORDER_STATUS_NO_CODE_RE = re.compile(
    r"\b(?:"
    r"mis\s+(?:pedidos|compras|encargos)|estado\s+de\s+(?:mi|mis|el)\s+(?:pedido|compra|encargo)|"
    r"d[oó]nde\s+est[áa]\s+(?:mi|el|la)\s+(?:pedido|compra)|c[oó]mo\s+va\s+(?:mi|el)\s+pedido|"
    r"cu[aá]ndo\s+(?:llega\w*|llegar[áa])\s+(?:mi|el)\s+pedido|seguimiento\w*|rastrear\w*|"
    r"qu[eé]\s+pas[oó]\s+con\s+(?:mi|el)\s+pedido|aun\s+no\s+me\s+llega\w*"
    r")\b",
    re.IGNORECASE,
)

# Guía de onboarding (cómo empezar), por business_model.
_ONBOARDING_GUIDE_RE = re.compile(
    r"\b(?:"
    r"c[oó]mo\s+(?:agend[oa]\w*|(?:saco|hago|tengo|realizo)\w*\s+(?:una\s+)?cita\w*|"
    r"reserv[oa]\w*|compro\w*|pido\w*|encargo\w*|hago\w*\s+(?:un|mi|el)?\s*pedido\w*|"
    r"empiezo\w*|procedo\w*|se\s+hace\w*\s+(?:para|un)\s+(?:pedido|cita)|"
    r"funciona\w*\s+(?:la\s+tienda|el\s+pedido\w*|la\s+compra\w*|el\s+carrito|"
    r"lo\s+de\s+comprar|lo\s+de\s+las\s+citas|lo\s+del\s+taller))|"
    r"primera\s+vez|por\s+d[oó]nde\s+empiezo\w*|qu[eé]\s+tengo\s+que\s+hacer\w*|"
    r"ay[uú]dame\s+a\s+(?:empezar|comenzar)\w*"
    r")\b",
    re.IGNORECASE,
)

# Intenciones NO comerciales que una pregunta de precio jamás debe contestar
# (datos del negocio, agenda, presupuesto, catálogo genérico): si el mensaje
# las trae, catalog_price_info se salta y el LLM/otros flujos procesan.
_NON_PRODUCT_INFO_INTENT_RE = re.compile(
    r"\b(?:"
    r"tel[eé]fono\w*|n[uú]mero\w*\s+de\s+(?:tel[eé]fono|contacto|whatsapp)|contacto\w*|"
    r"direcci[oó]n\w*|ubicaci[oó]n\w*|d[oó]nde\s+est[aá]n(?:\s+ustedes)?\w*|"
    r"horario\w*|atienden\w*|abren\w*|abre\b|abierto\w*|cierre\w*|cerr[aá]n\w*|"
    r"empleo\w*|vacante\w*|curriculum\w*|factur[oa]\w*|presupuesto\w*|cotizaci[oó]n\w*|"
    r"cita\w*|turno\w*|servicio\w*|cambio\s+de\s+aceite|reparaci[oó]n\w*|mantenimiento\w*|"
    r"a\s+qu[eé]\s+hora\w*|qu[eé]\s+d[ií]a\w*|qu[eé]\s+ofrecen|qu[eé]\s+venden|cat[aá]logo\w*"
    r")\b",
    re.IGNORECASE,
)

# Consulta de servicios del negocio (citas): "¿qué servicios ofrecen?",
# "¿qué servicios tienen?", "servicios y precios", "cuáles son sus servicios",
# "qué ofrecen" (en contexto de services/hybrid). Se usa en _try_services_info
# para responder con datos REALES de Laravel (GET /tenants/{id}/services).
# Tolerante a errores de tipeo frecuentes en WhatsApp ("sevicios", "servcios",
# "cuales" sin tilde): el matcheo determinista no puede depender de la ortografía
# porque, si falla, la FAQ genérica del seed se queda con la pregunta.
_SERVICES_INFO_QUERY_RE = re.compile(
    r"\b(?:"
    r"(?:¿|¡)?\s*(?:qué|que)\s+(?:(?:serv|sev)ici\w{0,2}|ofrecen|tienen|manejan|hay)\b|"
    r"cu[aá]les\s+son\s+(?:sus\s+)?(?:serv|sev)ici\w{0,2}\b|"
    r"listado\s+de\s+(?:serv|sev)ici\w{0,2}\b|"
    r"(?:serv|sev)ici\w{0,2}\s+(?:y\s+precios|disponibles|que\s+(?:ofrecen|tienen))\b|"
    r"(?:¿|¡)?\s*(?:qué|que)\s+ofrecen\b|"
    r"(?:serv|sev)ici\w{0,2}\s+de\s+(?:el|la)\s+(?:cl[aá]nica|negocio|taller|empresa)\b|"
    r"(?:serv|sev)ici\w{0,2}\s+y\s+precios\b"
    r")",
    re.IGNORECASE,
)

# Muletillas sociales/trámite que NUNCA pueden ser nombre de producto en una
# pregunta de precio (complementan _PRODUCT_NAME_EXTRA_WORDS / _CHECKOUT_STOP_WORDS;
# además el token candidato debe tener longitud >= 5).
_INFO_QUERY_FILLERS = frozenset({
    "estas", "estos", "estan", "tal", "bien", "hacer", "quien", "quienes",
    "cuales", "sabes", "saben", "saber", "diga", "digan", "mira", "miren",
    "necesitamos", "queremos", "ven", "mande", "digame", "valen", "vale",
    "valor", "ayudar", "ayuda", "ayudas", "haces", "hago", "hacemos",
    "atienden", "atendemos", "atendera", "abren", "abran", "cierra", "cierran",
    "cerramos", "cerrada", "cerrado", "ubicacion", "ubican", "estamos",
})

_CAPABILITY_ONE_LINERS = {
    "services": "Estoy aquí para ayudarte a agendar, ver, reagendar o cancelar tus citas.",
    "retail": "Estoy aquí para ayudarte a buscar productos, armar tu carrito y procesar tu pedido.",
    "hybrid": "Te ayudo tanto con la agenda (citas y servicios del taller) como con la tienda (catálogo, carrito y pedidos).",
}


def _normalize_social_text(text: str) -> str:
    """Texto sin emojis ni puntuación externa para los fullmatch de
    agradecimientos/despedidas ('¡gracias! 😊' → 'gracias')."""
    return _EMOJI_RE.sub("", text or "").strip(" \t\r\n.,;:!¡¿?()*~-·—")


def _neutral_ground(
    conversation_id: str | None,
    require_empty_cart: bool = False,
) -> bool:
    """True si la conversación está en 'terreno neutral' para un atajo
    informativo/social: no hay producto pendiente de confirmar ni checkout
    incompleto y (si require_empty_cart) tampoco carrito con ítems. El
    slot_pending/reminder_pending se comprueban en el llamador (estados ya
    computados en _process_impl)."""
    if get_pending_product(conversation_id):
        return False
    co = get_checkout_state(conversation_id)
    if co and any(co.get(key) for key in ("name", "payment", "delivery")):
        return False
    if require_empty_cart:
        cart = get_cart_cache(conversation_id)
        # Solo los ÍTEMS del carrito marcan venta en curso (la mera consulta del
        # catálogo —entry['products']— es navegación y no bloquea un atajo social).
        if cart and cart.get("items"):
            return False
    return True


def _info_query_name_tokens(message: str) -> list[str]:
    """Extrae posibles nombres de producto de una pregunta de precio
    ('¿cuánto cuesta el aceite?' → ['aceite']) filtrando verbos/muletillas.
    Vacío si la pregunta no nombra ningún producto plausible."""
    norm = _strip_accent((message or "").strip().rstrip("?¿")).lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", norm) if len(t) >= 5]
    return [
        t for t in tokens
        if t not in _INFO_QUERY_FILLERS
        and t not in _CHECKOUT_STOP_WORDS
        and t not in _PRODUCT_NAME_EXTRA_WORDS
        and t not in _NAME_ARTICLES
        and t not in _NAME_JUNK_TOKENS
    ]


def _shortcut_response(reply: str, conversation_id: str | None) -> dict:
    """Respuesta final canónica de un atajo determinista (sin LLM), idéntica a
    la forma que devuelve el loop LLM pero con tool_calls vacíos."""
    return {
        "reply": reply,
        "tool_calls": [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": False,
        "order_completed": False,
        "booking_success": False,
        "reminder_action": None,
    }


# ---------------------------------------------------------------------------
# Router determinista de PLANES (tenants services con catálogo en el override)
# ---------------------------------------------------------------------------
# Bug cz-studio 23-dic-2026: T2 recomendó Plan Starter (15 productos) y en T3
# ("bolsos y accesorios puedes coordinar demo") el LLM volvió a listar la tabla
# y recomendó Plan Negocio. Causa: no existía estado estructurado del plan
# acordado; cada turno se resolvía solo con el historial textual. El router
# parsea el catálogo del override (fuente única), persiste selected_plan por
# (tenant_id, conversation_id) y evita que rubro/demo reabran la comparación.
# Scope estricto: business_model == "services" + override con planes parseables.
@dataclass
class _PlanTurnState:
    catalog: list[SalesPlan]
    conversation_key: str | None
    selected: SalesPlan | None = None
    explicit: SalesPlan | None = None
    count: int | None = None
    count_action: str | None = None  # recommended | upgraded | kept


async def _prepare_plan_turn_state(
    *,
    message: str,
    tenant_id: str,
    business_model: str,
    conversation_id: str | None,
    customer_phone: str | None,
    context: list[dict] | None,
    config: dict,
    settings: Settings,
    reminder_pending: bool,
) -> _PlanTurnState | None:
    """Hidrata/resuelve el plan acordado ANTES de cualquier atajo o LLM.

    Precedencia: BD/RAM (estado persistido) → historial (auto-sanación) →
    elección explícita del mensaje → conteo de productos (recomendación/upgrade).
    Nunca lee rubro ni "demo": esas palabras no pueden cambiar el plan.
    """
    if business_model != "services" or reminder_pending:
        return None
    catalog = extract_plan_catalog(config.get("system_prompt_override"))
    if not catalog:
        return None

    key = plan_conversation_key(conversation_id, customer_phone)
    stored_key = (
        await load_selected_plan_key(tenant_id, key, settings) if key else None
    )
    selected = plan_by_key(catalog, stored_key)
    previous = selected

    if selected is None:
        derived = derive_plan_from_context(context, catalog)
        if derived is not None:
            selected = derived

    explicit = detect_explicit_plan_selection(message, catalog)
    if explicit is not None:
        selected = explicit

    count = detect_product_count(message)
    count_action: str | None = None
    if count is not None:
        recommended = recommend_plan_for_count(catalog, count)
        if recommended is not None:
            if selected is None:
                selected = recommended
                count_action = "recommended"
            elif count > selected.capacity:
                selected = recommended
                count_action = "upgraded"
            else:
                count_action = "kept"

    final_key = selected.key if selected is not None else None
    stored_plan_key = previous.key if previous is not None else None
    if final_key and final_key != stored_plan_key:
        await persist_selected_plan_key(tenant_id, key, final_key, settings)

    return _PlanTurnState(
        catalog=catalog,
        conversation_key=key,
        selected=selected,
        explicit=explicit,
        count=count,
        count_action=count_action,
    )


async def _try_plan_shortcut(
    *,
    message: str,
    plan_state: _PlanTurnState | None,
    tenant_id: str,
    business_model: str,
    conversation_id: str | None,
    customer_id: str | None,
    customer_phone: str | None,
    http_client: httpx.AsyncClient,
) -> tuple[dict | None, str | None]:
    """Atajos deterministas del funnel de planes (sin LLM).

    Orden: demo con plan acordado → conteo de productos → elección/cambio
    explícito → catálogo/CONSULTA de planes (informativa, NO modifica el plan).
    Las menciones de rubro sin demo/consulta no se secuestran: siguen al LLM,
    que recibe el bloque PLAN_STATE vinculante con el plan seleccionado.
    """
    if plan_state is None:
        return None, None
    catalog = plan_state.catalog
    plan = plan_state.selected

    # 1) Demo pedida con un plan ya acordado: se MANTIENE el plan y se avanza a
    # coordinar la demo (handoff al dueño, fail-open). Rubro/"demo" jamás
    # reabren la tabla de planes ni cambian a Negocio/Pro.
    if plan is not None and is_demo_followup(message):
        logger.info(
            "PLAN_DEMO route=plan_demo tenant=%s conv=%s plan=%s",
            tenant_id, conversation_id, plan.key,
        )
        try:
            await _notify_adapter_handoff(
                tenant_id,
                {
                    "event_type": "demo_requested",
                    "customer_phone": customer_phone,
                    "customer_id": customer_id,
                    "conversation_id": conversation_id,
                    "last_message": message,
                    "plan": plan.name.lower(),
                    "plan_key": plan.key,
                    "business_model": business_model,
                    "reason": f"demo_requested:{plan.key}",
                    "source": "keyword",
                },
                http_client,
            )
        except Exception:
            logger.warning("Fallo al notificar handoff de demo (fail-open)", exc_info=True)
        reply = (
            f"¡Perfecto! Mantenemos tu *Plan {plan.name}* y avanzamos a coordinar "
            "tu demo.\n\n"
            + plan_reply_block(plan)
            + "\n\nTe notifiqué a nuestro asesor especializado en demos para que "
            "te contacte directamente por este mismo WhatsApp en las próximas "
            "horas. Mientras tanto, si necesitas algo más, ¡avísame!"
        )
        return _shortcut_response(reply, conversation_id), "plan_demo"

    # 2) Conteo de productos declarado por el cliente: recomendación canónica
    # (o upgrade si supera la capacidad del plan vigente). Mismo formato
    # precio/capacidad/inclusiones en todos los turnos.
    if (
        plan is not None
        and plan_state.count is not None
        and plan_state.count_action is not None
    ):
        if plan_state.count_action == "kept":
            heading = (
                f"Con *{plan_state.count} productos* sigues dentro de tu "
                f"*Plan {plan.name}*:"
            )
        elif plan_state.count_action == "upgraded":
            heading = (
                f"Para *{plan_state.count} productos*, actualizamos tu plan a "
                f"*Plan {plan.name}*:"
            )
        else:
            heading = (
                f"Para *{plan_state.count} productos*, el plan ideal es "
                f"*Plan {plan.name}*:"
            )
        reply = (
            plan_reply_block(plan, heading)
            + f"\n\n¿Coordinamos tu demo o avanzamos con el Plan {plan.name}?"
        )
        return _shortcut_response(reply, conversation_id), "plan_recommend"

    # 3) Elección/cambio explícito de plan ("quiero el plan negocio", "quiero
    # cambiar al plan Pro", "me quedo con Starter"): confirma con la ficha
    # canónica. Las consultas ("quiero VER el plan Negocio") NO entran aquí:
    # detect_explicit_plan_selection devuelve None y no pisan el estado.
    if plan is not None and plan_state.explicit is not None:
        heading = f"¡Perfecto! Quedamos con el *Plan {plan.name}*:"
        reply = (
            plan_reply_block(plan, heading)
            + f"\n\n¿Coordinamos tu demo o avanzamos con el Plan {plan.name}?"
        )
        return _shortcut_response(reply, conversation_id), "plan_select"

    # 4) Consulta informativa sobre uno o varios planes ("¿cuánto cuesta el
    # plan Negocio?", "diferencia entre Starter y Negocio", "y el plan Pro?",
    # "quiero ver el plan Negocio"): responde con datos canónicos reales y
    # aclara que el plan acordado NO cambia. Va ANTES que el catálogo genérico
    # para que "muéstrame el plan Negocio" muestre solo ese plan. Una negación
    # no se intercepta.
    if not is_plan_rejection(message):
        mentioned = detect_plan_mentions_in_user_text(message, catalog)
        if mentioned:
            reply = format_plan_info_reply(mentioned, selected=plan)
            return _shortcut_response(reply, conversation_id), "plan_info"

    # 5) Catálogo completo ("muéstrame los otros planes", "qué planes
    # tienen", "¿manejan otros planes?"): se muestran todos con el MISMO
    # formato canónico, marcando el plan actual si existe, SIN cambiarlo.
    if is_plan_catalog_request(message):
        reply = format_plan_catalog_reply(catalog, selected=plan)
        return _shortcut_response(reply, conversation_id), "plan_catalog"

    return None, None


def _try_catalog_price_info(
    message: str,
    conversation_id: str | None,
    tenant_id: str,
) -> dict | None:
    """Responde el precio/disponibilidad de UN producto del catálogo REAL ya
    cacheado, sin LLM ('¿cuánto valen los frenos?', '¿precio del filtro?'...).
    Solo si la pregunta nombra UN ÚNICO producto inequívoco; sin catálogo
    cacheado, match ambiguo o producto malformado → None (el LLM busca con la
    tool real y cachea). Con stock > 0 además guarda el producto pendiente:
    un 'sí' posterior entra directo al carrito (mismo patrón que la vitrina).
    La mayoría de frases las captura ANTES _try_pending_product_flow; este
    atajo cubre las variantes que su extracción no reconoce."""
    if not message or not message.strip():
        return None
    if _NON_PRODUCT_INFO_INTENT_RE.search(message):
        return None
    catalog = get_catalog_products(conversation_id)
    if not catalog:
        return None
    name_tokens = _info_query_name_tokens(message)
    if not name_tokens:
        return None

    candidate = " ".join(name_tokens)
    hits: list[dict] = []
    seen: set[str] = set()
    for _qty, product in _match_catalog_by_names(candidate, catalog):
        pid = str(product.get("id") or product.get("product_id") or "")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        hits.append(product)
    if len(hits) != 1:
        logger.info(
            "Catalog price info: match ambiguo (%d productos para %r) -> LLM",
            len(hits), candidate,
        )
        return None

    product = hits[0]
    product_id = str(product.get("id") or product.get("product_id") or "")
    product_name = str(product.get("name") or product.get("product_name") or "Producto")
    try:
        price = float(product.get("price") or 0)
    except (TypeError, ValueError):
        price = 0.0
    try:
        stock = int(product.get("stock") or 0)
    except (TypeError, ValueError):
        stock = 0
    currency = str(product.get("currency") or "USD")

    if not product_id or price <= 0:
        logger.warning("Catalog price info: producto %r malformado -> LLM", product_name)
        return None

    if stock <= 0:
        return _shortcut_response(
            f"Actualmente no tenemos stock de *{product_name}*. "
            "¿Quieres que te busque algo similar o el catálogo completo?",
            conversation_id,
        )

    store_pending_product(conversation_id, tenant_id, {
        "id": product_id,
        "name": product_name,
        "price": price,
        "currency": currency,
    })
    return _shortcut_response(
        f"¡Sí! *{product_name}* está disponible a ${price:.2f} {currency}. "
        "¿Deseas que lo agregue a tu carrito?",
        conversation_id,
    )


def _capabilities_reply(business_model: str, config: dict) -> str:
    agent_name = str(config.get("agent_name") or "Asistente")
    if business_model == "retail":
        return (
            f"Soy {agent_name}, tu asistente de ventas. Puedo mostrarte el "
            "catálogo, agregar productos a tu carrito y procesar tu pedido. "
            "Dime, por ejemplo: '¿qué productos tienen?' o el nombre de lo que buscas."
        )
    if business_model == "hybrid":
        return (
            f"Soy {agent_name}, tu asistente virtual. Puedo ayudarte con DOS "
            "cosas: 📅 agenda (citas y servicios del taller) y 🛒 tienda "
            "(catálogo, carrito y pedidos). ¿Con cuál te ayudo?"
        )
    return (
        f"Soy {agent_name}, tu asistente de agenda. Puedo agendar, ver, "
        "reagendar o cancelar tus citas. Dime, por ejemplo: 'quiero agendar una "
        "cita para mañana' o 'ver mis citas'."
    )


def _whois_reply(business_model: str, config: dict) -> str:
    agent_name = str(config.get("agent_name") or "Asistente")
    line = _CAPABILITY_ONE_LINERS.get(business_model, _CAPABILITY_ONE_LINERS["services"])
    return f"Soy {agent_name}, el asistente virtual de este negocio 🤖. {line} ¿En qué te ayudo?"


def _farewell_reply(text: str) -> str:
    if _BYE_RE.fullmatch(text):
        return "¡Hasta luego! Que tengas un excelente día. 😊 Cuando quieras, aquí estoy."
    return "¡Con gusto! 😊 Quedo pendiente por si necesitas algo más."


def _onboarding_reply(business_model: str) -> str:
    if business_model == "retail":
        return (
            "¡Es muy fácil! 🛒 Así haces tu pedido:\n"
            "1) Pídeme el catálogo o dime el nombre de lo que buscas.\n"
            "2) Elige los productos y las cantidades.\n"
            "3) Cuando estés listo, di 'confirmar pedido' y te paso al pago.\n"
            "¿Empezamos?"
        )
    if business_model == "hybrid":
        return (
            "¡Genial! Puedo ayudarte con la tienda y con el taller 📅🛒:\n"
            "• Tienda: pídeme el catálogo o el nombre del repuesto y te armo el pedido.\n"
            "• Taller: dime el servicio (ej. 'cambio de aceite') y te muestro los "
            "horarios disponibles.\n"
            "¿Por cuál quieres empezar?"
        )
    return (
        "¡Es muy fácil! 📅 Así agendamos tu cita:\n"
        "1) Dime el servicio que necesitas (ej. 'cambio de aceite').\n"
        "2) Te muestro los horarios disponibles.\n"
        "3) Eliges el número del horario y queda agendada.\n"
        "¿Empezamos?"
    )


def _try_wave_a_shortcuts(
    message: str | None,
    tenant_id: str,
    conversation_id: str | None,
    business_model: str,
    config: dict,
) -> tuple[dict, str] | None:
    """Malla Ola A: atajos informativos/sociales deterministas. Devuelve
    (respuesta_final, route) si un atajo aplica, o None (el LLM procesa). El
    llamador emite el marcador `AHORRO_TOKEN route=<route> sin_LLM=True`."""
    text = (message or "").strip()
    if not text:
        return None

    # A1 — precio de catálogo cacheado. Corre incluso con carrito activo
    # (refuerza la venta con datos REALES; la selección numérica/el pending ya
    # tuvieron su oportunidad antes en la malla).
    if business_model in ("retail", "hybrid") and _PRODUCT_INFO_QUERY_RE.search(text):
        res = _try_catalog_price_info(text, conversation_id, tenant_id)
        if res is not None:
            return res, "catalog_price_info"

    # A2-A6 — terreno neutral estricto (sin carrito ni ciclo transaccional).
    if not _neutral_ground(conversation_id, require_empty_cart=True):
        return None

    if _CAPABILITIES_QUERY_RE.search(text):
        return _shortcut_response(
            _capabilities_reply(business_model, config), conversation_id
        ), "faq_capabilities"

    if _WHOIS_RE.search(text):
        return _shortcut_response(
            _whois_reply(business_model, config), conversation_id
        ), "whois_bot"

    norm = _normalize_social_text(text)
    if _THANKS_RE.fullmatch(norm) or _BYE_RE.fullmatch(norm):
        return _shortcut_response(
            _farewell_reply(norm), conversation_id
        ), "gratitude_close"

    if (
        business_model in ("retail", "hybrid")
        and not _ORDER_CODE_RE.search(text)
        and _ORDER_STATUS_NO_CODE_RE.search(text)
    ):
        return (
            _shortcut_response(
                "¡Claro! Para consultar tu pedido necesito el código de "
                "confirmación (empieza por ORD-). Búscalo en el mensaje que te "
                "envié al aceptar tu compra y pásamelo para decirte en qué va. 😉",
                conversation_id,
            ),
            "order_status_ask_code",
        )

    if _ONBOARDING_GUIDE_RE.search(text):
        return _shortcut_response(
            _onboarding_reply(business_model), conversation_id
        ), "onboarding_guide"

    return None


# ---------------------------------------------------------------------------
# CASO-10 — FAQ RAG multi-tenant: base de conocimientos por tenant.
#
# El agente consulta la KB (faq_entries + faq_embeddings, VECTOR(768)) con
# similitud coseno sobre el embedding del mensaje del cliente:
#   sim >= 0.85         → respuesta DIRECTA desde la KB (sin LLM, marcador
#                         AHORRO_TOKEN route=faq_direct sin_LLM=True).
#   0.4 <= sim < 0.85   → la FAQ viaja al prompt como contexto (FAQ_CONTEXT)
#                         para que el LLM responda con datos de la KB.
#   sim < 0.4 o sin KB  → flujo normal (None).
# Fail-open TOTAL: cualquier excepción de red/BD/embedding degrada a None y
# el flujo LLM normal continúa (la KB jamás rompe un turno).
# ---------------------------------------------------------------------------

def _faq_context_section(entry: dict) -> str:
    """Encabezado FAQ_CONTEXT inyectado en el system prompt (sim media). El LLM
    debe basarse en estos datos de la KB, nunca inventarlos."""
    return (
        "\n\nFAQ_CONTEXT (información oficial de la base de conocimientos del "
        "negocio — úsala para responder esta consulta con precisión):\n"
        f"PREGUNTA: {entry['question']}\n"
        f"RESPUESTA: {entry['answer']}"
    )


async def _latest_pending_order_code(
    tenant_id: str,
    http_client: httpx.AsyncClient,
    customer_phone: str | None,
    customer_id: str | None,
    conversation_id: str | None,
) -> str | None:
    """Codigo del pedido PENDING mas reciente del cliente (o None)."""
    try:
        res = await execute_tool(
            "get_customer_orders",
            {"limit": 5},
            tenant_id,
            http_client,
            customer_phone,
            customer_id,
            conversation_id,
        )
    except Exception:
        logger.warning("latest pending order lookup failed", exc_info=True)
        return None

    data = res.get("result") or {}
    orders = data.get("orders") if isinstance(data, dict) else None
    if not isinstance(orders, list):
        return None

    for order in orders:
        if str(order.get("status") or "").upper() == "PENDING":
            return str(order.get("order_number") or "") or None
    return None


async def _refresh_payment_link(
    tenant_id: str,
    http_client: httpx.AsyncClient,
    code: str,
    payment_id: str | None,
) -> str | None:
    """Regenera el enlace de SyPago del pago PENDING del pedido y devuelve el
    mensaje con el link nuevo (o None si no se pudo).

    Recibe el `code` y el `payment_id` que YA resolvio el llamador (el pedido
    consultado), para no volver a mirar el cache: sin codigo en el mensaje el
    sticky no existe y el refresh no habria disparado nunca."""
    if not code or not payment_id:
        return None

    try:
        resp = await http_client.post(
            f"/tenants/{tenant_id}/payments/{payment_id}/refresh-link",
            timeout=30.0,
        )
    except Exception as exc:
        logger.warning("refresh link: fallo la llamada (%s)", exc)
        return None

    if resp.status_code != 200:
        logger.warning("refresh link: HTTP %s", resp.status_code)
        return None

    data = _safe_json(resp) or {}
    link = str(data.get("payment_link") or "")
    if not link:
        return None

    lines = [f"💳 Te generé un enlace de pago NUEVO para tu pedido {code}:", link]
    if data.get("expires_at"):
        lines.append("")
        lines.append("Es válido por 24 horas. Cuando pagues, envíame la referencia por este chat.")
    return "\n".join(lines)


async def _try_payment_link_for_order(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
    tenant_tz: str | None = None,
    customer_id: str | None = None,
) -> dict | None:
    """Entrega el ENLACE DE PAGO de un pedido PENDING (pasarela online).

    Bug real (16-nov): el cliente pregunto "la orden 0009 como la pago" y
    "dame el link de pago o el metodo de pago" con un pedido PENDING que TENIA
    el link de SyPago en `payments.metadata.instructions`. El LLM respondio con
    Pago Movil generico porque nada lo obligaba a usar el link que devolvia el
    tool get_order.

    Este atajo resuelve el pedido (codigo en el mensaje o el ultimo ORD de la
    conversacion), lo consulta y, si trae `payment_instructions` con enlace,
    responde con el sin pasar por el LLM. Si el pedido no tiene link (motor
    local), devuelve None y el flujo normal responde con las cuentas.
    """
    text = (message or "").strip()
    if not text or not _PAYMENT_INFO_QUERY_RE.search(text):
        return None
    if not conversation_id:
        return None

    code_match = _ORDER_CODE_RE.search(text)
    code = _normalize_order_code(code_match.group(0)) if code_match else get_last_order_code(conversation_id)

    if not code:
        # Sin codigo explicito ni cacheado: se usa el pedido PENDING mas
        # reciente del cliente (es el que tiene un cobro vivo).
        code = await _latest_pending_order_code(
            tenant_id, http_client, customer_phone, customer_id, conversation_id
        )
    if not code:
        return None

    try:
        result = await execute_tool(
            "get_order",
            {"order_number": code},
            tenant_id,
            http_client,
            customer_phone,
            None,
            conversation_id,
            tenant_tz=tenant_tz,
        )
    except Exception:
        logger.warning("payment link lookup failed", exc_info=True)
        return None

    data = result.get("result") or {}
    if not isinstance(data, dict) or not data.get("done"):
        return None

    # get_order devuelve {"done":true,"order":{...}}: las instrucciones viven
    # dentro de `order`, no en la raiz.
    order = data.get("order") if isinstance(data.get("order"), dict) else {}
    instructions = order.get("payment_instructions") or data.get("payment_instructions") or []
    if not isinstance(instructions, list):
        return None

    link_line = next((str(l) for l in instructions if "http" in str(l).lower()), None)
    if not link_line:
        return None

    # El cliente avisa que el enlace caducó: se regenera sobre el MISMO pago
    # (SyPago emite un transaction_id nuevo) y se responde con el fresco.
    if _LINK_EXPIRED_RE.search(text):
        refreshed = await _refresh_payment_link(
            tenant_id, http_client, code, order.get("payment_id")
        )
        if refreshed:
            return _shortcut_response(refreshed, conversation_id)
        return None

    lines = [f"💳 Para pagar tu pedido {code}:", link_line]
    extra = [str(l) for l in instructions if "http" not in str(l).lower()]
    if extra:
        lines.append("")
        lines.extend(extra)
    lines.append("")
    lines.append("Cuando pagues, envíame la referencia o el comprobante por este chat.")

    return _shortcut_response("\n".join(lines), conversation_id)


async def _try_payment_methods_info(
    message: str,
    tenant_id: str,
    business_model: str,
    http_client: httpx.AsyncClient,
    conversation_id: str | None,
    reminder_pending: bool = False,
) -> dict | None:
    """Shortcut determinista: el cliente pregunta CÓMO PAGAR por WhatsApp.

    Responde con los métodos REALES del negocio (cuentas de tenants.config.
    payment_methods) desde Laravel — sin LLM, sin inventar nada, con cache de
    la configuración (la misma TTL de slots). Si el negocio no tiene métodos
    configurados NO dispara (fail-open para que el LLM pida aclaración).

    Buena práctica (razón de existir): es la única forma del cliente de
    ver las cuentas SIN cita ni pedido activo en curso (con cita/pedido el
    pago llega en las instrucciones del motor de seña)."""
    if reminder_pending:
        return None
    text = (message or "").strip()
    if not text or not _PAYMENT_INFO_QUERY_RE.search(text):
        return None
    # Si el mensaje es claramente una COMPRA (lleva datos de checkout: entrega,
    # nombre del cliente, verbo de compra con producto), NO secuestrar con
    # info de métodos de pago: el flujo de checkout determinista debe correr y
    # es el que muestra el enlace de pago (Sypago) y las instrucciones reales.
    if _LOOKS_LIKE_CHECKOUT.search(text):
        return None
    # El cliente con carrito listo está en flujo de compra: NO secuestrar con
    # una respuesta informativa (su flujo es el checkout determinista).
    try:
        from .tools import get_cart_cache  # evita import cíclico al inicio

        cart = get_cart_cache(conversation_id)
    except Exception:
        cart = None
    if cart and (cart.get("items") or cart.get("customer_ready")):
        return None

    try:
        resp = await http_client.get(
            f"/tenants/{tenant_id}/payment-methods", timeout=12.0
        )
    except Exception as exc:
        logger.warning("payment-methods info falló (%s), se deja al LLM", exc)
        return None
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    instructions = data.get("instructions") or []
    if not instructions:
        return None

    business_name = str(data.get("business_name") or "el negocio")
    lines = "\n".join(f"• {line}" for line in instructions)
    return _shortcut_response(
        f"💳 *Estos son los métodos de pago de {business_name}:*\n{lines}\n\n"
        "Cuando pagues, envíame la referencia (o los últimos 6 dígitos si es por Pago Móvil) "
        "para registrar tu pago. ¿Algo más?",
        conversation_id,
    )


async def _try_services_info(
    message: str,
    tenant_id: str,
    business_model: str,
    http_client: httpx.AsyncClient,
    conversation_id: str | None,
    reminder_pending: bool = False,
) -> dict | None:
    """Shortcut determinista: el cliente pregunta QUÉ SERVICIOS ofrece el
    negocio (citas). Responde con los servicios REALES del negocio desde
    Laravel (GET /tenants/{id}/services + /staff) — sin LLM, sin inventar nada.

    Solo aplica a business_model services y hybrid. En retail la consulta de
    "qué ofrecen" es catálogo de productos y la maneja el LLM con search_catalog
    (o _try_big_catalog_redirect si el catálogo es grande)."""
    if reminder_pending:
        return None
    if business_model not in ("services", "hybrid"):
        return None
    text = (message or "").strip()
    if not text or not _SERVICES_INFO_QUERY_RE.search(text):
        return None
    # Defensa en profundidad: si el cliente pide explícitamente agendar una
    # cita (no solo consultar qué servicios hay), dejar que el flujo de booking
    # procese el mensaje en vez de devolver la lista de servicios.
    if _is_booking_request(text):
        return None
    # No secuestrar si hay flujo de compra activo (carrito con ítems)
    try:
        from .tools import get_cart_cache  # evita import cíclico al inicio

        cart = get_cart_cache(conversation_id)
    except Exception:
        cart = None
    if cart and (cart.get("items") or cart.get("customer_ready")):
        return None

    try:
        services_resp = await http_client.get(
            f"/tenants/{tenant_id}/services", timeout=12.0
        )
        staff_resp = await http_client.get(
            f"/tenants/{tenant_id}/staff", timeout=12.0
        )
    except Exception as exc:
        logger.warning("services info falló (%s), se deja al LLM", exc)
        return None
    if services_resp.status_code != 200:
        return None
    try:
        services_data = services_resp.json()
    except Exception:
        return None
    services = _extract_list(services_data, "services")
    if not services:
        return None
    staff = _extract_list(
        staff_resp.json() if staff_resp.status_code == 200 else {}, "staff"
    )

    lines = []
    for s in services:
        name = s.get("name") or "Servicio"
        price = s.get("price")
        dur = s.get("duration_minutes")
        price_str = f" — ${_as_float(price, 0):.2f}" if price is not None else ""
        dur_str = f" · ⏱️ {dur} min" if dur is not None else ""
        lines.append(f"• {name}{price_str}{dur_str}")
    services_list = "\n".join(lines)

    staff_list = ""
    if staff:
        staff_lines = [
            f"• {st.get('name') or 'Profesional'}" for st in staff
        ]
        staff_list = "\n👥 *Profesionales:*\n" + "\n".join(staff_lines)

    reply = (
        f"📋 *Servicios disponibles:*\n{services_list}{staff_list}\n\n"
        "¿Te interesa alguno? Dime el nombre y te veo los horarios "
        "disponibles para agendar. 📅"
    )
    return _shortcut_response(reply, conversation_id)


async def _try_faq_rag(
    message: str | None,
    tenant_id: str,
    conversation_id: str | None,
    settings: Settings,
) -> dict | None:
    """CASO-10 — busca la mejor FAQ del tenant para este mensaje.

    Devuelve:
      - {"action": "direct", "sim": float, "faq_id": int,
         "reply": dict} → respuesta final lista para enviar (sin LLM).
      - {"action": "context", "sim": float, "faq_id": int,
         "entry": {"question", "answer"}} → inyectar FAQ_CONTEXT en el prompt.
      - None → no aplica (flujo normal).
    """
    text = (message or "").strip()
    if not text:
        return None

    # Las preguntas de CATÁLOGO DE SERVICIOS que el sistema responde con datos
    # reales no deben caer en la KB: la FAQ del seed es genérica ("Puedes ver
    # nuestros servicios y precios en el catálogo…") y con sim 0.92
    # cortocircuitaba al atajo determinista, dejando la respuesta sin datos.
    # Bug en vivo 15-nov: "que sevicios tienes" (con error de tipeo) → FAQ 92
    # sim=0.925 → respuesta genérica en vez de la lista real de servicios.
    if _SERVICES_INFO_QUERY_RE.search(text):
        return None

    try:
        from psycopg.rows import dict_row

        async with await psycopg.AsyncConnection.connect(
            settings.db_dsn, row_factory=dict_row, autocommit=True
        ) as conn:
            # Fail-fast: tenant sin KB activa (con vector) → no pagamos una
            # llamada de embedding por mensaje de un mero saludo/cambio de tema.
            has_kb = await conn.execute(
                "SELECT 1 FROM faq_embeddings fv "
                "JOIN faq_entries fe ON fe.id = fv.faq_entry_id "
                "WHERE fe.tenant_id = %(tenant_id)s "
                "AND fe.is_active = true AND fv.embedding IS NOT NULL "
                "LIMIT 1",
                {"tenant_id": tenant_id},
            )
            if await has_kb.fetchone() is None:
                return None

            # D5 — Pre-check de TEXTO normalizado (casefold, sin tildes ni
            # puntuación) contra las preguntas de la KB: en WhatsApp casi
            # nadie tilda y esas variantes caían bajo el umbral semántico
            # (evidencia real 2026-10-17: "cual es tu horario de atencion"
            # → sim 0.786 < 0.85 → LLM). Con texto normalizado el ratio
            # difuso captura el caso y responde textual SIN embedding ni LLM.
            cur = await conn.execute(
                "SELECT fe.id AS str_faq_id, fe.question, fe.answer "
                "FROM faq_entries fe "
                "WHERE fe.tenant_id = %(tenant_id)s AND fe.is_active = true "
                "ORDER BY fe.id LIMIT 1000",
                {"tenant_id": tenant_id},
            )
            str_rows = await cur.fetchall()
            norm_msg = normalize_faq_text(text)
            best_ratio, best_row = 0.0, None
            for str_row in str_rows or []:
                ratio = SequenceMatcher(
                    None, norm_msg, normalize_faq_text(str_row["question"])
                ).ratio()
                if ratio > best_ratio:
                    best_ratio, best_row = ratio, str_row
            if best_row is not None and best_ratio >= _FAQ_STR_DIRECT:
                return {
                    "action": "direct",
                    "sim": float(best_ratio),
                    "faq_id": best_row["str_faq_id"],
                    "reply": _shortcut_response(best_row["answer"], conversation_id),
                    "via": "str",
                }

            # Embedding del QUERY NORMALIZADO: el importador embedea las
            # preguntas de la KB ya normalizadas (mismo espacio vectorial en
            # ambos lados), con el modelo por defecto (settings
            # gemini_embedding_model), agnóstico del LLM del tenant.
            query_vec = await generate_embedding(
                norm_msg or text, settings, task_type="RETRIEVAL_QUERY"
            )
            if not query_vec:
                return None

            cur = await conn.execute(
                """
                SELECT fe.id AS faq_id, fe.question, fe.answer,
                       1 - (fv.embedding <=> %(embedding)s::vector) AS similarity
                  FROM faq_embeddings fv
                  JOIN faq_entries fe ON fe.id = fv.faq_entry_id
                 WHERE fe.tenant_id = %(tenant_id)s
                   AND fe.is_active = true
                   AND fv.embedding IS NOT NULL
                 ORDER BY fv.embedding <=> %(embedding)s::vector
                 LIMIT 1
                """,
                {"tenant_id": tenant_id, "embedding": str(query_vec)},
            )
            row = await cur.fetchone()
    except Exception:
        logger.warning("FAQ RAG interceptor failed (fail-open)", exc_info=True)
        return None

    if not row:
        return None

    sim = float(row.get("similarity") or 0.0)
    if sim >= _FAQ_SIM_DIRECT:
        return {
            "action": "direct",
            "sim": sim,
            "faq_id": row["faq_id"],
            "reply": _shortcut_response(row["answer"], conversation_id),
            "via": "embedding",
        }

    if sim >= _FAQ_SIM_CONTEXT:
        return {
            "action": "context",
            "sim": sim,
            "faq_id": row["faq_id"],
            "entry": {"question": row["question"], "answer": row["answer"]},
        }

    return None


async def _process_impl(
    message: str,
    tenant_id: str,
    customer_id: str | None,
    customer_phone: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    reminder_pending: bool,
    config: dict,
    settings: Settings,
    http_client: httpx.AsyncClient,
    reminder_appointment_id: str | None = None,
) -> dict[str, Any]:
    # Provider resolution — CRÍTICO: si la BD configuró un modelo vía
    # llm_model_id, la config de la BD es la fuente de verdad (provider_name +
    # model_name del JOIN). _detect_provider_from_env() SOLO aplica como
    # fallback cuando NO existe llm_model_id (legacy / sin provider asignado).
    # NO romper este orden: el tier gratuito de OpenCode (big-pickle) bloquea
    # llamadas fuera del CLI, forzando el modelo de BD (p.ej. Gemini).
    if not config.get("llm_model_id"):
        _provider, _api_key = _detect_provider_from_env()
        if _provider and _provider != config.get("provider_name", "gemini"):
            config["provider_name"] = _provider
            config["resolved_api_key"] = _api_key or config.get("resolved_api_key")

    business_model = _business_model(config)
    # Particionador del prompt: el núcleo estable va primero (candidato a caché
    # de prefijo del proveedor) y la cola volátil (fecha, Nivel A/B, teléfono)
    # al final — el hash del core alimenta la key derivada, nunca IDs persistidos.
    # Si el admin definió `system_prompt_override`, ESE es el núcleo (se respeta
    # tal cual); la cola volátil (fecha/teléfono) se sigue anexando para no perder
    # el ancla temporal ni el contexto del cliente.
    if config.get("system_prompt_override"):
        stable_prompt_core = config["system_prompt_override"]
    else:
        stable_prompt_core = _build_stable_prompt_core(config)

    # GeoLub (inteligencia de mercado): SOLO tenants del allowlist. El bloque
    # de prompt se antepone a la cola volátil sin tocar el núcleo estable:
    # el hash del core (que alimenta la key derivada) permanece intacto.
    geolub_on = geolub_enabled_for_tenant(settings, tenant_id)
    geolub_block = _GEOLUB_PROMPT_BLOCK if geolub_on else ""

    system_prompt = (
        stable_prompt_core
        + geolub_block
        + _build_volatile_prompt_tail(config, customer_phone)
    )

    # Handoff a humano: detección temprana sin gastar tokens
    if not reminder_pending and _detect_human_handoff(message):
        logger.info(
            "HUMAN_HANDOFF route=human_handoff tenant=%s conv=%s sin_LLM=True",
            tenant_id,
            conversation_id,
        )
        try:
            await _notify_adapter_handoff(
                tenant_id,
                {
                    "event_type": "human_handoff_requested",
                    "customer_phone": customer_phone,
                    "customer_id": customer_id,
                    "conversation_id": conversation_id,
                    "last_message": message,
                    "business_model": business_model,
                },
                http_client,
            )
        except Exception:
            pass
        return {
            "reply": "Entendido. He notificado a nuestro equipo de soporte para que un asesor humano te atienda por este medio a la brevedad. Por favor espera un momento.",
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Router determinista de PLANES (solo business_model=services con catálogo
    # de planes parseable en el override, p.ej. cz-studio). Hidrata el plan
    # acordado y lo actualiza solo ante elección explícita o conteo de productos;
    # rubro/"demo" nunca lo pisan. El bloque vinculante se inyecta en la cola
    # volátil más abajo (si el turno no lo resuelve un atajo).
    plan_state = await _prepare_plan_turn_state(
        message=message,
        tenant_id=tenant_id,
        business_model=business_model,
        conversation_id=conversation_id,
        customer_phone=customer_phone,
        context=context,
        config=config,
        settings=settings,
        reminder_pending=reminder_pending,
    )
    selected_plan = plan_state.selected if plan_state is not None else None
    plan_prompt_section = (
        build_plan_state_prompt_section(selected_plan)
        if selected_plan is not None
        else ""
    )

    # Intención de COMPRA de plan (solo servicios digitales): el cliente decide
    # contratar → handoff inmediato al dueño con el plan en el payload (bug
    # detectado 19-dic: "quiero comprar el plan starter" no disparaba nada y
    # la conversación moría sin trazabilidad).
    if (
        business_model == "services"
        and not reminder_pending
        and (
            _detect_plan_purchase(message)
            or is_selected_plan_purchase(message, selected_plan)
        )
    ):
        catalog = plan_state.catalog if plan_state else None
        plan = (
            _plan_name_of(message, catalog)
            or (selected_plan.name.lower() if selected_plan is not None else "")
            or "no especificado"
        )
        logger.info(
            "PLAN_PURCHASE route=handoff tenant=%s conv=%s plan=%s sin_LLM=True",
            tenant_id, conversation_id, plan,
        )
        try:
            await _notify_adapter_handoff(
                tenant_id,
                {
                    "event_type": "plan_purchase_requested",
                    "customer_phone": customer_phone,
                    "customer_id": customer_id,
                    "conversation_id": conversation_id,
                    "last_message": message,
                    "plan": plan,
                    "plan_key": selected_plan.key if selected_plan is not None else plan,
                    "business_model": business_model,
                },
                http_client,
            )
        except Exception:
            pass
        return {
            "reply": (
                f"¡Excelente elección! He notificado a nuestro equipo para que "
                f"continúe personalmente la contratación del plan {plan.capitalize()} "
                f"por este mismo chat. En unos momentos te escribe para "
                f"confirmar tus datos y coordinar todo."
            ),
            "tool_calls": [],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "empty_response": False,
            "order_completed": False,
            "booking_success": False,
            "reminder_action": None,
        }

    # Atajos deterministas del funnel de planes: demo con plan acordado,
    # conteo de productos (recomendación/upgrade) y elección explícita. Van
    # ANTES de los shortcuts generales/FAQ/LLM para que una FAQ de "demo" o el
    # modelo no reabran la comparación de planes.
    plan_reply, plan_route = await _try_plan_shortcut(
        message=message,
        plan_state=plan_state,
        tenant_id=tenant_id,
        business_model=business_model,
        conversation_id=conversation_id,
        customer_id=customer_id,
        customer_phone=customer_phone,
        http_client=http_client,
    )
    if plan_reply is not None:
        logger.info(
            "AHORRO_TOKEN route=%s tenant=%s conv=%s plan=%s sin_LLM=True",
            plan_route or "plan_router",
            tenant_id,
            conversation_id,
            selected_plan.key if selected_plan is not None else "none",
        )
        return plan_reply

    # Fresh Start: las tools expuestas al LLM las decide SOLO el business_model
    # del tenant (columna de BD), nunca el contenido del mensaje del cliente.
    # Las tools de mercado se añaden aparte, por allowlist (R1) y de forma
    # ortogonal al modelo de negocio.
    tools = schemas_for_business_model(business_model, geolub_enabled=geolub_on)

    # Bloqueo de transición Cita→Venta: si el cliente acaba de responder con un
    # número de la lista de horarios que YA mostró check_availability, la cita
    # es OBLIGATORIA (el número responde a esa lista). En ese estado las tools
    # retail quedan OCULTAS (BOOKING-GUARD) y el atajo de reserva se fuerza,
    # aunque haya un carrito/catálogo activo: PROHIBIDO saltar a la venta con
    # una reserva pendiente. Un mensaje de compra explícito ("3 unidades del
    # filtro") NUNCA es slot (ver _slot_selection_pending).
    slot_pending = _slot_selection_pending(
        business_model, conversation_id, tenant_id, message, reminder_pending,
        context=context,
    )

    retail_locked = _retail_flow_locked(business_model, conversation_id, message)
    if slot_pending:
        # La reserva pendiente gana sobre el aislamiento de venta: agenda SOLO
        # (cubre hybrid con carrito activo). Las tools de mercado se mantienen
        # por allowlist: son de solo lectura y no interfieren en el flujo.
        tools = schemas_for_business_model("services", geolub_enabled=geolub_on)
        retail_locked = False
        logger.info(
            "Slot pending (conv=%s): reservation obligatory, catalog tools hidden — no transition to sale",
            conversation_id,
        )
    elif retail_locked:
        tools = schemas_for_business_model("retail", geolub_enabled=geolub_on)
        logger.info(
            "Retail flow isolated (conv=%s): agenda tools hidden from LLM",
            conversation_id,
        )

    logger.info(
        "business_model=%s tools=%d retail_locked=%s",
        business_model, len(tools[0].get("function_declarations", [])), retail_locked,
    )

    # Saludo limpio: rompe el sticky de reserva/venta. Un simple "hola" NO debe
    # retomar la disponibilidad de un flujo anterior (bug reportado: "hola" →
    # "tenemos disponibilidad mañana a las 10:00 AM" por el contexto de reserva
    # de la noche previa). Se responden saludo neutro y se limpian los caches de
    # slots/carrito para que el siguiente mensaje arranque de cero. No aplica en
    # flujo de recordatorio (a la espera de CONFIRM/RESCHEDULE/CANCEL).
    # Si el cliente respondio a "¿seguimos con tu carrito?": 'sí' conserva los
    # ítems y 'no' los vacía. Cualquier otra cosa se procesa normal.
    if not reminder_pending and _pending_greeting_cart(conversation_id):
        _clear_greeting_cart(conversation_id)
        if _NEGATION_RE.match((message or "").strip()):
            empty_cart_cache(conversation_id)
            clear_checkout_state(conversation_id)
            logger.info("Clean greeting: cliente declino seguir con el carrito -> vaciado")
            return _shortcut_response(
                "Listo, vacié tu carrito. ¿Qué te gustaría agregar ahora?",
                conversation_id,
            )
        if re.match(r"^\s*(?:s[ií]|s[eé]|dale|ok|okay|claro|listo|si\s*por\s*favor|contin[uú]a|seguir)\b",
                     (message or "").strip(), re.IGNORECASE):
            logger.info("Clean greeting: cliente confirmo seguir con el carrito")
            return _shortcut_response(
                _cart_summary_text(conversation_id)
                + "\n\n¿Deseas agregar algo más o procedemos a procesar el pedido?",
                conversation_id,
            )

    if not reminder_pending and _is_clean_greeting(message) and not config.get("system_prompt_override"):
        # ¿Hay carrito con ítems? Se pregunta antes de limpiar (opcion 3): un
        # 'hola' no debe borrar una compra en curso.
        if _cart_items(conversation_id):
            _mark_greeting_cart(conversation_id)
            logger.info(
                "AHORRO_TOKEN route=clean_greeting_cart conv=%s tenant=%s sin_LLM=True",
                conversation_id, tenant_id,
            )
            return _shortcut_response(
                "¡Hola! 👋 " + _cart_summary_text(conversation_id)
                + "\n\n¿Quieres seguir con este carrito o empezamos de nuevo?",
                conversation_id,
            )

        logger.info("AHORRO_TOKEN route=clean_greeting conv=%s tenant=%s sin_LLM=True", conversation_id, tenant_id)
        logger.info(
            "Clean greeting '%s' from %s: clearing booking/retail sticky for conv %s",
            message.strip(), customer_phone, conversation_id,
        )
        clear_agent_caches(conversation_id)
        return {
            "reply": "¡Hola! ¿En qué puedo ayudarte?",
            "tool_calls": [],
            "conversation_id": conversation_id,
        }

    # REAGENDAMIENTO EN CURSO: si el cliente pide mover una cita, se fija el
    # objetivo (cita real) para que el guard del loop impida que create_appointment
    # la duplique. Es global: aplica a cualquier tenant y cliente.
    if not reminder_pending and business_model in ("services", "hybrid"):
        try:
            await _remember_reschedule_target(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                conversation_id=conversation_id,
                http_client=http_client,
            )
        except Exception:
            logger.warning("remember_reschedule_target failed", exc_info=True)

    # Gestión determinista de pedidos por código ORD-XXXX: cualquier mensaje que
    # mencione un código de pedido se gestiona aquí (consultar estado o cancelar
    # un PENDING; rechazo amable si PAID/LOCKED/CANCELLED) ANTES del checkout
    # trigger/carrito — un mensaje con ORD nunca debe caer a checkout_order ni
    # a add_to_cart aunque haya carrito activo. Cliente biz: el ORD code es
    # señal inequívoca de gestión de pedido ya existente.
    if (
        not reminder_pending
        and not slot_pending
        and business_model in ("retail", "hybrid")
    ):
        try:
            order_manage = await _try_direct_order_manage(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                conversation_id=conversation_id,
                business_model=business_model,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct order manage failed", exc_info=True)
            order_manage = None
        if order_manage is not None:
            logger.info(
                "AHORRO_TOKEN route=direct_order_manage tenant=%s conv=%s "
                "sin_LLM=True",
                tenant_id, conversation_id,
            )
            return order_manage

    # Flujo de PRODUCTO PENDIENTE (oferta de la vitrina pública / chat): si el
    # cliente pregunta por UN producto concreto (patrón del botón de la vitrina
    # "Me interesa el producto X (precio). ¿Está disponible?") se captura el
    # producto REAL y un "sí" posterior lo agrega al carrito DIRECTO — con 500
    # productos el LLM re-listaba TODO el catálogo en ambos pasos. Corre ANTES
    # del checkout trigger: un "sí" mientras hay producto pendiente AGREGAR es
    # la prioridad (producto), no confirmación/cierre de un pedido en curso.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("retail", "hybrid")
        and not _is_booking_request(message)
    ):
        try:
            pending_flow = await _try_pending_product_flow(
                message=message,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                http_client=http_client,
            )
        except Exception:
            logger.warning("Pending product flow failed", exc_info=True)
            pending_flow = None
        if pending_flow is not None:
            logger.info(
                "AHORRO_TOKEN route=pending_product_flow tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return pending_flow

    # Link de pago de un pedido PENDING (pasarela online). Va ANTES del checkout
    # para que "dame el link de pago" responda con el enlace del pedido y no
    # con el carrito o con instrucciones genericas de Pago Movil.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("retail", "hybrid")
    ):
        try:
            pay_link = await _try_payment_link_for_order(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                conversation_id=conversation_id,
                http_client=http_client,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                customer_id=customer_id,
            )
        except Exception:
            logger.warning("payment link failed", exc_info=True)
            pay_link = None
        if pay_link is not None:
            logger.info(
                "AHORRO_TOKEN route=payment_link tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return pay_link

    # Quitar un producto del carrito: el cliente pide sacarlo ("quita el x922").
    # Sin esta salida, un carrito con un producto sin stock quedaba atascado.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("retail", "hybrid")
    ):
        try:
            removed = await _try_remove_from_cart(
                message=message,
                conversation_id=conversation_id,
                tenant_id=tenant_id,
                tenant_tz=config.get("tenant_timezone") or "UTC",
            )
        except Exception:
            logger.warning("remove from cart failed", exc_info=True)
            removed = None
        if removed is not None:
            logger.info(
                "AHORRO_TOKEN route=remove_from_cart tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return removed

    # Vaciar el carrito: el cliente lo pide explícitamente ("vacia el carrito").
    # Va ANTES del checkout para que la frase no se lea como un nombre.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("retail", "hybrid")
    ):
        try:
            cleared = _try_clear_cart(message, conversation_id)
        except Exception:
            logger.warning("clear cart failed", exc_info=True)
            cleared = None
        if cleared is not None:
            logger.info(
                "AHORRO_TOKEN route=clear_cart tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return cleared

    # CATALOGO: listado determinista (productos numerados + combos aparte).
    if not reminder_pending and not slot_pending and business_model in ("retail", "hybrid"):
        _cat = await _catalog_shortcut(message, conversation_id, tenant_id, http_client)
        if _cat is not None:
            logger.info("AHORRO_TOKEN route=catalog_list conv=%s tenant=%s sin_LLM=True", conversation_id, tenant_id)
            return _cat

    # COMBOS: el cliente pregunta por ellos -> lista numerada 1..N cacheada
    # para que '1' agregue el primer combo (sin caer al LLM).
    if not reminder_pending and not slot_pending and business_model in ("retail", "hybrid"):
        _cb = _combo_list_shortcut(message, conversation_id, tenant_id)
        if _cb is not None:
            logger.info("AHORRO_TOKEN route=combo_list conv=%s tenant=%s sin_LLM=True", conversation_id, tenant_id)
            return _cb

    # FILTROS vs ACEITE: un pedido de filtro no debe caer en la asesoria de aceite.
    if not reminder_pending and not slot_pending and business_model in ("retail", "hybrid"):
        _flt = await _filter_shortcut(message, conversation_id, tenant_id, http_client)
        if _flt is not None:
            logger.info("AHORRO_TOKEN route=filter_list conv=%s tenant=%s sin_LLM=True", conversation_id, tenant_id)
            return _flt

    # ASESORÍA DE ACEITE: si pide "aceite" sin viscosidad, se pregunta antes de
    # listar (evita vender el aceite equivocado). Solo retail/hybrid.
    if not reminder_pending and not slot_pending and business_model in ("retail", "hybrid"):
        _oil = _oil_advice_shortcut(message, conversation_id)
        if _oil is not None:
            logger.info(
                "AHORRO_TOKEN route=oil_advice conv=%s tenant=%s sin_LLM=True",
                conversation_id, tenant_id,
            )
            return _oil

    # Checkout Trigger (persistencia del carrito): si el cliente tiene ítems en
    # el carrito y confirma el cierre ("confirmar", "proceder", "finalizar",
    # "listo"), checkout_order se ejecuta DIRECTO sin LLM — nunca se relista el
    # catálogo ni se reinicia la venta. No aplica con reserva pendiente (la
    # cita gana) ni en flujo de recordatorio.
    if (
        not slot_pending
        and not reminder_pending
        and not _is_booking_request(message)
        and business_model in ("retail", "hybrid")
    ):
        try:
            checkout = await _try_checkout_confirmation(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                context=context,
                conversation_id=conversation_id,
                business_model=business_model,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                http_client=http_client,
                reminder_pending=reminder_pending,
                slot_pending=slot_pending,
                tenant_config=config,
            )
        except Exception:
            logger.warning("Checkout confirmation failed", exc_info=True)
            checkout = None
        if checkout is not None:
            logger.info(
                "AHORRO_TOKEN route=checkout_confirmation tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return checkout

    # Shortcut determinista de selección de PRODUCTOS por opción: si el cliente
    # elige productos por número ("opción 1", "opción 3") con cantidades
    # ("3 de la opción 1, 1 de la opción 3"), se ejecuta add_to_cart DIRECTAMENTE
    # mapeando cada índice contra el catálogo REAL cacheado de la conversación
    # (el resultado del último search_catalog). Elimina el bug del LLM que
    # desalineaba índices numéricos y mandaba a add_to_cart el producto
    # equivocado del catálogo listado. No aplica en flujo de recordatorio ni con
    # reserva de slot pendiente (slot_pending).
    if (
        not slot_pending
        and business_model in ("retail", "hybrid")
        and not reminder_pending
        and not _is_booking_request(message)
    ):
        try:
            direct_cart = await _try_direct_cart_selection(
                message=message,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct cart selection failed", exc_info=True)
            direct_cart = None
        if direct_cart is not None:
            logger.info(
                "AHORRO_TOKEN route=direct_cart_selection tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return direct_cart

    # Shortcut determinista de selección de slot: si el cliente responde con un
    # número/ordinal de la lista de check_availability ("1", "opción 2", "el 1
    # carlos"), agenda directo con el slot exacto del cache, SIN pasar por el
    # LLM. Elimina el bucle infinito del flujo de reserva (el modelo no mapeaba
    # respuestas cortas a un datetime_start válido y el Slot Guard rechazaba la
    # llamada, volviendo a listar horarios). Con slot_pending la cita es de
    # OBLIGATORIA ejecución (force_slot): el aislamiento retail no aplica.
    if business_model in ("services", "hybrid") and not reminder_pending and (not retail_locked or slot_pending):
        try:
            direct = await _try_direct_book(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                context=context,
                conversation_id=conversation_id,
                business_model=business_model,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                http_client=http_client,
                reminder_pending=reminder_pending,
                force_slot=slot_pending,
            )
        except Exception:
            logger.warning("Direct book attempt failed", exc_info=True)
            direct = None
        if direct is not None:
            logger.info(
                "AHORRO_TOKEN route=direct_book tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return direct

    # Cambiar servicio de cita existente (services/hybrid): detecta mensajes
    # como "cambiar mi cita 555123 a Limpieza Dental" y ejecuta el cambio
    # directamente vía BookingService sin pasar por el LLM.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("services", "hybrid")
    ):
        try:
            change_service_result = await _try_change_appointment_service(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                conversation_id=conversation_id,
                business_model=business_model,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct change service failed", exc_info=True)
            change_service_result = None
        if change_service_result is not None:
            logger.info(
                "AHORRO_TOKEN route=direct_change_service tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return change_service_result

    # Gestión directa de citas (services/hybrid): consultar citas por código
    # (ej. "cita 273636", "código de cita: 273636") o listar las citas del
    # cliente ("mis citas", "quien atiende mi cita"). Permite al cliente
    # verificar su cita recién agendada sin pasar por el LLM.
    if (
        not slot_pending
        and not reminder_pending
        and business_model in ("services", "hybrid")
    ):
        try:
            appt_manage = await _try_direct_appointment_manage(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                conversation_id=conversation_id,
                business_model=business_model,
                tenant_tz=config.get("tenant_timezone") or "UTC",
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct appointment manage failed", exc_info=True)
            appt_manage = None
        if appt_manage is not None:
            logger.info(
                "AHORRO_TOKEN route=direct_appointment_manage tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return appt_manage

    # Motor local global (CASO-06 Fase 2 + órdenes retail 01-oct): el confirm
    # corre para TODOS los rubros. En servicios/hybrid la referencia aterriza
    # en la última cita PENDING_PAYMENT; en retail laravel la rutea al pedido
    # via (tenant, teléfono). Bare-digits "231456" = intent descubierto por el
    # flujo recién cerrado; si no hay pago abierto → el shortcut devuelve None.
    if (
        not slot_pending
        and not reminder_pending
        and not retail_locked
    ):
        try:
            payment_confirm = await _try_payment_confirm(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                conversation_id=conversation_id,
                business_model=business_model,
                http_client=http_client,
                reminder_pending=reminder_pending,
            )
        except Exception:
            logger.warning("Payment confirm attempt failed", exc_info=True)
            payment_confirm = None
        if payment_confirm is not None:
            logger.info(
                "AHORRO_TOKEN route=payment_confirm tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return payment_confirm

    # Catálogo grande (Nivel A): si el tenant supera el umbral de productos
    # activos y el cliente pregunta por el catálogo COMPLETO de forma genérica
    # ("qué venden", "qué productos tienen", "catálogo"), se deriva a la URL
    # pública de la vitrina web en lugar de listar cientos de productos en el
    # chat. NO aplica con reserva de slot pendiente (la cita gana), en flujo de
    # recordatorio, ni si ya hay catálogo/carrito cacheado (venta en curso, los
    # atajos numéricos de selección lo necesitan).
    if (
        not slot_pending
        and business_model in ("retail", "hybrid")
        and not reminder_pending
    ):
        try:
            big_catalog = await _try_big_catalog_redirect(
                message=message,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                business_model=business_model,
                config=config,
                reminder_pending=reminder_pending,
            )
        except Exception:
            logger.warning("Big catalog redirect failed", exc_info=True)
            big_catalog = None
        if big_catalog is not None:
            logger.info(
                "AHORRO_TOKEN route=big_catalog_redirect tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return big_catalog

    # ------------------------------------------------------------------
    # Ola A — atajos informativos/sociales deterministas (sin LLM): precio de
    # catálogo cacheado, "¿qué puedes hacer?", "¿quién eres?", gracias/despedidas,
    # estatus de pedido sin código y guía de onboarding. Solo en terreno neutral:
    # opinión de slot pendiente, recordatorio, producto pendiente, checkout
    # incompleto o carrito activo siguen su flujo transaccional (NUNCA se cortan).
    # ------------------------------------------------------------------
    if not slot_pending and not reminder_pending:
        try:
            wave_a = _try_wave_a_shortcuts(
                message=message,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                business_model=business_model,
                config=config,
            )
        except Exception:
            logger.warning("Wave A shortcuts failed", exc_info=True)
            wave_a = None
        if wave_a is not None:
            faq_reply, faq_route = wave_a
            logger.info(
                "AHORRO_TOKEN route=%s tenant=%s conv=%s sin_LLM=True",
                faq_route, tenant_id, conversation_id,
            )
            return faq_reply

    # Métodos de pago del negocio (01-oct): "¿cómo les pago?" → responde con
    # las cuentas REALES del tenant (tenants.config.payment_methods) vía el
    # endpoint /tenants/{id}/payment-methods, sin LLM. No roba el checkout de
    # compra activa (carrito) ni flujos transaccionales.
    if not slot_pending and not reminder_pending:
        try:
            pay_info = await _try_payment_methods_info(
                message=message,
                tenant_id=tenant_id,
                business_model=business_model,
                http_client=http_client,
                conversation_id=conversation_id,
                reminder_pending=reminder_pending,
            )
        except Exception:
            logger.warning("payment-methods shortcut failed (fail-open)", exc_info=True)
            pay_info = None
        if pay_info is not None:
            logger.info(
                "AHORRO_TOKEN route=payment_methods_info tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return pay_info

    # Servicios del negocio (citas): "¿qué servicios ofrecen?" → responde con
    # los servicios REALES de Laravel sin LLM. Solo services/hybrid.
    if not slot_pending and not reminder_pending:
        try:
            services_info = await _try_services_info(
                message=message,
                tenant_id=tenant_id,
                business_model=business_model,
                http_client=http_client,
                conversation_id=conversation_id,
                reminder_pending=reminder_pending,
            )
        except Exception:
            logger.warning("services-info shortcut failed (fail-open)", exc_info=True)
            services_info = None
        if services_info is not None:
            logger.info(
                "AHORRO_TOKEN route=services_info tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return services_info

    # Consulta determinista del carrito: si el cliente pregunta "mi carrito
    # que tiene" (sin intención de compra nueva ni checkout), responde con el
    # carrito completo INCLUYENDO el total, para que el LLM no se lo olvide.
    if not slot_pending and not reminder_pending:
        try:
            cart_query = await _try_cart_query(
                conversation_id=conversation_id,
                message=message,
            )
        except Exception:
            logger.warning("Cart query shortcut failed (fail-open)", exc_info=True)
            cart_query = None
        if cart_query is not None:
            logger.info(
                "AHORRO_TOKEN route=cart_query tenant=%s conv=%s sin_LLM=True",
                tenant_id, conversation_id,
            )
            return cart_query

    # ------------------------------------------------------------------
    # CASO-10 — FAQ RAG por tenant: base de conocimientos (faq_entries +
    # faq_embeddings). Si el mensaje matchea una FAQ con similitud alta
    # (>= 0.85) se responde DIRECTO desde la KB sin tocar el LLM (marcador
    # AHORRO_TOKEN route=faq_direct sin_LLM=True); con similitud media
    # (0.4–0.85) la FAQ entra al prompt como contexto (FAQ_CONTEXT). Fail-open
    # total: cualquier error → el flujo LLM normal continúa. No roba flujos
    # transaccionales (slot/recordatorio pendientes, pedido de reserva explícito,
    # carrito con checkout incompleto o producto pendiente).
    # ------------------------------------------------------------------
    # En retail, las consultas de productos ("que productos vendes",
    # "dame tus productos", etc.) NO deben resolver con el atajo directo
    # de FAQ (que responde genérico) sino dejar que el LLM use
    # search_catalog para mostrar los productos REALES con precio y stock.
    _is_retail_rq = config.get("business_model") == "retail"
    _product_kw_rq = ("producto", "productos", "venden", "vende", "tienen",
                      "tiene", "catalogo", "catálogo", "listado", "vendes")
    _is_product_query_rq = _is_retail_rq and any(
        k in message.lower() for k in _product_kw_rq
    )

    if (
        not slot_pending
        and not reminder_pending
        and not _is_booking_request(message)
        and _neutral_ground(conversation_id)
        and not _is_product_query_rq
    ):
        try:
            faq_rag = await _try_faq_rag(
                message=message,
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                settings=settings,
            )
        except Exception:
            logger.warning("FAQ RAG failed (fail-open)", exc_info=True)
            faq_rag = None
        if faq_rag is not None:
            if faq_rag["action"] == "direct":
                logger.info(
                    "AHORRO_TOKEN route=faq_direct via=%s tenant=%s conv=%s sim=%.3f faq=%s sin_LLM=True",
                    faq_rag.get("via", "embedding"),
                    tenant_id, conversation_id, faq_rag["sim"], faq_rag["faq_id"],
                )
                return faq_rag["reply"]
            # sim media: la FAQ viaja en la COLA volátil del prompt (nunca en el
            # core cacheable del adaptador Gemini) — el LLM responde con apoyo
            # de la KB real, sin inventar.
            system_prompt += _faq_context_section(faq_rag["entry"])
            logger.info(
                "FAQ_CONTEXT tenant=%s conv=%s sim=%.3f faq=%s",
                tenant_id, conversation_id, faq_rag["sim"], faq_rag["faq_id"],
            )

    # El estado del plan va al FINAL de la cola volátil (después de FAQ) para
    # que sea la instrucción más reciente: si el cliente menciona su rubro o
    # pide una demo, el LLM debe mantener el plan acordado y no re-listar la
    # tabla ni recomendar Negocio/Pro.
    if plan_prompt_section:
        system_prompt += plan_prompt_section

    provider_name = (config.get("provider_name") or "gemini").lower()
    model_name = config.get("llm_model_name") or config.get("model_name") or settings.gemini_model
    temperature = float(config.get("temperature", 0.7))
    max_output_tokens = config.get("max_output_tokens", 1024)
    top_p = float(config.get("top_p", 0.95))

    # API key: prioriza la descifrada desde la BD propia del Agent Kit
    # (app/provider_keys.py, cifrado agent:v1:).
    # Fallback: settings.gemini_api_key del .env (legacy / sin provider_id).
    api_key = config.get("resolved_api_key") or settings.gemini_api_key

    try:
        provider = provider_factory(
            provider_name=provider_name,
            api_key=api_key,
            model_name=model_name,
            config={"base_url": _normalize_provider_config(config.get("provider_config")).get("base_url")},
        )
    except NotImplementedProviderException as exc:
        logger.error("Unknown provider '%s', falling back to gemini: %s", provider_name, exc)
        provider = provider_factory("gemini", api_key, model_name)

    # KEY DERIVADA (Piece 3): hash determinista (tenant|provider|modelo|core) —
    # nada de IDs de caché persistidos por tenant. Si el provider soporta caché
    # de prefijo, el adaptador la usa; si no, ignora el hint y pasa plano.
    resolved_provider_name = getattr(provider, "name", None) or provider_name
    cache_hint = {
        "key": _derive_prompt_cache_key(tenant_id, resolved_provider_name, model_name, stable_prompt_core),
        "core": stable_prompt_core,
        "model": model_name,
    }

    tool_calls_trace: list[dict] = []
    final_text = ""
    provider_error: str | None = None

    history: list[dict] = []
    for item in _cap_context(context):
        item = dict(item)
        if item.get("role") in ("assistant", "model"):
            item["role"] = "model"
        history.append(item)

    last_tool_signature = None
    repeated_count = 0
    empty_reply_count = 0
    is_first_iteration = True
    order_completed = False
    booking_success = False
    confirmation_guard_retries = 0
    uuid_leak_retries = 0
    internal_leak_retries = 0
    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = await provider.generate(
                system_prompt=system_prompt,
                tools=tools,
                history=history,
                user_message=message if is_first_iteration else "",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                top_p=top_p,
                cache=cache_hint,
            )
        except Exception as exc:
            provider_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            error_class = type(exc).__name__
            error_text = str(exc).lower()

            if "resourceexhausted" in error_class.lower() or "429" in error_text or "quota" in error_text:
                reply = (
                    "Lo siento, el servicio de IA ha alcanzado el límite de cuota "
                    "gratuita del modelo. El proveedor rechaza nuevas peticiones. "
                    "Espera unos minutos o configura una API key con plan de pago."
                )
            elif "unauthenticated" in error_class.lower() or "401" in error_text or "api_key_invalid" in error_text:
                reply = (
                    "Lo siento, la API key del proveedor de IA no es válida "
                    "o ha expirado. Configúrala en el panel de super-admin "
                    "(Proveedores LLM)."
                )
            elif "notfound" in error_class.lower() or "404" in error_text or "not supported" in error_text:
                reply = (
                    "Lo siento, el modelo seleccionado ya no está disponible. "
                    "Selecciona otro modelo en Configuración del Agente."
                )
            else:
                reply = "Lo siento, el proveedor de IA no está disponible en este momento."

            logger.exception("LLM provider '%s' failed", provider_name)
            return {
                "reply": reply,
                "tool_calls": tool_calls_trace,
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "provider_error": provider_error,
                "empty_response": False,
                "order_completed": order_completed,
                "reminder_action": None,
            }

        # Persistir respuesta en el historial para próximas iteraciones
        if is_first_iteration:
            history.append({"role": "user", "content": message})
            is_first_iteration = False
        if response.text:
            history.append({
                "role": "model",
                "content": response.text,
                "reasoning_content": getattr(response, "reasoning_content", None),
            })

        # Filtrar tool calls mal formados (name vacío, args obligatorios faltantes)
        # y aplicar los GUARDS de datos reales:
        #   - CART GUARD: add_to_cart requiere product_id/price de search_catalog.
        #   - SLOT GUARD: create_appointment/reschedule requieren horarios de
        #     check_availability.
        cart_guard_rejected = False
        slot_guard_rejected = False
        flow_guard_rejected = False
        valid_calls = []
        for tc in (response.tool_calls or []):
            name = tc.get("name")
            args = tc.get("arguments") or {}
            if not name or _missing_required_args(name, args):
                continue
            # FLOW-GUARD: durante una compra activa, ninguna tool de agenda
            # (defensa adicional aunque el schema ya las oculte).
            if retail_locked and name in _BOOKING_TOOL_NAMES:
                logger.warning(
                    "FLOW-GUARD: tool de citas '%s' durante compra activa. Rechazada. args=%r",
                    name, args,
                )
                flow_guard_rejected = True
                continue
            # BOOKING-GUARD: con una reserva de slot PENDIENTE (el cliente
            # eligió número de la lista de check_availability), ninguna tool de
            # venta puede ejecutarse: PROHIBIDO saltar de la cita al catálogo.
            if slot_pending and name in _RETAIL_TOOL_NAMES:
                logger.warning(
                    "BOOKING-GUARD: tool de venta '%s' con reserva pendiente. Rechazada. args=%r",
                    name, args,
                )
                flow_guard_rejected = True
                continue
            if name == "add_to_cart" and _product_kind_mismatch(args, message):
                logger.warning(
                    "PRODUCT-GUARD: add_to_cart de %r con mensaje de %s. Rechazado.",
                    args.get("product_name"), "filtro" if re.search(r"\bfiltros?\b", (message or "").lower()) else "aceite",
                )
                flow_guard_rejected = True
                continue
            if name == "add_to_cart" and not _add_to_cart_args_valid(conversation_id, args):
                logger.warning(
                    "CART-GUARD: add_to_cart con producto/precio no verificado. Rechazado. args=%r",
                    args,
                )
                cart_guard_rejected = True
                continue
            if _slot_guard_rejects(conversation_id, name, args):
                logger.warning(
                    "SLOT-GUARD: %s con horario no real. Rechazado. args=%r", name, args
                )
                slot_guard_rejected = True
                continue
            valid_calls.append(tc)

        # DEDUPE add_to_cart: colapsa duplicados del mismo producto emitidos por
        # el LLM en este turno (evita unidades fantasma en el merge del carrito).
        valid_calls = _dedupe_duplicate_add_to_cart(valid_calls)

        if cart_guard_rejected:
            history.append({"role": "user", "content": (
                "Importante: NO puedes agregar productos al carrito con un product_id "
                "o un price que no venga del catálogo real. Primero usa search_catalog "
                "para buscar el producto y, cuando tengas su resultado, llama add_to_cart "
                "con el product_id y el price EXACTOS que devolvió search_catalog. No "
                "respondas al cliente hasta ejecutar search_catalog."
            )})
            continue

        if flow_guard_rejected:
            if slot_pending:
                corrective = (
                    "Error de flujo: el cliente está eligiendo el NÚMERO de horario "
                    "de la lista de check_availability que ya mostraste (reserva "
                    "pendiente). NO busques productos ni carrito: agenda con "
                    "create_appointment el slot elegido, o vuelve a mencionar la "
                    "disponibilidad con check_availability si el número no es válido."
                )
            else:
                corrective = (
                    "Error de flujo: el cliente está en medio de una COMPRA de producto. "
                    "Continúa la venta con search_catalog → add_to_cart → checkout_order. "
                    "PROHIBIDO mostrar horarios ni agendar/reagendar citas del taller "
                    "mientras la compra esté en curso."
                )
            history.append({"role": "user", "content": corrective})
            continue

        if slot_guard_rejected:
            slots_text = _stored_slots_injection(conversation_id)
            corrective = (
                "Importante: NO puedes agendar ni reagendar con un horario inventado. "
                "Solo se agendan los huecos LIBRES reales. Si no has consultado la "
                "disponibilidad, primero llama check_availability. Horarios reales "
                "conocidos en esta conversación:\n"
                + (slots_text or "(usa check_availability para obtenerlos)")
                + "\nElige UNO exacto de la lista y vuelve a llamar la tool."
            )
            history.append({"role": "user", "content": corrective})
            continue

        # Sin lista recién mostrada y sin servicio nombrado: el modelo NO puede
        # adivinar el servicio (bug real 15-nov: arrastró "Limpieza Dental" de un
        # reagendamiento ya cerrado). Se descarta la llamada y se le obliga a
        # preguntar cuál servicio antes de consultar.
        if any(tc.get("name") == "check_availability" for tc in valid_calls) and _availability_needs_service_choice(message, conversation_id):
            logger.info(
                "SERVICE-ASK: check_availability sin servicio en el mensaje y sin "
                "lista reciente (conv=%s, msg=%r) -> se pide el servicio",
                conversation_id, (message or "")[:80],
            )
            history.append({
                "role": "model",
                "content": response.text or "",
                "tool_calls": [],
            })
            history.append({
                "role": "user",
                "content": (
                    "El cliente pidió horarios SIN indicar de qué servicio, y no hay "
                    "una lista de horarios recién mostrada en esta conversación. NO "
                    "llames check_availability: primero llama get_services_and_staff y "
                    "pregúntale cuál de los servicios desea (con nombre, precio y "
                    "duración). No asumas el servicio de una gestión anterior."
                ),
            })
            continue

        # REAGENDAMIENTO EN CURSO: si el cliente pidió mover una cita y ya hay un
        # objetivo resuelto, create_appointment NO puede colarse (crearía una cita
        # NUEVA y dejaría la original intacta). Se descarta y se inyecta la tool
        # correcta con el appointment_id REAL y el slot elegido.
        _resched_target = get_reschedule_target(conversation_id)
        if _resched_target and any(tc.get("name") == "create_appointment" for tc in valid_calls):
            logger.warning(
                "RESCHEDULE-GUARD: create_appointment durante un reagendamiento "
                "(conv=%s code=%s) -> se fuerza reschedule_or_cancel_appointment",
                conversation_id, _resched_target.get("booking_code"),
            )
            history.append({
                "role": "model",
                "content": response.text or "",
                "tool_calls": [],
            })
            history.append({
                "role": "user",
                "content": (
                    "El cliente está REAGENDANDO la cita "
                    f"{_resched_target.get('booking_code') or _resched_target['appointment_id']}, "
                    "NO creando una nueva. PROHIBIDO create_appointment. Usa "
                    "reschedule_or_cancel_appointment con "
                    f"appointment_id='{_resched_target['appointment_id']}', "
                    "action='RESCHEDULE', new_datetime_start=<el slot elegido> y "
                    "new_staff_id=<el profesional elegido>. Si el slot elegido no "
                    "está en la lista real, vuelve a mostrar la disponibilidad."
                ),
            })
            continue

        if valid_calls:
            history.append({
                "role": "model",
                "content": response.text or "",
                "reasoning_content": getattr(response, "reasoning_content", None),
                "tool_calls": valid_calls,
            })
            for tc in valid_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("arguments") or {}

                # Guard de CONTINUIDAD DE SERVICIO: si el modelo re-consulta
                # disponibilidad para un servicio DISTINTO al que el cliente tenía
                # en curso (sin que el cliente lo pidiera), se fuerza el servicio
                # en curso. Tras un conflicto de slot el usuario dice "qué horarios
                # te quedan" y el LLM NO debe saltar de "Reparación de Frenos" a
                # "Cambio de Aceite".
                if tool_name == "check_availability":
                    # Los últimos ~3 turnos USER de la conversación: si el cliente
                    # cambió de servicio explícitamente en un turno previo (p.ej.
                    # "deseo una limpieza dental") y el turno actual solo aporta la
                    # fecha ("para hoy en la tarde"), el guard NO debe forzar el
                    # servicio stale de vuelta (bug real E2E: fallback doble).
                    recent_user_msgs = [
                        h.get("content")
                        for h in history
                        if h.get("role") == "user" and h.get("content")
                    ][-3:]
                    tool_args = _enforce_service_continuity(
                        conversation_id, tool_args, message, reminder_pending,
                        recent_user_messages=recent_user_msgs,
                    )
                    tc["arguments"] = tool_args

                logger.info("Tool call: %s(%s)", tool_name, tool_args)

                result = await execute_tool(
                    tool_name, tool_args, tenant_id, http_client,
                    customer_phone, customer_id, conversation_id,
                    tenant_tz=config.get("tenant_timezone") or "UTC",
                )

                # Alimentar el catálogo conocido para el guard de precios: solo
                # los resultados reales de search_catalog habilitan add_to_cart.
                if tool_name == "search_catalog":
                    cr = result.get("result") or {}
                    if (
                        isinstance(cr, dict)
                        and isinstance(cr.get("products"), list)
                        and not cr.get("error")
                    ):
                        # Solo el LISTADO COMPLETO (sin q) define la numeracion
                        # que ve el cliente. Una busqueda filtrada no debe
                        # reemplazar el catalogo conocido: si no, "opcion 1"
                        # apuntaria a otra lista (indices desalineados).
                        _q = str(cr.get("query") or "").strip()
                        if not _q or not get_catalog_products(conversation_id):
                            store_catalog_products(conversation_id, tenant_id, cr["products"])

                # Alimentar el catálogo de SERVICIOS reales (ids + nombres) para el
                # Guard de Continuidad de Servicio: solo los resultados reales de
                # get_services_and_staff permiten cotejar si el cliente pide
                # explícitamente OTRO servicio por su nombre.
                if tool_name == "get_services_and_staff":
                    cr = result.get("result") or {}
                    if isinstance(cr, dict) and isinstance(cr.get("services"), list):
                        store_services_cache(conversation_id, tenant_id, cr["services"])

                if tool_name == "checkout_order":
                    cr = result.get("result") or {}
                    if isinstance(cr, dict) and cr.get("done") is True:
                        order_completed = True
                        booking_success = True

                if tool_name in ("create_appointment", "reschedule_or_cancel_appointment"):
                    if _tool_done_success(result):
                        booking_success = True

                tool_calls_trace.append({
                    "tool": tool_name,
                    "arguments": tool_args,
                    "result": result.get("result"),
                    "duration_ms": result.get("duration_ms", 0),
                })

                if result.get("error"):
                    logger.warning("Tool %s error: %s", tool_name, result["error"])

                # Agregar tool_response al historial con rol "tool" (compactado:
                # resultados gigantes se recortan para no re-cobrar sus tokens
                # en la siguiente iteración del loop).
                history.append({
                    "role": "tool",
                    "content": _compact_tool_result(tool_name, result.get("result"), result.get("error")),
                })

            # Anti-loop: si llama a la misma tool con los mismos args 2 veces
            # seguidas, forzar respuesta final (modelo atrapado).
            sig = (tool_name, json.dumps(tool_args, sort_keys=True))
            if sig == last_tool_signature:
                repeated_count += 1
                if repeated_count >= 2:
                    logger.warning("Tool-call loop detected (%s). Forcing final response.", tool_name)
                    final_text = "Tengo la información que necesitaba. ¿En qué más puedo ayudarte?"
                    break
            else:
                last_tool_signature = sig
                repeated_count = 0

            continue

        final_text = response.text or ""

        # Confirmation Guard: el modelo afirma haber agendado/confirmado (o
        # PROMETE agendar con una hora inventada) sin que la tool haya
        # terminado con éxito → forzar iteración correctiva. EXENCIÓN: un
        # LISTADO legítimo de servicios (respuesta a 'qué servicios tienen')
        # no es una afirmación ni una promesa; los cierres suaves que lo
        # acompañan ('Puede agendar a las 2 pm...') no deben matarlo.
        if (
            not booking_success
            and confirmation_guard_retries < 2
            and final_text
            and not _looks_like_tool_call_text(final_text)
            and not _is_legitimate_service_listing(final_text)
            and (
                _claims_success_without_tool(final_text, business_model)
                or _promises_unvalidated_booking(final_text, business_model, conversation_id)
            )
        ):
            confirmation_guard_retries += 1
            logger.warning(
                "CONFIRMATION-GUARD: el modelo afirmó éxito sin tool. text=%r",
                _redact_uuids(final_text),
            )
            slots_text = _stored_slots_injection(conversation_id)
            if business_model == "retail":
                corrective = (
                    "Importante: NO puedes decir que un pedido se creó, se confirmó o "
                    "que algo quedó procesado si checkout_order no terminó con éxito "
                    "(done:true). Si el cliente quiere finalizar su pedido, primero "
                    "llena/verifica el carrito con add_to_cart y luego llama "
                    "checkout_order. Solo después de su éxito puedes confirmar el pedido."
                )
            else:
                corrective = (
                    "Importante: NO puedes decir que una cita quedó agendada, confirmada "
                    "o que ya está en nuestro sistema si create_appointment (o "
                    "reschedule_or_cancel_appointment) no terminó con éxito (done:true). "
                    "Primero consulta check_availability y luego agenda con create_appointment. "
                    "Horarios reales conocidos:\n"
                    + (slots_text or "(usa check_availability)")
                )
            history.append({"role": "user", "content": corrective})
            final_text = ""
            continue

        # UUID-Leak Guard: el modelo NUNCA puede exponer identificadores
        # internos (UUIDs de citas/productos/customers) al cliente. Se fuerza
        # una iteración correctiva; si insiste, la barrera final _redact_uuids
        # lo elimina de todos modos.
        if (
            uuid_leak_retries < 2
            and final_text
            and not _looks_like_tool_call_text(final_text)
            and _has_uuid_leak(final_text)
        ):
            uuid_leak_retries += 1
            logger.warning(
                "UUID-GUARD: el modelo filtró identificadores internos. text=%r",
                final_text[:160],
            )
            history.append({"role": "user", "content": (
                "Error: no debes mostrar UUIDs ni identificadores internos al cliente. "
                "Si vas a darle opciones (servicios, profesionales o citas), usa SOLO "
                "una lista numerada (1., 2., 3.) y mapea mentalmente cada número al "
                "UUID real cuando llames a la tool. Responde de nuevo sin ningún UUID "
                "en tu mensaje."
            )})
            final_text = ""
            continue

        # Respuesta vacía del modelo (razonamiento que agota tokens) o fuga de
        # notación interna de tool_call como texto: reintenta.
        if (not final_text or _looks_like_tool_call_text(final_text)) and not valid_calls:
            if not final_text:
                empty_reply_count += 1
            else:
                logger.warning("Model leaked tool_call notation as text, retrying. text=%r", final_text[:120])
                history.append({"role": "user", "content": (
                    "No respondas con notación interna (tool_call, function, JSON). "
                    "Responde al cliente con un mensaje de texto natural en español."
                )})
                continue
            if empty_reply_count >= 2:
                logger.warning("Model returned empty text twice. Giving up.")
                break

        # Leak de INSTRUCCIONES INTERNAS: el modelo parafrasea la regla del
        # system prompt (nombres de tools, 'done:true') y se la manda al cliente.
        # No es una tool_call, así que los guards anteriores no lo ven.
        if (
            internal_leak_retries < 2
            and final_text
            and not _looks_like_tool_call_text(final_text)
            and _leaks_internal_instructions(final_text)
        ):
            internal_leak_retries += 1
            logger.warning(
                "INTERNAL-LEAK-GUARD: el modelo filtró detalles internos al cliente. text=%r",
                final_text[:160],
            )
            history.append({"role": "user", "content": (
                "Error: tu mensaje anterior mencionó detalles internos del sistema "
                "(nombres de herramientas, 'done:true', 'tool_calls', el prompt). "
                "El cliente NO debe ver eso. Reescríbelo como una persona: frases "
                "naturales en español, sin nombres técnicos ni flags, sin explicar "
                "cómo funciona el sistema por dentro."
            )})
            final_text = ""
            continue
            logger.warning("Empty model response, retrying with explicit instruction.")
            history.append({"role": "user", "content": (
                "Por favor responde al cliente con un mensaje de texto breve y directo "
                "en español. Si necesitas datos, usa las tools; si no, responde con texto."
            )})
            continue

        break

    if (
        final_text
        and not booking_success
        and confirmation_guard_retries >= 2
        and not _is_legitimate_service_listing(final_text)
        and (
            _claims_success_without_tool(final_text, business_model)
            or _promises_unvalidated_booking(final_text, business_model, conversation_id)
        )
    ):
        # El modelo insistió en afirmar éxito sin tool: mejor un mensaje seguro
        # que una confirmación falsa al cliente.
        logger.warning("CONFIRMATION-GUARD: agotado, fallback seguro en vez de afirmación falsa.")
        final_text = "Un momento, estoy verificando eso con el sistema y te confirmo en seguida."

    # Barrera final infalible anti-leak: aunque el modelo insista, ningún UUID
    # llega jamás al reply que se envía al cliente (ni al embedding).
    if _has_uuid_leak(final_text):
        logger.warning("UUID-GUARD: barrera final redactó UUIDs que el modelo insistió en filtrar.")
        final_text = _redact_uuids(final_text)

    # Auto-sanación del plan acordado: si el LLM recomendó UN único plan en su
    # respuesta (p.ej. "el plan ideal es Plan Starter"), se persiste para el
    # siguiente turno. Una tabla con varios planes no selecciona nada.
    if (
        plan_state is not None
        and plan_state.selected is None
        and plan_state.conversation_key
        and not reminder_pending
        and final_text
    ):
        assistant_plan = detect_assistant_selected_plan(
            final_text, plan_state.catalog
        )
        if assistant_plan is not None:
            await persist_selected_plan_key(
                tenant_id,
                plan_state.conversation_key,
                assistant_plan.key,
                settings,
            )
            logger.info(
                "PLAN_STATE persistido desde respuesta del asistente tenant=%s "
                "conv=%s plan=%s",
                tenant_id, conversation_id, assistant_plan.key,
            )

    assistant_embedding = None
    empty_response = not bool((final_text or "").strip())

    if final_text:
        try:
            assistant_embedding = await generate_embedding(
                final_text,
                settings,
                task_type="RETRIEVAL_DOCUMENT",
                embedding_model=config.get("embedding_model"),
            )
        except Exception:
            logger.warning("Failed to generate assistant embedding")

    return {
        "reply": final_text or (
            "Disculpa, no te escuché bien. Por ejemplo: dime 'quiero agendar una "
            "cita' o '¿qué productos tienen?'."
        ),
        "tool_calls": tool_calls_trace,
        "assistant_embedding": assistant_embedding,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "empty_response": empty_response,
        "order_completed": order_completed,
        "booking_success": booking_success,
        "reminder_action": None,
    }


async def process(
    message: str,
    tenant_id: str,
    customer_id: str | None,
    customer_phone: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    reminder_pending: bool,
    config: dict,
    settings: Settings,
    http_client: httpx.AsyncClient,
    reminder_appointment_id: str | None = None,
) -> dict[str, Any]:
    """Punto de entrada público: envuelve _process_impl con la persistencia del
    estado de compra (carrito + checkout + producto pendiente) para que la venta
    multi-turno sobreviva el restart/sleep del proceso agente (Render free:
    sleep ~15 min y rebuild en cada deploy).

    Solo aplica en flujos de VENTA (business_model retail/hybrid) con teléfono
    identificado; en agenda pura (services) o recordatorio el carrito no existe
    y la persistencia no se toca. HIDRATA al inicio (restaura el carrito si la
    RAM quedó vacía tras un restart) y PERSISTE al final del turno — en un
    try/finally para que se ejecute incluso si _process_impl lanza o hace early
    returns (saludo limpio limpia el carrito y eso DEBE persistirse en BD).

    Ambas llamadas son best-effort (nunca rompen el turno): si Laravel está
    caído o el customer no existe dichos, el flujo cae al comportamiento actual.
    """
    # Keycaps pegados en la respuesta del cliente ('1️⃣0️⃣' al copiar la lista)
    # → dígitos limpios ('10') ANTES de cualquier parseo o embedding: sin esto
    # un regex de selección cazaría solo el '1' y agendaría el slot equivocado.
    message = _strip_keycaps(message)
    bm = _business_model(config)
    should_persist = (
        bm in ("retail", "hybrid")
        and bool(_normalize_phone_digits(customer_phone))
        and bool(conversation_id)
        and not reminder_pending
    )

    if should_persist:
        await hydrate_conversation_state(
            http_client, tenant_id, customer_phone, customer_id, conversation_id
        )

    try:
        result = await _process_impl(
            message=message,
            tenant_id=tenant_id,
            customer_id=customer_id,
            customer_phone=customer_phone,
            context=context,
            conversation_id=conversation_id,
            reminder_pending=reminder_pending,
            config=config,
            settings=settings,
            http_client=http_client,
            reminder_appointment_id=reminder_appointment_id,
        )

        # Si el turno fue un listado de catalogo y el modelo no menciono los
        # combos, se agregan al final (sin numeros: no rompen los indices).
        if (
            result
            and _CATALOG_QUERY_RE.search(_strip_accent(message or ""))
            and _business_model(config) in ("retail", "hybrid")
        ):
            _reply = str(result.get("reply") or "")
            if "combo" not in _strip_accent(_reply).lower():
                _block = _combos_block(conversation_id, len(get_catalog_products(conversation_id)) + 1)
                if _block:
                    result["reply"] = _reply.rstrip() + "\n\n" + _block
        return result
    finally:
        if should_persist:
            await persist_conversation_state(
                http_client, tenant_id, customer_phone, customer_id, conversation_id
            )