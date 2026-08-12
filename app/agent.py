from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

import httpx

from .config import Settings
from .embeddings import generate_embedding
from .providers import provider_factory, NotImplementedProviderException
from .tools import (
    TOOLS_SCHEMA,
    execute_tool,
    store_slots,
    get_stored_slots,
    store_appointments,
    get_stored_appointments,
    clear_stored_appointments,
    store_manage,
    get_manage_pending,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 5

# Patrones de selección de slot por número ("1", "el 1", "primera", "primero",
# "opción 2", "la 3"). Si la lista corta del cliente coincide y hay slots
# cacheados para la conversación, el agente dispara create_appointment
# directamente, sin pasar por el LLM (evita alucinación de hora/ID).
_SLOT_SELECTION_RE = re.compile(
    r"^\s*(?:el|la|los|las|opción|opcion| opción|op|n°|n°|numero|número|turno)?\s*"
    r"(?P<n>\d{1,2})\s*(?:am|pm|a\.m|p\.m|horas?|hs?|turno|cita)?\s*$",
    re.IGNORECASE,
)
_ORDINAL_MAP = {
    "primera": 1, "primer": 1, "primero": 1, "primera opción": 1, "primera opcion": 1,
    "segunda": 2, "segundo": 2,
    "tercera": 3, "tercer": 3, "tercero": 3,
    "cuarta": 4, "cuarto": 4,
    "quinta": 5, "quinto": 5,
    "sexta": 6, "sexto": 6,
}

# Keywords para detectar el rubro del negocio según el mensaje del cliente.
# Solo el rubro DENTAL recibe tools de agendado (get_services_and_staff,
# check_availability, create_appointment). Taller, estética y compra/venta
# se resuelven de forma conversacional sin tools.
DENTAL_KEYWORDS = (
    "diente", "dientes", "muela", "muelas", "dentista", "limpieza dental", "brackets",
    "ortodoncia", "corona", "carie", "caries", "extraccion", "extracción", "consulta dental",
    "endodoncia", "implante", "dental", "molar", "encía", "encia", "odontolog",
)
TALLER_KEYWORDS = (
    "check engine", "taller", "mecanic", "motor", "frenos", "aceite", "llanta", "neumatic",
    "tune up", "suspension", "suspensión", "bujía", "bujias", "radiador", "carro no prende",
    "reparacion", "reparación", "automotriz", "vehiculo", "vehículo", "garaje",
)
ESTETICA_KEYWORDS = (
    "facial", "estetica", "estética", "uñas", "unas", "depilacion", "depilación", "skincare",
    "manicure", "manicura", "pedicure", "pedicura", "masaje", "cejas", "pestañas", "pestanas",
    "belleza", "spa", "liposuccion", "botox", "hialuronico",
)
COMPRAVENTA_KEYWORDS = (
    "vender", "venta", "vendo", "comprar", "compra", "compro", "consignacion", "consignación",
    "publicar mi carro", "publicar el carro", "carro en venta", "auto en venta", "vender mi auto",
    "precio de mi carro", "vender mi carro", "vender el carro", "en venta",
)


def _detect_rubro(message: str, context: list[dict] | None = None) -> str:
    """Devuelve 'dental' | 'taller' | 'estetica' | 'compraventa' | 'generico'.

    Es sticky: si el mensaje actual no tiene pistas claras, usa el rubro del
    historial reciente (context) para no perder el contexto de la conversación
    (p. ej. "a las 9:00 am" tras hablar de taller debe seguir siendo taller).
    """
    msg_rubro = _rubro_from_text(message)
    if msg_rubro != "generico":
        return msg_rubro

    for item in reversed(context or []):
        if item.get("role") in ("user", "customer"):
            r = _rubro_from_text(str(item.get("content", "")))
            if r != "generico":
                return r
    return "generico"


def _rubro_from_text(text: str) -> str:
    msg = (text or "").lower()
    for kw in DENTAL_KEYWORDS:
        if kw in msg:
            return "dental"
    for kw in COMPRAVENTA_KEYWORDS:
        if kw in msg:
            return "compraventa"
    for kw in TALLER_KEYWORDS:
        if kw in msg:
            return "taller"
    for kw in ESTETICA_KEYWORDS:
        if kw in msg:
            return "estetica"
    return "generico"


def _tools_for_rubro(rubro: str) -> list[dict]:
    """Dental, taller y estética agendan de verdad (tools completas).
    Compraventa y generico se resuelven conversacional sin tools."""
    if rubro in ("dental", "taller", "estetica"):
        return TOOLS_SCHEMA
    return []


def _detect_slot_selection(message: str) -> int | None:
    """Si el mensaje del cliente es una selección corta como '1', 'el 2',
    'primera', 'tercera', devuelve el índice (1-based) del slot elegido.
    Si no es una selección, devuelve None.
    """
    if not message:
        return None
    text = message.strip().lower()
    if not text:
        return None
    # Ordinales en español: permiten prefijo de artículo solo sin texto extra
    # ("la primera", "el segundo") pero NO "el primer viernes del mes".
    for word, idx in _ORDINAL_MAP.items():
        if text == word:
            return idx
        for art in ("el", "la", "los", "las", "un", "una", "unos", "unas"):
            if text == f"{art} {word}":
                return idx
    # Número puro con decoradores (el 1, opción 2, etc.)
    m = _SLOT_SELECTION_RE.match(text)
    if m:
        try:
            n = int(m.group("n"))
            if 1 <= n <= 20:
                return n
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# CASO-04 — intención de respuesta al recordatorio (1/2/3)
# ---------------------------------------------------------------------------
_REMINDER_CANCEL_PHRASES = (
    "no voy", "no puedo", "no podré", "no podre", "no asistiré", "no asistire",
    "cancelar cita", "cancelar", "cancelo", "cancela", "anular", "eliminar cita",
)
_REMINDER_RESCHEDULE_PHRASES = (
    "reprogramar", "reagendar", "cambiar la fecha", "cambiar fecha", "otra fecha",
    "otro día", "otro dia", "otra hora", "modificar",
)
_REMINDER_CONFIRM_PHRASES = (
    "confirmo", "confirmar", "confirmada", "confirmado", "si confirmo", "sí confirmo",
    "si, confirmo", "sí, confirmo", "voy", "voy a ir", "asistiré", "asistire",
    "si voy", "sí voy", "cuenta conmigo", "estoy seguro", "sí", "si",
)


def _detect_reminder_intent(message: str) -> str | None:
    """Interpreta la respuesta del cliente al recordatorio 24h/2h.

    Devuelve 'CONFIRM' | 'RESCHEDULE' | 'CANCEL' | None (ambiguo).
    El orden importa: las frases de cancelación se revisan antes que las de
    confirmación para que 'no voy' no clasifique como 'voy' (CONFIRM).
    """
    if not message:
        return None
    text = re.sub(r"[\s.,!¡?¿]+", " ", message.strip().lower())

    # Selección numérica pura: "1", "1️⃣", "2️⃣", etc.
    m = re.match(r"^(?P<n>\d{1,2})$", text)
    if m:
        return {"1": "CONFIRM", "2": "RESCHEDULE", "3": "CANCEL"}.get(m.group("n"))
    emoji = re.match(r"^(?P<e>[1-3])\ufe0f?\u20e3$", text)
    if emoji:
        return {"1": "CONFIRM", "2": "RESCHEDULE", "3": "CANCEL"}.get(emoji.group("e"))

    for phrase in _REMINDER_CANCEL_PHRASES:
        if phrase in text:
            return "CANCEL"
    for phrase in _REMINDER_RESCHEDULE_PHRASES:
        if phrase in text:
            return "RESCHEDULE"
    for phrase in _REMINDER_CONFIRM_PHRASES:
        if phrase in text:
            return "CONFIRM"
    return None


def _detect_manage_intent(
    message: str,
    context: list[dict] | None = None,
    conversation_id: str | None = None,
) -> str | None:
    """Detecta en chat libre (no recordatorio) si el cliente quiere gestionar
    sus citas existentes: verlas, reagendarlas o cancelarlas.

    Devuelve 'LIST' | 'RESCHEDULE' | 'CANCEL' | None (sin intención clara).
    Es sticky como _detect_rubro: si el mensaje actual es ambiguo pero el
    contexto reciente hablaba de gestionar citas, lo respeta.

    EXCEPCIÓN 1: un saludo/small-talk ("hola", "buenas", "ok gracias") NO se
    contamina con la intención sticky. Si el cliente saluda tras una gestión
    previa, no debe re-listar sus citas: eso es un cambio de tema, no una
    continuación de la gestión.

    EXCEPCIÓN 2: tras "No tienes citas futuras para cancelar/reagendar.
    ¿Quieres que te ayude a agendar una cita nueva?" (pending NO_FUTURE), la
    respuesta del cliente NO retoma la gestión por sticky: si confirma o pide
    agendar una cita nueva, se cierra la gestión y pasa al flujo de reserva.

    EXCEPCIÓN 3: una negación ("no", "no quiero", "mejor no") SIN un flujo
    pendiente que la espere (CANCEL_CONFIRM/RESCHEDULE_DATE) NO retoma la
    gestión por sticky: tras ver la lista de citas, "no" significa "no, ya no
    quiero verlas/gestionarlas", no una nueva petición de gestión.

    EXCEPCIÓN 4: una petición explícita de RESERVA ("quiero agendar una cita",
    "una cita quiero agendar que servicios tienes") NO es una continuación de
    la gestión de citas: el sticky de LIST/CANCEL no debe re-listar las citas
    cuando el cliente quiere agendar o preguntar por servicios.

    EXCEPCIÓN 5: una respuesta con RUBRO ("taller", "dental", "estética",
    "compraventa") responde al "dime el rubro" del flujo de RESERVA, NO a la
    gestión de citas: aunque el contexto previo listara citas, no debe re-listar.
    Se aplica solo sin un flujo de gestión pendiente (CANCEL_CONFIRM/
    RESCHEDULE_DATE) que espere respuesta.
    """
    intent = _manage_intent_from_text(message)
    pending_now = get_manage_pending(conversation_id) if conversation_id else None
    if intent:
        # Una gestión explícita nueva limpia el marcador NO_FUTURE previo.
        if pending_now and pending_now.get("type") == "NO_FUTURE":
            store_manage(conversation_id, None)
        return intent

    if pending_now and pending_now.get("type") == "NO_FUTURE":
        return None

    # Sin un flujo pendiente (una confirmación/negación esperada), un "no" es
    # un cambio de tema, no una continuación de la gestión de citas.
    if pending_now is None and _detect_negation(message):
        return None

    # Un pedido explícito de RESERVA no es gestión de citas existentes: no debe
    # re-listar las citas por sticky aunque el contexto previo hablara de ellas.
    if _has_explicit_booking_phrase(message):
        return None

    # Una respuesta con rubro ("Taller", "Dental", ...) contesta al "dime el
    # rubro" del flujo de reserva, no a la gestión de citas. Sin un flujo de
    # gestión pendiente, no debe re-listar las citas por sticky.
    if pending_now is None and _rubro_from_text(message) != "generico":
        return None

    # Un saludo no retoma la gestión previa... PERO "ok"/"vale"/"sí" como
    # respuesta al flujo de confirmación/slot NO deben perderse.
    if _is_greeting_or_smalltalk(message) and not (
        _detect_confirmation(message)
        or _detect_negation(message)
        or _detect_slot_selection(message)
    ):
        return None

    for item in reversed(context or []):
        if item.get("role") in ("user", "customer"):
            r = _manage_intent_from_text(str(item.get("content", "")))
            if r:
                return r
    return None


def _is_booking_request(text: str | None) -> bool:
    """True si el mensaje pide AGENDAR una cita NUEVA (transición tras 'no
    hay citas futuras que gestionar'). Incluye confirmaciones cortas ("sí")
    y frases explícitas de reserva ("sí agenda una cita", "quiero agendar"...)."""
    t = re.sub(r"[\s.,!¡?¿]+", " ", (text or "").strip().lower()).strip()
    if not t:
        return False
    if _detect_confirmation(text):
        return True
    return any(p in t for p in _BOOKING_REQUEST_PHRASES)


def _has_explicit_booking_phrase(text: str | None) -> bool:
    """True si el mensaje pide RESERVAR o consultar servicios ("quiero agendar",
    "una cita", "qué servicios tienen"...) pero SIN contar confirmaciones cortas
    ("sí"/"ok") que responden a flujos pendientes (CANCEL_CONFIRM/etc.)."""
    t = re.sub(r"[\s.,!¡?¿]+", " ", (text or "").strip().lower()).strip()
    if not t:
        return False
    return any(p in t for p in _BOOKING_REQUEST_PHRASES) or any(
        p in t for p in _SERVICE_QUERY_PHRASES
    )


_BOOKING_REQUEST_PHRASES = (
    "agendar una cita", "agenda una cita", "agendar cita", "agenda cita",
    "agendar un turno", "agenda un turno", "agendar", "agenda",
    "reservar", "reserva", "reservar una cita", "reserva una cita",
    "una cita nueva", "cita nueva", "sacar cita", "sacar una cita", "sacar turno",
    "pedir cita", "pedir una cita", "pedir turno", "quiero una cita", "agéndame", "agendame",
)

_SERVICE_QUERY_PHRASES = (
    "qué servicios", "que servicios", "servicios tienen", "servicios ofrecen",
    "que ofrecen", "qué ofrecen", "servicios tienes", "lista de servicios",
    "catalogo de servicios", "catálogo de servicios", "que trabajan",
    "a que se dedican", "a qué se dedican",
)


def _is_greeting_or_smalltalk(text: str) -> bool:
    """True si el mensaje es solo un saludo o cortesía genérica (no gestión)."""
    t = re.sub(r"[\s.,!¡?¿]+", " ", (text or "").strip().lower()).strip()
    if not t:
        return False
    tokens = set(t.split())
    if tokens <= _GREETING_SMALLTALK_TOKENS:
        return True
    if t in _GREETING_SMALLTALK_PHRASES:
        return True
    return False


_GREETING_SMALLTALK_TOKENS = {
    "hola", "holi", "hola", "buenas", "buenos", "días", "dias", "tardes",
    "noches", "hey", "ey", "holaa", "holaaa", "qué", "que", "tal", "como",
    "cómo", "estas", "estás", "esta", "está", "todo", "bien", "ok", "okey",
    "oye", "oi", "saludos", "gracias", "muchas", "jaja", "jeje", "xd",
}
_GREETING_SMALLTALK_PHRASES = (
    "hola", "holi", "buenas", "buenos días", "buenos dias", "buenas tardes",
    "buenas noches", "qué tal", "que tal", "hola qué tal", "hola que tal",
    "como estás", "como estas", "cómo estás", "cómo estas", "todo bien",
    "hola buenas", "hey", "hola como estas", "hola cómo estás", "saludos",
    "hola hola", "buen día", "buen dia", "gracias", "muchas gracias",
    "ok", "okey", "vale", "ok gracias",
)


def _manage_intent_from_text(text: str) -> str | None:
    if not text:
        return None
    t = re.sub(r"[\s.,!¡?¿]+", " ", text.strip().lower())

    for phrase in _MANAGE_LIST_PHRASES:
        if phrase in t:
            return "LIST"
    for phrase in _MANAGE_RESCHEDULE_PHRASES:
        if phrase in t:
            return "RESCHEDULE"
    for phrase in _MANAGE_CANCEL_PHRASES:
        if phrase in t:
            return "CANCEL"
    return None


_MANAGE_LIST_PHRASES = (
    "qué citas", "que citas", "mis citas", "citas que tengo", "ver mis citas",
    "ver citas", "lista de citas", "qué turnos", "que turnos", "mis turnos",
    "qué turno tengo", "que turno tengo", "ver mis turnos",
)
_MANAGE_RESCHEDULE_PHRASES = (
    "reagenda", "reagendar", "reprograma", "reprogramar", "mover mi cita",
    "mover la cita", "mover cita",
    "cambiar la fecha", "cambiar fecha", "cambiar el día", "cambiar el dia",
    "cambiar la hora", "otra fecha", "otro día", "otro dia", "otra hora",
    "más temprano", "mas temprano", "adelantar mi cita", "adelantar cita",
    "atrasar", "pasar mi cita",
)
_MANAGE_CANCEL_PHRASES = (
    "cancelar mi cita", "cancelar la cita", "cancelar cita", "cancelar turno",
    "cancelar mi turno", "cancela mi cita", "cancela la cita", "cancela mi turno",
    "quiero cancelar", "anular mi cita", "anular la cita",
    "no voy a poder", "no podré ir", "no podre ir", "no voy a ir",
    "no asistiré", "no asistire", "no puedo asistir", "no podré asistir",
    "no podre asistir",
)

# Confirmación / negación explícita en el flujo determinista de gestión de citas
# (el agente pregunta "¿Confirmas que deseas cancelar...?" y el cliente responde).
_CONFIRM_PHRASES = (
    "sí", "si", "sí, confirmo", "si, confirmo", "confirmo", "confirmar",
    "claro", "claro que sí", "claro que si", "ok", "okey", "oke", "vale",
    "dale", "de acuerdo", "correcto", "está bien", "esta bien", "adelante",
    "confirmado", "exacto", "por supuesto", "seguro", "sí, cancela", "si cancela",
    "sí cancela", "cancela", "cancelar", "sí, cancélala", "si, cancélala",
    "sí cancélala", "si cancélala", "sí, cancélalo", "si, cancélalo",
    "sí cancélalo", "si cancélalo",
)
_NEGATION_PHRASES = (
    "no", "no quiero", "no quiero cancelar", "no canceles", "no la canceles",
    "mejor no", "no, gracias", "no gracias", "nunca", "no lo hagas",
    "no lo quiero", "no, por favor", "no por favor", "no cambies nada",
)


def _detect_confirmation(text: str | None) -> bool:
    """True si el mensaje es una confirmación corta (sí / confirmo / ok / dale...)."""
    t = re.sub(r"[\s.,!¡?¿]+", " ", (text or "").strip().lower()).strip()
    if not t:
        return False
    return t in _CONFIRM_PHRASES


def _detect_negation(text: str | None) -> bool:
    """True si el mensaje es una negación corta (no / no quiero / mejor no...)."""
    t = re.sub(r"[\s.,!¡?¿]+", " ", (text or "").strip().lower()).strip()
    if not t:
        return False
    return t in _NEGATION_PHRASES


def _appointment_label(appt: dict) -> str:
    """Texto amigable de una cita para mostrarlo en confirmaciones: servicio,
    profesional y fecha/hora legibles."""
    service = appt.get("service") or "el servicio"
    staff = appt.get("staff_name") or "el profesional"
    start = appt.get("start_time") or ""
    try:
        dt = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        fecha = f"{dt.day:02d}/{dt.month:02d} a las {dt.hour:02d}:{dt.minute:02d}"
    except Exception:
        fecha = start or "fecha no disponible"
    return f"{service} con {staff} ({fecha})"


def _is_confirmed_appointment_text(text: str) -> bool:
    """True solo si el texto contiene tokens EXPLÍCITOS de confirmación de cita.
    Evita falsos positivos con frases genéricas como 'agendar', 'hola', etc.
    """
    t = (text or "").strip().lower()
    if not t:
        return False
    # Tokens que IMPLICAN confirmación real (cita creada o agendada). El token
    # "cita quedó" es deliberadamente específico: "tu cita quedó CANCELADA" NO
    # es una confirmación de agendado (bug latente: matcheaba por "cita quedó").
    strong = ("id de cita", "numero de cita", "número de cita", "quedó agendada",
              "quedo agendada", "cita quedó confirmada", "cita quedó agendada",
              "cita confirmada", "cita fue agendada", "turno confirmado",
              "turno agendado")
    for tok in strong:
        if tok in t:
            return True
    # Check emoji + palabra 'cita'/'turno'. NO aplica si el texto afirma una
    # cancelación/reagendamiento (p.ej. "✅ tu cita fue cancelada" trae emoji
    # + 'cita' pero no es una confirmación de agendado).
    if _is_reschedule_cancel_text(t):
        return False
    if any(emoji in t for emoji in ("✅", "✔️", "🎉")) and re.search(r"\b(cita|turno)\b", t):
        return True
    return False


def _looks_like_tool_call_text(text: str) -> bool:
    """True si el modelo filtró notación interna de tool_call como texto
    (p.ej. "tool_call function get_services_and_staff() {}", el mismo
    contenido envuelto en un bloque de código markdown ```...```, o una
    llamada desnuda tipo "get_customer_appointments(customer_phone: ...)"). Es
    una alucinación de formato, no un mensaje para el cliente."""
    t = (text or "").strip().lower()
    if not t:
        return False
    # El modelo a veces envuelve la notación en bloques de código markdown
    # (```tool_call\nfunction create_appointment(...) {}```), que ocultaban
    # el prefijo "tool_call" al guard startswith(). Quitar backticks y
    # espacios/caracteres de bloque antes de evaluar.
    t = re.sub(r"`+", "", t).strip()
    if not t:
        return False
    if "tool_call" in t:
        return True
    # notación function f(...) (con prefijo)
    if re.search(r"function\s+\w+\s*\(", t):
        return True
    # llamada desnuda: <tool_name>(...) sin prefijo "function". Solo aplica a
    # los nombres de tools reales (evita falsos positivos con paréntesis del
    # habla natural tipo "gracias (que bien)").
    tool_names = _known_tool_names()
    return bool(re.search(rf"\b({'|'.join(tool_names)})\s*\(", t))


def _known_tool_names() -> list[str]:
    """Nombres de las function calls del agente (extraídos de TOOLS_SCHEMA)."""
    names: list[str] = []
    for group in TOOLS_SCHEMA:
        for fn in group.get("function_declarations", []):
            name = str(fn.get("name") or "").strip()
            if name:
                names.append(name)
    return names


def _is_reschedule_cancel_text(text: str) -> bool:
    """True si el texto del modelo AFIRMA que reprogramó o canceló una cita
    (tokens de cancelación/reagendamiento en pasado/completado). Se usa como
    guard CASO-04 y CRUD: si el modelo dice que ejecutó la acción SIN llamar
    reschedule_or_cancel_appointment, es alucinación y hay que forzar la tool.

    NOTA: las frases en futuro/pregunta ('¿qué nueva fecha prefieres?',
    'vamos a reprogramar') NO disparan el guard; solo los tokens que afirman
    una acción ya realizada.
    """
    t = (text or "").lower()
    if not t:
        return False
    cancel_tokens = (
        "cancelada", "cancelado", "cancelamos", "cancelo", "cancelé", "queda cancelada",
        "quedó cancelada", "anulada", "anulamos", "anulé", "no vas a asistir",
        "quedan canceladas", "se canceló", "se cancelo",
    )
    resched_tokens = (
        "reprogramada", "reprogramado", "reprogramamos", "reagendada", "reagendado",
        "reagendamos", "quedó reprogramada", "quedo reprogramada", "quedó reagendada",
        "quedo reagendada", "reprogramé", "reprograme", "reagendé", "reagende",
        "se reprogramó", "se reprogramo", "fue reprogramada", "fue reagendada",
        "te reagendé", "te reprogramé",
    )
    for tok in cancel_tokens:
        if tok in t:
            return True
    for tok in resched_tokens:
        if tok in t:
            return True
    return False


def _missing_required_args(tool_name: str, tool_args: dict) -> list[str]:
    """Devuelve la lista de argumentos OBLIGATORIOS del schema que faltan en el
    tool call. Si está vacía, el call es válido y puede ejecutarse."""
    for group in TOOLS_SCHEMA:
        for fn in group.get("function_declarations", []):
            if fn.get("name") == tool_name:
                required = fn.get("parameters", {}).get("required", [])
                return [k for k in required if not (tool_args or {}).get(k)]
    return []


def _parse_dt_utc(value: Any) -> datetime | None:
    """Convierte un valor datetime/ISO a datetime aware en UTC (o None si no
    parsea). Necesario para comparar datetime_start del modelo contra los
    start_time de los slots cacheados (ambos en UTC, pero el modelo puede
    mandar naive, con offset, etc.)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _datetime_start_matches_stored_slots(datetime_start: Any, stored: dict | None) -> bool:
    """True si datetime_start coincide EXACTAMENTE con el start_time de alguno
    de los slots cacheados de check_availability para esta conversación.

    Anti-alucinación de slots: el modelo (en la ruta LLM, no el atajo 1/2/3)
    puede inventar una hora que la grilla nunca devolvió y llamar
    create_appointment con ella. Si hay slots cacheados, la hora DEBE ser una
    de las reales; si no coincide, el call se descarta.
    """
    if not datetime_start or not stored:
        return False
    target = _parse_dt_utc(datetime_start)
    if target is None:
        return False
    for slot in stored.get("slots") or []:
        slot_start = _parse_dt_utc(slot.get("start_time"))
        if slot_start is not None and slot_start == target:
            return True
    return False


def _is_booking_promise_text(text: str) -> bool:
    """True si el modelo PROMETE agendar una cita (p.ej. "voy a verificar y
    agendar tu cita") pero no llama create_appointment. Son promesas de acción
    futura, no confirmaciones: el cliente aún no tiene la cita.
    """
    t = (text or "").strip().lower()
    if not t:
        return False
    promises = (
        "voy a agendar", "vamos a agendar", "te agendo", "agendo tu cita",
        "voy a verificar", "verifico y agendo", "verifico y te agendo",
        "verificaré", "voy a reservar", "te reservo", "reservo tu cita",
        "agendaremos", "te confirmaré", "confirmo tu cita",
        "listo para agendar", "preparo tu cita", "te agendo en",
    )
    for tok in promises:
        if tok in t:
            return True
    return False


async def _try_direct_book(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict | None:
    """Si el cliente responde con un número/ordinal y hay slots cacheados,
    dispara create_appointment directamente (sin pasar por el LLM) usando
    el slot seleccionado. Devuelve None si no aplica el atajo.
    """
    # No disparar el atajo de reserva cuando hay intención de gestión de citas
    # activa (CANCEL/RESCHEDULE/LIST): ahí el "1/2/3" es selección de cita o de
    # slot de REAGENDAMIENTO, no una reserva nueva.
    if _detect_manage_intent(message, context, conversation_id):
        return None
    idx = _detect_slot_selection(message)
    if idx is None:
        return None
    stored = get_stored_slots(conversation_id)
    if not stored:
        return None
    # Validar que el cache corresponda al mismo tenant
    if stored.get("tenant_id") != tenant_id:
        return None
    slots = stored.get("slots") or []
    if idx < 1 or idx > len(slots):
        # Fuera de rango: dejar que el LLM responda (informará rango válido)
        return None
    slot = slots[idx - 1]
    service_id = stored.get("service_id")
    staff_id = slot.get("staff_id") or stored.get("staff_id")
    datetime_start = slot.get("start_time")
    if not service_id or not staff_id or not datetime_start:
        return None
    # Intentar inferir el nombre del cliente del historial de contexto:
    # el webhook de Laravel crea el customer con nombre (parsed_from_message),
    # y los primeros mensajes suelen incluirlo. Si no, usar placeholder.
    name = ""
    for item in reversed(context or []):
        if item.get("role") in ("user", "customer"):
            content = str(item.get("content", ""))
            # Heurística simple: "me llamo X", "soy X", "mi nombre es X"
            m = re.search(
                r"(?:me llamo|soy|mi nombre es|nombre es|me llaman)\s+([A-Za-zÀ-ÿ]{2,40})",
                content, re.IGNORECASE,
            )
            if m:
                name = m.group(1).title()
                break
    if not name:
        name = "Cliente WhatsApp"
    logger.info(
        "Direct book from slot selection: idx=%d, slot=%s, service=%s, staff=%s, name=%s",
        idx, datetime_start, service_id, staff_id, name,
    )
    result = await execute_tool(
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
    )
    return result


def _manage_reply(
    reply: str,
    conversation_id: str | None,
    trace: list[dict] | None = None,
) -> dict[str, Any]:
    """Construye el dict de respuesta del atajo determinista de gestión de citas."""
    return {
        "reply": reply,
        "tool_calls": trace or [],
        "assistant_embedding": None,
        "conversation_id": conversation_id,
        "urgency_level": "NORMAL",
        "provider_error": None,
    }


def _manage_tool_reply(result: dict, action: str, conversation_id: str | None) -> dict[str, Any]:
    """Convierte el resultado normalizado de reschedule_or_cancel_appointment en
    la respuesta final para el cliente. done es el ÚNICO flag de éxito."""
    res = result.get("result") or {}
    trace = [{
        "tool": "reschedule_or_cancel_appointment",
        "arguments": {"action": action},
        "result": res,
        "duration_ms": result.get("duration_ms", 0),
    }]
    if result.get("error") or not isinstance(res, dict) or res.get("done") is not True:
        err = res.get("error") if isinstance(res, dict) else None
        detail = (err or {}).get("detail") if isinstance(err, dict) else None
        detail = detail or (
            "La cita ya estaba cancelada o ya no está disponible."
            if action == "CANCEL"
            else "El nuevo horario no está disponible. La cita no fue reprogramada."
        )
        return _manage_reply(
            f"No pude completar la acción sobre tu cita. {detail} "
            "¿Quieres intentar con otro horario?",
            conversation_id,
            trace,
        )
    if action == "CANCEL":
        return _manage_reply(
            "Listo. Tu cita ha sido cancelada. Si cambias de opinión, "
            "escríbenos para reagendarla. ¿Necesitas algo más?",
            conversation_id,
            trace,
        )
    new_start = res.get("new_start_time") or res.get("start_time") or ""
    fecha = ""
    try:
        dt = datetime.fromisoformat(str(new_start).replace("Z", "+00:00"))
        fecha = f"el {dt.day:02d}/{dt.month:02d} a las {dt.hour:02d}:{dt.minute:02d} (UTC)"
    except Exception:
        if new_start:
            fecha = f"a las {new_start}"
    return _manage_reply(
        f"¡Listo! Tu cita fue reprogramada {fecha}. ¿Necesitas algo más?",
        conversation_id,
        trace,
    )


def _format_appointment_list(appointments: list[dict]) -> str:
    """Lista numerada de citas para mostrar al cliente de forma determinista."""
    if not appointments:
        return "No tienes citas registradas."
    lines = []
    for i, a in enumerate(appointments, 1):
        label = _appointment_label(a)
        status = a.get("status") or ""
        suffix = f" — {status}" if status else ""
        lines.append(f"{i}. {label}{suffix}")
    return "Estas son tus citas registradas:\n\n" + "\n".join(lines)


def _future_appointments(appointments: list[dict]) -> list[dict]:
    """Solo las citas que aún no han ocurrido (start_time en el futuro). Una
    cita pasada no se puede reagendar (Laravel rechaza con PAST_APPOINTMENT)
    ni tiene sentido ofrecerla para gestionar."""
    now = datetime.now(timezone.utc)
    result = []
    for a in appointments:
        start = _parse_dt_utc(a.get("start_time"))
        if start is not None and start > now:
            result.append(a)
    return result


async def _try_direct_manage(
    message: str,
    tenant_id: str,
    customer_phone: str | None,
    customer_id: str | None,
    context: list[dict] | None,
    conversation_id: str | None,
    http_client: httpx.AsyncClient,
) -> dict[str, Any] | None:
    """Atajo determinista para el CRUD espontáneo de citas (CANCEL/RESCHEDULE/LIST).

    El cliente pidió gestionar sus citas ("quiero cancelar mi cita") o respondió a
    la lista numerada que mostró get_customer_appointments ("2", "primera", ...),
    o a la confirmación de cancelación ("sí") o a la grilla de slots para reagendar
    ("1", ...). Estos pasos NO dependen del LLM: listamos las citas directamente
    (si hace falta), mapeamos el número a la cita/slot cacheado y ejecutamos la
    tool correspondiente.

    Devuelve None si el mensaje no aplica al atajo (el LLM lo procesa), respetando
    que un REAGENDAMIENTO solo puede moverse a un slot que check_availability haya
    devuelto (una cita ya creada en ese horario nunca aparece en la grilla y
    Laravel devuelve 409 booking-conflict si el slot se ocupa en el interín).
    """
    intent = _detect_manage_intent(message, context, conversation_id)
    if intent not in ("CANCEL", "RESCHEDULE", "LIST"):
        # Tras "No tienes citas futuras para cancelar/reagendar. ¿Quieres que te
        # ayude a agendar una cita nueva?" el pending es NO_FUTURE. Si el cliente
        # confirma o pide agendar una cita nueva, cerramos la gestión y dejamos
        # que el flujo de reserva (direct_book o LLM) continúe.
        pending_now = get_manage_pending(conversation_id)
        if pending_now and pending_now.get("type") == "NO_FUTURE":
            if _detect_confirmation(message) or _is_booking_request(message):
                store_manage(conversation_id, None)
        return None

    pending = get_manage_pending(conversation_id)
    stored = get_stored_appointments(conversation_id)
    if not stored or stored.get("tenant_id") != tenant_id:
        # Primer turno del flujo: no hay citas cacheadas. Si el cliente quiere
        # gestionar sus citas y tenemos customer_id, listamos directamente con
        # get_customer_appointments (sin depender del LLM, que a veces responde
        # sin llamar la tool o pierde el contexto de la lista numerada).
        if customer_id and pending is None:
            result = await execute_tool(
                "get_customer_appointments",
                {},
                tenant_id, http_client, customer_phone, customer_id,
            )
            cr = result.get("result") or {}
            if result.get("error") or not isinstance(cr, dict) or not isinstance(
                cr.get("appointments"), list
            ):
                logger.warning(
                    "Direct manage: no se pudo listar citas. error=%s",
                    result.get("error"),
                )
                return None
            appointments = cr["appointments"]
            store_appointments(conversation_id, tenant_id, appointments)
        else:
            return None
    else:
        appointments = stored.get("appointments") or []

    # --- Turno 0/1: el cliente pide gestionar citas o elige CUÁL gestionar ---
    if not pending:
        idx = _detect_slot_selection(message)

        # Para REAGENDAR/CANCELAR solo cuentan las citas FUTURAS: una cita ya
        # ocurrida no se puede mover (Laravel rechaza con PAST_APPOINTMENT) ni
        # tiene sentido ofrecerla. Para LIST se muestran todas (historial).
        manageable = (
            appointments
            if intent == "LIST"
            else _future_appointments(appointments)
        )
        if intent != "LIST" and not manageable:
            verbo_pasado = "reagendar" if intent == "RESCHEDULE" else "cancelar"
            store_manage(conversation_id, {"type": "NO_FUTURE"})
            return _manage_reply(
                f"No tienes citas futuras para {verbo_pasado}. "
                "¿Quieres que te ayude a agendar una cita nueva?",
                conversation_id,
            )

        # El mensaje actual ES la petición de gestión (no trae un número):
        # si aún no hay una cita elegida, presentamos la lista y preguntamos.
        if idx is None or intent == "LIST":
            if not manageable:
                store_manage(conversation_id, {"type": "NO_FUTURE"})
                return _manage_reply(
                    "No tienes citas registradas por el momento. "
                    "¿Quieres que te ayude a agendar una cita nueva?",
                    conversation_id,
                )
            if intent == "LIST":
                return _manage_reply(
                    _format_appointment_list(manageable),
                    conversation_id,
                )
            if len(manageable) == 1:
                # Un solo match: no hace falta elegir número, preguntamos por
                # la siguiente información directamente.
                appt = manageable[0]
                if intent == "CANCEL":
                    store_manage(conversation_id, {
                        "type": "CANCEL_CONFIRM",
                        "appointment_id": appt.get("id"),
                        "label": _appointment_label(appt),
                        "tenant_id": tenant_id,
                    })
                    return _manage_reply(
                        f"Encontré tu cita de {_appointment_label(appt)}. "
                        "¿Confirmas que deseas cancelarla? Responde sí para "
                        "confirmar o no para mantenerla.",
                        conversation_id,
                    )
                store_manage(conversation_id, {
                    "type": "RESCHEDULE_DATE",
                    "appointment_id": appt.get("id"),
                    "service_id": appt.get("service_id"),
                    "staff_id": appt.get("staff_id"),
                    "label": _appointment_label(appt),
                    "tenant_id": tenant_id,
                })
                return _manage_reply(
                    f"Encontré tu cita de {_appointment_label(appt)}. "
                    "¿Para qué fecha te gustaría moverla?",
                    conversation_id,
                )
            # Varias citas → mostrar lista numerada y pedir el número.
            verbo = "cancelar" if intent == "CANCEL" else "reagendar"
            return _manage_reply(
                f"{_format_appointment_list(manageable)}\n\n"
                f"¿Cuál de estas citas deseas {verbo}? Indícame el número.",
                conversation_id,
            )

        if idx < 1 or idx > len(manageable):
            return None
        appt = manageable[idx - 1]
        appt_id = appt.get("id")
        if not appt_id:
            return None
        label = _appointment_label(appt)
        if intent == "CANCEL":
            store_manage(conversation_id, {
                "type": "CANCEL_CONFIRM",
                "appointment_id": appt_id,
                "label": label,
                "tenant_id": tenant_id,
            })
            return _manage_reply(
                f"¿Confirmas que deseas cancelar la cita de {label}? "
                "Responde sí para confirmar o no para mantenerla.",
                conversation_id,
            )
        # RESCHEDULE
        store_manage(conversation_id, {
            "type": "RESCHEDULE_DATE",
            "appointment_id": appt_id,
            "service_id": appt.get("service_id"),
            "staff_id": appt.get("staff_id"),
            "label": label,
            "tenant_id": tenant_id,
        })
        return _manage_reply(
            f"Perfecto, quieres reagendar la cita de {label}. "
            "¿Para qué fecha te gustaría moverla?",
            conversation_id,
        )

    # --- Turno de confirmación/negación o selección de slot ---
    if pending.get("tenant_id") != tenant_id:
        store_manage(conversation_id, None)
        return None

    if _detect_negation(message):
        store_manage(conversation_id, None)
        return _manage_reply(
            "Entendido, no haré ningún cambio en tu cita. "
            "¿Puedo ayudarte en algo más?",
            conversation_id,
        )

    if pending.get("type") == "CANCEL_CONFIRM":
        if not _detect_confirmation(message):
            return None
        result = await execute_tool(
            "reschedule_or_cancel_appointment",
            {"action": "CANCEL", "appointment_id": pending["appointment_id"]},
            tenant_id, http_client, customer_phone, customer_id,
        )
        store_manage(conversation_id, None)
        return _manage_tool_reply(result, "CANCEL", conversation_id)

    if pending.get("type") == "RESCHEDULE_DATE":
        # Si no es un número, es la fecha → lo procesa el LLM (check_availability).
        idx = _detect_slot_selection(message)
        if idx is None:
            return None
        slots = get_stored_slots(conversation_id) or {}
        if slots.get("tenant_id") != tenant_id:
            return None
        slot_list = slots.get("slots") or []
        if idx < 1 or idx > len(slot_list):
            return None
        new_start = slot_list[idx - 1].get("start_time")
        if not new_start:
            return None
        result = await execute_tool(
            "reschedule_or_cancel_appointment",
            {
                "action": "RESCHEDULE",
                "appointment_id": pending["appointment_id"],
                "new_datetime_start": new_start,
            },
            tenant_id, http_client, customer_phone, customer_id,
        )
        store_manage(conversation_id, None)
        return _manage_tool_reply(result, "RESCHEDULE", conversation_id)

    return None


def _build_system_prompt(config: dict, customer_phone: str | None = None) -> str:
    if config.get("system_prompt_override"):
        return config["system_prompt_override"]

    name = config.get("agent_name", "Asistente")
    tone = config.get("tone", "profesional y amable")
    tenant_tz = config.get("tenant_timezone") or "UTC"

    return (
        f"Eres {name}, el asistente virtual demo de Turnia, una plataforma que conecta el WhatsApp de un negocio "
        f"con un asistente con IA. Tu tono es {tone}.\n\n"
        "DETECTA EL RUBRO del negocio según lo que escriba el cliente y RESPONDE EN ESE CONTEXTO:\n"
        "- TALLER MECÁNICO/AUTOMOTRIZ: habla de check engine, luces, frenos, aceite, reparaciones, citas de servicio, etc.\n"
        "- CLÍNICA DENTAL: habla de limpieza, consulta, extracción, dolor de muela, brackets, cita con el dentista, etc.\n"
        "- ESTÉTICA/BELLEZA: habla de limpieza facial, uñas, depilación, skincare, masajes, etc.\n"
        "- COMPRA Y VENTA: habla de comprar o vender un vehículo, publicar/consignar, cotizar precio, ver un carro, etc.\n"
        "- Si no hay pista clara, pregunta amablemente en qué negocio o con qué caso necesita ayuda.\n\n"
        "REGLAS:\n"
        "1. Agenda citas REALES con tools en TALLER, CLÍNICA DENTAL y ESTÉTICA cuando el cliente quiera "
        "agendar. En ese caso: PASO A llama get_services_and_staff, PASO B llama check_availability "
        "para la fecha solicitada, y SOLO si hay hueco llama create_appointment. "
        "La cita SOLO existe si create_appointment devuelve un ID.\n"
        "2. Para COMPRA/VENTA: NUNCA llames ninguna tool (get_services_and_staff, "
        "check_availability ni create_appointment). Responde de forma conversacional y natural en el contexto "
        "de ese negocio: pasos generales de cómo Turnia gestionaría ese caso y pide los "
        "detalles que necesites para continuar.\n"
        "3. NUNCA inventes datos. Si no tienes la información, dilo y pide más contexto.\n"
        "4. Los UUIDs vienen de las tools (formato xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx). "
        "Cópialos EXACTOS en create_appointment.\n"
        "5. datetime_start formato ISO: YYYY-MM-DDTHH:MM:SS. Usa fecha actual, no pasada.\n"
        "6. customer_phone: solo dígitos (ej: 584245791021).\n"
        "7. Responde en español.\n"
        "8. Urgencia (dolor/sangrado): urgency_level HIGH o EMERGENCY.\n"
        "9. SE CONCISO. Respuestas cortas y directas, en 3-5 líneas. No repitas catálogos que ya mostraste antes.\n"
        "10. Horarios: NUNCA inventes ni sugieras horas. Ofrece SOLO los slots que devuelva check_availability. "
        "Si check_availability devuelve slots vacíos, di que NO hay disponibilidad para esa fecha y pregunta "
        "si quiere otra fecha, profesional o servicio. No propongas horarios propios.\n"
        f"11. ZONA HORARIA: el negocio opera en {tenant_tz}. check_availability devuelve slots en hora UTC. "
        "Cuando el cliente pida una hora en hora local, conviértela a UTC antes de elegir el slot y de "
        "enviar datetime_start (ej: 5:00 pm en America/Caracas = 17:00:00-04:00 = 21:00:00 UTC).\n"
        "12. Una vez que el cliente haya confirmado servicio+staff+fecha+hora, crea la cita directo, "
        "sin pedir datos de nuevo. Usa customer_phone del contexto si el cliente no lo repite.\n"
        "13. Cuando muestres horarios disponibles, PRESÉNTALOS NUMERADOS: "
        "'1. 9:00 am', '2. 10:00 am', '3. 11:00 am'. "
        "Asocia cada número al slot correspondiente de check_availability y usa ese "
        "datetime_start EXACTO en create_appointment. "
        "Cuando el cliente responda '1', '2', 'primera', etc., no le pidas "
        "confirmar la hora de nuevo: llama create_appointment con el slot elegido.\n"
        "14. Si el cliente pregunta por sus citas, quiere verlas, reagendarlas o "
        "cancelarlas, usa get_customer_appointments para listarlas ANTES de llamar "
        "reschedule_or_cancel_appointment (el appointment_id sale de ahí). Presenta "
        "las citas numeradas con servicio, fecha, hora y estado. Para cancelar exige "
        "confirmación explícita del cliente. Solo confirma la cancelación/reagendamiento "
        "si la tool devuelve done:true; si devuelve error, muestra el detail y no inventes.\n\n"
        "EJEMPLO agendar cita:\n"
        "1. get_services_and_staff() -> {services:[{id:\"11111111-1111-1111-1111-111111111102\",name:\"Limpieza Dental\"}], staff:[{id:\"22222222-2222-2222-2222-222222222202\",name:\"Dra. Lopez\"}]}\n"
        "2. check_availability({service_id:\"11111111-1111-1111-1111-111111111102\",date:\"2026-08-03\",staff_id:\"22222222-2222-2222-2222-222222222202\"})\n"
        "   -> {slots:[{index:1,staff_id:\"...\",start_time:\"2026-08-03T15:00:00+00:00\"},{index:2,...}]}\n"
        "   Presenta al cliente: '1. 9:00 am, 2. 10:00 am, 3. 11:00 am'.\n"
        "3. Si el cliente responde '1', llama create_appointment con "
        "datetime_start=\"2026-08-03T15:00:00+00:00\" (el start_time del slot 1, en UTC).\n"
        "4. Si create_appointment devuelve ID: confirma la cita al cliente."
    ) + (
        f"\n\nDatos conocidos del cliente: teléfono {customer_phone}. "
        "Usa este teléfono en create_appointment (customer_phone) cuando el cliente no lo repita."
        if customer_phone else ""
    )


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
    system_prompt = _build_system_prompt(config, customer_phone)

    # CASO-04: cuando el mensaje responde a un recordatorio 24h/2h, el agente
    # interpreta la respuesta del cliente ("1/2/3" o variantes) en ese contexto
    # y debe reportar reminder_action para que Laravel actualice confirmed_at.
    reminder_intent = None
    if reminder_pending:
        reminder_intent = _detect_reminder_intent(message)
        if reminder_intent == "CONFIRM":
            return {
                "reply": (
                    "¡Perfecto! Tu cita ha sido confirmada con éxito. "
                    "Nos vemos en tu cita. ¿Necesitas algo más?"
                ),
                "tool_calls": [],
                "assistant_embedding": None,
                "conversation_id": conversation_id,
                "urgency_level": "NORMAL",
                "provider_error": None,
                "reminder_action": "CONFIRM",
            }

    rubro = _detect_rubro(message, context)
    tools = _tools_for_rubro(rubro)
    logger.info("Rubro detectado: %s (tools=%d)", rubro, len(tools))

    # CRUD espontáneo: si el cliente quiere ver/reagendar/cancelar sus citas
    # (fuera del flujo de recordatorio), habilitamos SIEMPRE las tools completas
    # aunque el rubro sea generico/compraventa (el cliente ya tiene citas reales
    # y necesita get_customer_appointments + reschedule_or_cancel_appointment).
    manage_intent = None
    if not reminder_pending:
        manage_intent = _detect_manage_intent(message, context, conversation_id)
        if manage_intent:
            tools = TOOLS_SCHEMA
            logger.info("Manage intent detectado: %s (tools completas n=%d)", manage_intent, len(tools))

    # CASO-04: si el cliente responde a un recordatorio con intención de
    # reprogramar/cancelar, SIEMPRE habilitamos las tools completas (aunque el
    # rubro sea generico, porque el cliente ya tiene una cita real y necesita
    # la tool reschedule_or_cancel_appointment).
    if reminder_pending and reminder_intent in ("RESCHEDULE", "CANCEL"):
        tools = TOOLS_SCHEMA
        logger.info("Reminder RESCHEDULE/CANCEL: tools completas habilitadas (n=%d)", len(tools))

    # CASO-04: para RESCHEDULE/CANCEL se delega al LLM (necesita la tool
    # reschedule_or_cancel_appointment). Se inyecta el contexto del recordatorio
    # en el system prompt para que el modelo sepa que el cliente responde a su
    # recordatorio de la cita appointment_id y cómo actuar ante "2"/"3".
    if reminder_pending and reminder_intent in ("RESCHEDULE", "CANCEL"):
        appt_note = (
            f" (appointment_id={reminder_appointment_id})" if reminder_appointment_id else ""
        )
        system_prompt += (
            "\n\nCONTEXTO DE RECORDATORIO: el cliente está respondiendo a un recordatorio "
            f"de su cita{appt_note} con las opciones '1. confirmar / 2. reprogramar / "
            "3. cancelar'. El cliente ha respondido una opción de REAGENDAMIENTO O "
            "CANCELACIÓN. Para cumplirla DEBES llamar la tool "
            "reschedule_or_cancel_appointment con el appointment_id indicado: "
            "action='RESCHEDULE' si quiere reprogramar (pide la nueva fecha/hora primero "
            "y luego llama la tool con new_datetime_start) o action='CANCEL' si quiere "
            "cancelar. NUNCA respondas que la cita quedó reprogramada/cancelada sin "
            "haber ejecutado la tool."
        )

    # CRUD espontáneo: cuando el cliente quiere ver/reagendar/cancelar sus citas,
    # inyectamos el flujo de gestión en el system prompt para que el modelo liste
    # las citas primero y actúe con appointment_id real (no inventado).
    if manage_intent:
        system_prompt += (
            "\n\nCONTEXTO DE GESTIÓN DE CITAS: el cliente quiere gestionar sus citas "
            f"existentes (intención: {manage_intent}). PARA CUALQUIER ACCIÓN DEBES "
            "empezar llamando get_customer_appointments para listar las citas del "
            "cliente. Presenta las citas numeradas con servicio, fecha, hora y estado. "
            "Si la lista está vacía, dilo amablemente y pregunta si quiere agendar "
            "una cita nueva. IMPORTANTE: las citas cuya fecha ya pasó NO se pueden "
            "reagendar ni cancelar (el sistema las rechaza). Solo ofrece reagendar/"
            "cancelar citas FUTURAS; si el cliente pide gestionar una cita pasada, "
            "explícale que ya ocurrió y ofrécele agendar una cita nueva. "
            "Luego, según lo que pida el cliente:\n"
            "- CANCEL: pide confirmación EXPLÍCITA del cliente antes de cancelar "
            "(ej: '¿Confirmas que deseas cancelar la cita de Depilación del viernes?'), "
            "y solo tras su confirmación llama reschedule_or_cancel_appointment con "
            "action='CANCEL' y el appointment_id exacto.\n"
            "- RESCHEDULE: pregunta la nueva fecha, llama check_availability, presenta "
            "los slots NUMERADOS y, cuando el cliente elija, llama "
            "reschedule_or_cancel_appointment con action='RESCHEDULE', el appointment_id "
            "exacto y new_datetime_start IGUAL al start_time del slot elegido.\n"
            "La acción SOLO es real si la tool devuelve done:true. Si devuelve error, "
            "muestra su detail y ofrece alternativas. NUNCA afirmes que cancelaste o "
            "reagendaste sin haber ejecutado la tool."
        )
        # CRUD espontáneo — REAGENDAMIENTO EN CURSO: el cliente ya eligió la cita a
        # mover y está dando la nueva fecha. Se inyecta el appointment_id/servicio/
        # profesional exactos para que el LLM llame check_availability con los datos
        # reales y NUNCA mueva la cita a un horario que la grilla no haya devuelto
        # (un slot con otra cita ya creada nunca aparece en check_availability).
        pending_manage = get_manage_pending(conversation_id)
        if pending_manage and pending_manage.get("type") == "RESCHEDULE_DATE":
            system_prompt += (
                "\n\nCONTEXTO DE REAGENDAMIENTO EN CURSO: el cliente ya eligió la cita "
                f"{pending_manage.get('label', '')} (appointment_id="
                f"{pending_manage.get('appointment_id')}). Llama check_availability con "
                f"service_id={pending_manage.get('service_id')} y staff_id="
                f"{pending_manage.get('staff_id')} para la fecha que el cliente indique. "
                "Presenta los slots NUMERADOS. La cita SOLO puede moverse a un slot que "
                "check_availability haya devuelto: nunca inventes horas ni ofrezcas un "
                "horario que ya tenga otra cita creada. Cuando el cliente elija un "
                "número, llama reschedule_or_cancel_appointment con action='RESCHEDULE', "
                f"appointment_id={pending_manage.get('appointment_id')} y new_datetime_start "
                "IGUAL al start_time del slot elegido."
            )

    # Rubro en el mensaje actual: el cliente respondió al "dime el rubro" y quiere
    # AGENDAR una cita NUEVA, no gestionar las que tiene. Aunque el historial
    # reciente mencione citas (p.ej. "quiero ver mis citas" de un turno previo),
    # el rubro cierra la gestión y abre el flujo de reserva: el LLM NO debe
    # re-listar citas cuando el cliente acaba de indicar el rubro. Se omite si el
    # mensaje actual además pide gestionar ("quiero ver mis citas del taller").
    if not manage_intent and _rubro_from_text(message) != "generico":
        system_prompt += (
            "\n\nCONTEXTO DE RESERVA NUEVA: el cliente acaba de indicar el rubro "
            "para AGENDAR una cita NUEVA. Ignora cualquier intención previa de "
            "ver/reagendar/cancelar citas en el historial: la respuesta actual "
            "cierra la gestión de citas y abre el flujo de RESERVA. Llama "
            "get_services_and_staff y presenta los servicios de ese rubro al "
            "cliente para empezar a agendar."
        )

    # Atajo de selección "1/2/3": si el cliente responde con un número/ordinal
    # y tenemos slots cacheados para la conversación, disparamos
    # create_appointment directamente (sin pasar por el LLM) para evitar
    # alucinación de hora/ID y reducir latencia.
    # NOTA CASO-04: en contexto de recordatorio el "1/2/3" NO es selección de
    # slot (es confirmación de asistencia), así que se omite el atajo para no
    # agendar una cita nueva.
    #
    # CRUD espontáneo: ANTES del atajo de reserva probamos el atajo determinista
    # de gestión de citas (selección de cita / confirmación de cancelación /
    # selección de slot de reagendamiento). Va primero porque un número en un
    # flujo de CANCEL/RESCHEDULE NO es una reserva nueva.
    direct_manage = None
    if not reminder_pending:
        try:
            direct_manage = await _try_direct_manage(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                context=context,
                conversation_id=conversation_id,
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct manage attempt failed", exc_info=True)
            direct_manage = None

    if direct_manage is not None:
        return direct_manage

    direct = None
    if not reminder_pending:
        try:
            direct = await _try_direct_book(
                message=message,
                tenant_id=tenant_id,
                customer_phone=customer_phone,
                customer_id=customer_id,
                context=context,
                conversation_id=conversation_id,
                http_client=http_client,
            )
        except Exception:
            logger.warning("Direct book attempt failed", exc_info=True)
            direct = None

    if direct is not None:
        tool_result = direct.get("result") or {}
        tool_error = direct.get("error")
        appt_id = tool_result.get("id") if isinstance(tool_result, dict) else None
        if tool_error:
            logger.warning("Direct book tool error: %s", tool_error)
            reply = (
                "No pude agendar la cita en ese horario. Puede que ya esté "
                "ocupado o que falte un dato. Escribe de nuevo qué día y hora "
                "preferís y reviso disponibilidad."
            )
        else:
            # Confirmación concreta con el slot real seleccionado
            stored = get_stored_slots(conversation_id) or {}
            slot_idx = _detect_slot_selection(message) or 0
            slots = stored.get("slots") or []
            slot = slots[slot_idx - 1] if 0 < slot_idx <= len(slots) else {}
            start_time = slot.get("start_time", "")
            # tomar parte HH:MM de ISO start_time para mensaje amable
            time_str = start_time[11:16] if len(start_time) >= 16 else start_time
            reply = (
                f"¡Listo! ✅ Tu cita quedó agendada para las {time_str} (UTC). "
                f"ID de cita: {appt_id}. Estado: Pendiente de pago. "
                "¿Necesitas algo más?"
            )
        return {
            "reply": reply,
            "tool_calls": [{
                "tool": "create_appointment",
                "arguments": {},
                "result": tool_result,
                "duration_ms": direct.get("duration_ms", 0),
            }],
            "assistant_embedding": None,
            "conversation_id": conversation_id,
            "urgency_level": "NORMAL",
            "provider_error": None,
        }

    provider_name = (config.get("provider_name") or "gemini").lower()
    model_name = config.get("llm_model_name") or config.get("model_name") or settings.gemini_model
    temperature = float(config.get("temperature", 0.7))
    max_output_tokens = config.get("max_output_tokens", 1024)
    top_p = float(config.get("top_p", 0.95))

    # API key: prioriza la descifrada por KeyResolver (multi-tenant DB).
    # Fallback: settings.gemini_api_key del .env (legacy / sin provider_id).
    api_key = config.get("resolved_api_key") or settings.gemini_api_key

    try:
        provider = provider_factory(
            provider_name=provider_name,
            api_key=api_key,
            model_name=model_name,
            config={"base_url": (config.get("provider_config") or {}).get("base_url")},
        )
    except NotImplementedProviderException as exc:
        logger.error("Unknown provider '%s', falling back to gemini: %s", provider_name, exc)
        provider = provider_factory("gemini", api_key, model_name)

    tool_calls_trace: list[dict] = []
    urgency_level = "NORMAL"
    final_text = ""
    reschedule_cancel_done = False
    provider_error: str | None = None

    history: list[dict] = []
    for item in context or []:
        item = dict(item)
        if item.get("role") in ("assistant", "model"):
            item["role"] = "model"
        history.append(item)

    last_tool_signature = None
    repeated_count = 0
    empty_reply_count = 0
    is_first_iteration = True
    appointment_created = False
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
            )
        except Exception as exc:
            # Capturar el mensaje real del provider para que el caller
            # pueda mostrar un error útil (e.g. key inválida de Gemini,
            # cuota agotada, modelo deprecado).
            provider_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            error_class = type(exc).__name__
            error_text = str(exc).lower()

            # Mensaje contextual según el tipo de error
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
                "urgency_level": urgency_level,
                "provider_error": provider_error,
                "reminder_action": reminder_intent if reminder_pending else None,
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

        # Filtrar tool calls mal formados: qwen2.5:3b (y modelos chicos en gral)
        # a veces devuelve {"name": "", "arguments": {}} — ignorar esos.
        # También ignoramos llamadas a tools que exigen argumentos obligatorios
        # (create_appointment, check_availability, reschedule_or_cancel) cuando
        # vienen con parámetros vacíos o faltantes (evita cancelar/agendar citas
        # fantasma). get_services_and_staff sí es válida con args vacíos.
        #
        # ANTI-ALUCINACIÓN DE SLOTS: si hay slots cacheados (grilla real que
        # devolvió check_availability en esta conversación), create_appointment
        # SOLO puede usar un datetime_start que exista en esa grilla. Si el
        # modelo inventa una hora (bug 10-ago-2026: cita a 5:45pm con slots
        # reales hasta 4:45pm), se rechaza la tool call y se fuerza una
        # iteración correctiva inyectando los slots reales en el historial.
        stored_slots = get_stored_slots(conversation_id)
        slot_guard_rejected = False
        valid_calls = []
        for tc in (response.tool_calls or []):
            name = tc.get("name")
            args = tc.get("arguments") or {}
            if not name or _missing_required_args(name, args):
                continue
            if (
                name == "create_appointment"
                and stored_slots
                and stored_slots.get("tenant_id") == tenant_id
                and not _datetime_start_matches_stored_slots(args.get("datetime_start"), stored_slots)
            ):
                logger.warning(
                    "SLOT-GUARD: create_appointment con datetime_start=%r no está en los slots cacheados. Rechazado.",
                    args.get("datetime_start"),
                )
                slot_guard_rejected = True
                continue
            # ANTI-ALUCINACIÓN DE SLOTS (reschedule): igual que con
            # create_appointment, si hay slots cacheados en la conversación,
            # reschedule_or_cancel_appointment SOLO puede mover la cita a un
            # start_time que exista en esa grilla real. Si el modelo inventa
            # una hora (o no pasó por check_availability), se rechaza la tool
            # call y se fuerza iteración correctiva. Se aplica solo si hay
            # cache; si no lo hay (p.ej. flujo de recordatorio sin check de
            # disponibilidad previo), no se bloquea.
            if (
                name == "reschedule_or_cancel_appointment"
                and args.get("action") == "RESCHEDULE"
                and stored_slots
                and stored_slots.get("tenant_id") == tenant_id
                and not _datetime_start_matches_stored_slots(args.get("new_datetime_start"), stored_slots)
            ):
                logger.warning(
                    "SLOT-GUARD: reschedule con new_datetime_start=%r no está en los slots cacheados. Rechazado.",
                    args.get("new_datetime_start"),
                )
                slot_guard_rejected = True
                continue
            valid_calls.append(tc)

        if slot_guard_rejected:
            slots_txt = ", ".join(
                s.get("start_time", "") for s in (stored_slots.get("slots") or [])
            )
            history.append({"role": "user", "content": (
                f"Importante: la hora de la cita que intentaste NO está disponible. "
                f"Los únicos datetime_start válidos (los que devolvió check_availability) son: {slots_txt}. "
                "Usa create_appointment o reschedule_or_cancel_appointment SOLO con uno de esos datetime_start exactos."
            )})
            continue

        if valid_calls:
            history.append({
                "role": "model",
                "content": response.text or "",
                "reasoning_content": getattr(response, "reasoning_content", None),
                "tool_calls": valid_calls,
            })
        if valid_calls:
            for tc in valid_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("arguments") or {}

                # Inyectar el rubro detectado en get_services_and_staff si el
                # modelo no lo envía, para que el catálogo se filtre correctamente.
                if tool_name == "get_services_and_staff" and rubro != "generico":
                    tool_args.setdefault("rubro", rubro)

                logger.info("Tool call: %s(%s)", tool_name, tool_args)

                result = await execute_tool(
                    tool_name, tool_args, tenant_id, http_client, customer_phone, customer_id
                )

                # Cachea los slots devueltos por check_availability para que
                # el atajo "1/2/3" del siguiente mensaje pueda disparar
                # create_appointment sin depender del LLM.
                if tool_name == "check_availability":
                    cr = result.get("result") or {}
                    if isinstance(cr, dict) and cr.get("slots"):
                        store_slots(
                            conversation_id=conversation_id,
                            tenant_id=tenant_id,
                            service_id=tool_args.get("service_id", ""),
                            staff_id=tool_args.get("staff_id"),
                            slots=cr["slots"],
                        )

                # CRUD espontáneo: cachea las citas listadas para que el atajo
                # determinista mapee la respuesta numerada del cliente ("2") a
                # la cita concreta sin depender de otra ronda con el LLM.
                if tool_name == "get_customer_appointments" and not get_manage_pending(conversation_id):
                    cr = result.get("result") or {}
                    if isinstance(cr, dict) and isinstance(cr.get("appointments"), list):
                        appts = cr["appointments"]
                        store_appointments(conversation_id, tenant_id, appts)
                        if not appts:
                            logger.info("get_customer_appointments: sin citas para el cliente")

                tool_calls_trace.append({
                    "tool": tool_name,
                    "arguments": tool_args,
                    "result": result.get("result"),
                    "duration_ms": result.get("duration_ms", 0),
                })

                if result.get("error"):
                    logger.warning("Tool %s error: %s", tool_name, result["error"])

                # Agregar tool_response al historial con rol "tool"
                tool_result_content = json.dumps({
                    "tool": tool_name,
                    "result": result.get("result"),
                    "error": result.get("error"),
                })
                history.append({
                    "role": "tool",
                    "content": tool_result_content,
                })

                if tool_name == "create_appointment":
                    urgency_level = tool_args.get("urgency_level", "NORMAL")
                    created = result.get("result") or {}
                    if not result.get("error") and isinstance(created, dict) and created.get("id"):
                        appointment_created = True
                        # La reserva nueva invalida el marcador NO_FUTURE previo
                        # ("no tienes citas futuras para gestionar").
                        store_manage(conversation_id, None)

                # CASO-04 / CRUD: trackear si la tool de reprogramar/cancelar se
                # ejecutó con éxito (done:true), para no reportar reminder_action
                # ni confirmar al cliente si el modelo solo dijo que lo hizo sin
                # llamar la tool o si esta devolvió error de negocio (anti-alucinación).
                if tool_name == "reschedule_or_cancel_appointment":
                    rr = result.get("result") or {}
                    if (
                        not result.get("error")
                        and isinstance(rr, dict)
                        and rr.get("done") is True
                    ):
                        reschedule_cancel_done = True
                        # La gestión se completó: limpiar el estado y la lista
                        # cacheada para no reutilizar citas/slots obsoletos.
                        store_manage(conversation_id, None)
                        clear_stored_appointments(conversation_id)

            # Anti-loop: si llama a la misma tool con los mismos args 2 veces seguidas,
            # forzar respuesta final (modelo está atrapado).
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

        # Respuesta vacía del modelo (big-pickle/DeepSeek en thinking mode a veces
        # devuelve texto vacío): reintenta una vez pidiendo explícitamente un texto.
        # También descarta respuestas que filtran notación interna de tool_call
        # como texto ("tool_call function get_services_and_staff() {}"), que son
        # alucinaciones del modelo, no mensajes para el cliente.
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
            logger.warning("Empty model response, retrying with explicit instruction.")
            history.append({"role": "user", "content": (
                "Por favor responde al cliente con un mensaje de texto breve y directo "
                "en español. Si necesitas datos, usa las tools; si no, responde con texto."
            )})
            continue

        # Anti-alucinación (estricto): el modelo a veces confirma una cita
        # sin llamar create_appointment (inventando el ID), o la PROMETE
        # ("voy a agendar") sin ejecutarla. En ambos casos forzamos una
        # iteración correctiva SÓLO si detectamos tokens EXPLÍCITOS y aún no
        # se creó la cita.
        if not appointment_created and (
            _is_confirmed_appointment_text(final_text) or _is_booking_promise_text(final_text)
        ):
            logger.warning("Hallucinated/promised appointment confirmation detected. Forcing create_appointment.")
            history.append({"role": "user", "content": (
                "Importante: NO has creado la cita todavía. La cita SOLO existe si "
                "llamas a create_appointment y esta tool devuelve un ID. Usa la tool "
                "create_appointment AHORA con los datos que ya tienes "
                "(customer_name, customer_phone, service_id, staff_id, datetime_start). "
                "No respondas al cliente hasta ejecutar la tool."
            )})
            continue

        # CASO-04 / CRUD ANTI-ALUCINACIÓN: si el cliente respondió "2"/"3" al
        # recordatorio (o pidió en chat libre reagendar/cancelar) y el modelo
        # afirma que reprogramó/canceló la cita SIN haber ejecutado
        # reschedule_or_cancel_appointment con éxito, forzamos iteración
        # correctiva (igual que con create_appointment).
        manage_reschedule_cancel = manage_intent in ("RESCHEDULE", "CANCEL")
        if (
            (reminder_pending and reminder_intent in ("RESCHEDULE", "CANCEL"))
            or manage_reschedule_cancel
        ) and not reschedule_cancel_done and _is_reschedule_cancel_text(final_text):
            logger.warning(
                "Hallucinated reschedule/cancel. Forcing tool call. text=%r",
                final_text[:100],
            )
            history.append({"role": "user", "content": (
                "Importante: NO has reprogramado ni cancelado la cita todavía. La acción "
                "SOLO es real si llamas a la tool reschedule_or_cancel_appointment y esta "
                "devuelve done:true. Primero lista las citas con get_customer_appointments "
                "si no conoces el appointment_id, y luego ejecuta la tool con el "
                "appointment_id real. No respondas al cliente hasta ejecutar la tool."
            )})
            continue

        break

    assistant_embedding = None
    empty_response = not bool((final_text or "").strip())

    # --- ANTI-ALUCINACIÓN FINAL: nunca devolver confirmación de cita sin haberla creado ---
    is_promise_or_confirm = (
        _is_confirmed_appointment_text(final_text) or _is_booking_promise_text(final_text)
    )
    if not appointment_created and is_promise_or_confirm:
        logger.warning(
            "Final reply still hallucinates appointment confirmation/promise. "
            "appointment_created=False, replacing with honest fallback. text=%r",
            final_text[:100]
        )
        final_text = (
            "No pude confirmar tu cita en el sistema todavía. "
            "Por favor reintenta indicándome servicio, profesional, fecha y hora "
            "para que la agenda de inmediato."
        )
        empty_response = False

    # CASO-04 / CRUD ANTI-ALUCINACIÓN FINAL: si había intención de
    # reagendar/cancelar (recordatorio o chat libre) y el modelo sigue afirmando
    # la acción sin ejecutar la tool con éxito, reemplazar con fallback honesto
    # (y NO reportar reminder_action).
    if (
        (reminder_pending and reminder_intent in ("RESCHEDULE", "CANCEL"))
        or manage_intent in ("RESCHEDULE", "CANCEL")
    ) and not reschedule_cancel_done and _is_reschedule_cancel_text(final_text):
        logger.warning(
            "Final reply still hallucinates reschedule/cancel. "
            "Replacing with honest fallback. text=%r",
            final_text[:100],
        )
        final_text = (
            "No pude procesar la reprogramación/cancelación de tu cita en el "
            "sistema. Por favor reintenta en unos minutos o escríbenos "
            "'cancelar'/'reprogramar' de nuevo."
        )
        empty_response = False

    if final_text:
        try:
            assistant_embedding = await generate_embedding(
                final_text, settings, task_type="RETRIEVAL_DOCUMENT"
            )
        except Exception:
            logger.warning("Failed to generate assistant embedding")

    # CASO-04: reportar la acción de recordatorio solo si se ejecutó realmente
    # (CONFIRM se maneja arriba sin tools; RESCHEDULE/CANCEL exigen la tool OK).
    reminder_action = None
    if reminder_pending:
        if reminder_intent == "CONFIRM":
            reminder_action = "CONFIRM"
        elif reschedule_cancel_done and reminder_intent in ("RESCHEDULE", "CANCEL"):
            reminder_action = reminder_intent

    return {
        "reply": final_text or "Disculpa, no te escuché bien. ¿Podés repetir? Por ejemplo: 'quiero agendar una cita' o '¿qué horarios tienen?'.",
        "tool_calls": tool_calls_trace,
        "assistant_embedding": assistant_embedding,
        "conversation_id": conversation_id,
        "urgency_level": urgency_level,
        "empty_response": empty_response,
        "reminder_action": reminder_action,
    }
