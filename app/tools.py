from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def _has_timezone(value: str) -> bool:
    """True si el ISO ya trae offset de zona horaria (ej: +00:00 o Z)."""
    return value.endswith(("Z", "+00:00", "-00:00")) or bool(
        re.search(r"[+-]\d{2}:?\d{2}$", value)
    )


TOOLS_SCHEMA: list[dict] = [
    {
        "function_declarations": [
            {
                "name": "get_services_and_staff",
                "description": "Obtiene el catálogo de servicios activos y el personal (staff) del tenant. Usa esta tool cuando el cliente pregunte por servicios disponibles, precios, duración o personal del negocio.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rubro": {
                            "type": "string",
                            "enum": ["dental", "taller", "estetica", "compraventa"],
                            "description": "Rubro del negocio: dental, taller, estetica o compraventa. Opcional: si se omite, se devuelve el catálogo del rubro detectado automáticamente.",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "check_availability",
                "description": "Verifica los huecos disponibles para un servicio en una fecha específica. Usa esta tool después de que el cliente indique qué servicio quiere y para qué fecha.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": {
                            "type": "string",
                            "description": "UUID del servicio (obtenido de get_services_and_staff)",
                        },
                        "date": {
                            "type": "string",
                            "description": "Fecha en formato YYYY-MM-DD",
                        },
                        "staff_id": {
                            "type": "string",
                            "description": "UUID del staff (opcional, si el cliente prefiere un profesional específico)",
                        },
                    },
                    "required": ["service_id", "date"],
                },
            },
            {
                "name": "create_appointment",
                "description": "Crea una cita/agenda para el cliente. Usa esta tool cuando el cliente ya eligió servicio, fecha y hora. Necesita el nombre del cliente.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_phone": {
                            "type": "string",
                            "description": "Teléfono del cliente en formato internacional",
                        },
                        "customer_name": {
                            "type": "string",
                            "description": "Nombre completo del cliente",
                        },
                        "service_id": {
                            "type": "string",
                            "description": "UUID del servicio",
                        },
                        "staff_id": {
                            "type": "string",
                            "description": "UUID del profesional",
                        },
                        "datetime_start": {
                            "type": "string",
                            "description": "Fecha y hora de inicio en formato ISO 8601",
                        },
                        "notes": {
                            "type": "string",
                            "description": "Notas adicionales de la cita",
                        },
                        "urgency_level": {
                            "type": "string",
                            "enum": ["NORMAL", "HIGH", "EMERGENCY"],
                            "description": "Nivel de urgencia (default NORMAL)",
                        },
                    },
                    "required": [
                        "customer_phone",
                        "customer_name",
                        "service_id",
                        "staff_id",
                        "datetime_start",
                    ],
                },
            },
            {
                "name": "get_customer_appointments",
                "description": "Obtiene las citas existentes del cliente (futuras por defecto). Usa esta tool cuando el cliente pregunte por sus citas, quiera ver qué turnos tiene, o quiera reagendar o cancelar una cita existente (primero lista sus citas para conocer el appointment_id).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "future_only": {
                            "type": "boolean",
                            "description": "Si es true, solo devuelve citas futuras (default true). Pásalo como false si el cliente pregunta por citas pasadas.",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "reschedule_or_cancel_appointment",
                "description": "Reagenda o cancela una cita existente. Usa esta tool cuando el cliente quiera mover o cancelar una cita ya agendada. Para CANCEL exige confirmación explícita del cliente antes de ejecutarla.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["RESCHEDULE", "CANCEL"],
                            "description": "Acción a realizar",
                        },
                        "appointment_id": {
                            "type": "string",
                            "description": "UUID de la cita a modificar (obtenido de get_customer_appointments o del recordatorio)",
                        },
                        "new_datetime_start": {
                            "type": "string",
                            "description": "Nueva fecha/hora ISO 8601 (requerido si action=RESCHEDULE; debe ser un slot real devuelto por check_availability)",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Motivo del cambio o cancelación",
                        },
                    },
                    "required": ["action", "appointment_id"],
                },
            },
        ],
    },
]


# ---------------------------------------------------------------------------
# Cache efímero de slots mostrados al cliente (in-memory, TTL 10 min)
# ---------------------------------------------------------------------------
# Lo usa el parser de selección "1/2/3" en agent.process() para mapear la
# respuesta corta del cliente al slot concreto y disparar create_appointment
# sin depender de otra ronda con el LLM (que puede alucinar IDs/horas).
#
# Estructura: {conversation_id: {"slots": [...], "service_id": ..., "staff_id": ..., "tenant_id": ..., "ts": float}}

_SLOT_CACHE: dict[str, dict] = {}
_SLOT_CACHE_TTL = 600  # 10 min


def _now_ts() -> float:
    return time.time()


def store_slots(
    conversation_id: str | None,
    tenant_id: str,
    service_id: str,
    staff_id: str | None,
    slots: list[dict],
) -> None:
    if not conversation_id:
        return
    _SLOT_CACHE[conversation_id] = {
        "slots": slots,
        "service_id": service_id,
        "staff_id": staff_id,
        "tenant_id": tenant_id,
        "ts": _now_ts(),
    }
    # Limpieza básica de entradas expiradas
    for cid, entry in list(_SLOT_CACHE.items()):
        if _now_ts() - entry["ts"] > _SLOT_CACHE_TTL:
            _SLOT_CACHE.pop(cid, None)


def get_stored_slots(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _SLOT_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry["ts"] > _SLOT_CACHE_TTL:
        _SLOT_CACHE.pop(conversation_id, None)
        return None
    return entry


# ---------------------------------------------------------------------------
# CRUD espontáneo — cache de citas listadas + estado de la gestión en curso
# ---------------------------------------------------------------------------
# get_customer_appointments lista las citas del cliente numeradas; el atajo
# determinista de agent._try_direct_manage mapea la respuesta corta del cliente
# ("2", "primera", ...) a una cita concreta y avanza el flujo de CANCEL/RESCHEDULE
# sin depender de otra ronda con el LLM (que pierde el contexto de la lista).
#
# Estructura:
#   _APPOINTMENTS_CACHE[conversation_id] = {"appointments": [...], "tenant_id", "ts"}
#   _MANAGE_CACHE[conversation_id] = {"pending": {...}, "ts"}
#   pending: {"type": "CANCEL_CONFIRM"|"RESCHEDULE_DATE", "appointment_id", ...}

_APPOINTMENTS_CACHE: dict[str, dict] = {}
_APPOINTMENTS_CACHE_TTL = 600  # 10 min
_MANAGE_CACHE: dict[str, dict] = {}
_MANAGE_CACHE_TTL = 600  # 10 min


def store_appointments(
    conversation_id: str | None,
    tenant_id: str,
    appointments: list[dict],
) -> None:
    if not conversation_id:
        return
    _APPOINTMENTS_CACHE[conversation_id] = {
        "appointments": appointments,
        "tenant_id": tenant_id,
        "ts": _now_ts(),
    }
    for cid, entry in list(_APPOINTMENTS_CACHE.items()):
        if _now_ts() - entry["ts"] > _APPOINTMENTS_CACHE_TTL:
            _APPOINTMENTS_CACHE.pop(cid, None)


def get_stored_appointments(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _APPOINTMENTS_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry["ts"] > _APPOINTMENTS_CACHE_TTL:
        _APPOINTMENTS_CACHE.pop(conversation_id, None)
        return None
    return entry


def clear_stored_appointments(conversation_id: str | None) -> None:
    if conversation_id:
        _APPOINTMENTS_CACHE.pop(conversation_id, None)


def store_manage(conversation_id: str | None, pending: dict | None) -> None:
    """Guarda (o limpia, si pending es None) el estado de la gestión de citas
    en curso para la conversación."""
    if not conversation_id:
        return
    if pending is None:
        _MANAGE_CACHE.pop(conversation_id, None)
        return
    _MANAGE_CACHE[conversation_id] = {"pending": pending, "ts": _now_ts()}
    for cid, entry in list(_MANAGE_CACHE.items()):
        if _now_ts() - entry["ts"] > _MANAGE_CACHE_TTL:
            _MANAGE_CACHE.pop(cid, None)


def get_manage_pending(conversation_id: str | None) -> dict | None:
    if not conversation_id:
        return None
    entry = _MANAGE_CACHE.get(conversation_id)
    if not entry:
        return None
    if _now_ts() - entry["ts"] > _MANAGE_CACHE_TTL:
        _MANAGE_CACHE.pop(conversation_id, None)
        return None
    return entry.get("pending")



async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    tenant_id: str,
    http_client: httpx.AsyncClient,
    customer_phone: str | None = None,
    customer_id: str | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    try:
        result = await _dispatch(
            tool_name, arguments, tenant_id, http_client, customer_phone, customer_id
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
    customer_phone: str | None = None,
    customer_id: str | None = None,
) -> dict[str, Any]:
    if tool_name == "get_services_and_staff":
        return await _get_services_and_staff(tenant_id, client, args.get("rubro"))
    elif tool_name == "check_availability":
        return await _check_availability(tenant_id, args, client)
    elif tool_name == "create_appointment":
        return await _create_appointment(tenant_id, args, client, customer_phone)
    elif tool_name == "get_customer_appointments":
        return await _get_customer_appointments(tenant_id, customer_id, client, args)
    elif tool_name == "reschedule_or_cancel_appointment":
        return await _reschedule_or_cancel(tenant_id, args, client, customer_id)
    else:
        raise ValueError(f"Unknown tool: {tool_name}")


async def _get_services_and_staff(tenant_id: str, client: httpx.AsyncClient, rubro: str | None = None) -> dict:
    params = {"rubro": rubro} if rubro else {}
    svc_resp = await client.get(f"/tenants/{tenant_id}/services", params=params)
    staff_resp = await client.get(f"/tenants/{tenant_id}/staff", params=params)

    return {
        "services": svc_resp.json() if svc_resp.status_code == 200 else [],
        "staff": staff_resp.json() if staff_resp.status_code == 200 else [],
    }


async def _check_availability(
    tenant_id: str, args: dict, client: httpx.AsyncClient
) -> dict:
    payload = {
        "service_id": args["service_id"],
        "date": args["date"],
    }
    if args.get("staff_id"):
        payload["staff_id"] = args["staff_id"]

    resp = await client.post(f"/tenants/{tenant_id}/availability", json=payload)
    if resp.status_code != 200:
        return {"error": resp.text}

    data = resp.json()
    slots = data.get("slots") or []
    # Maintener el slot original (staff_id + start_time) para create_appointment
    # y agregar un índice legible para que el modelo presente
    # "1. 9:00am", "2. 10:00am", etc.
    numbered = []
    for idx, slot in enumerate(slots, start=1):
        entry = dict(slot)
        entry["index"] = idx
        numbered.append(entry)

    return {"date": data.get("date"), "slots": numbered}


async def _create_appointment(
    tenant_id: str, args: dict, client: httpx.AsyncClient, customer_phone: str | None = None
) -> dict:
    # Si el modelo no incluye el teléfono (o lo pone vacío), se rellena con el
    # teléfono conocido del request. Evita que el agente invente el número.
    if not args.get("customer_phone") and customer_phone:
        args["customer_phone"] = customer_phone

    datetime_start = args["datetime_start"]
    # Los slots de check_availability vienen en UTC (offset +00:00). Si el modelo
    # manda un datetime naive, lo interpretamos como UTC para que Laravel no lo
    # convierta usando la TZ de la app (America/Caracas) y lo saque del
    # horario del staff.
    if isinstance(datetime_start, str) and not _has_timezone(datetime_start):
        datetime_start = f"{datetime_start}+00:00"

    payload = {
        "customer_phone": args["customer_phone"],
        "customer_name": args["customer_name"],
        "service_id": args["service_id"],
        "staff_id": args["staff_id"],
        "datetime_start": datetime_start,
    }
    if args.get("notes"):
        payload["notes"] = args["notes"]
    if args.get("urgency_level"):
        payload["urgency_level"] = args["urgency_level"]

    resp = await client.post(f"/tenants/{tenant_id}/appointments", json=payload)
    return resp.json() if resp.status_code in (200, 201) else {"error": resp.text}


async def _get_customer_appointments(
    tenant_id: str, customer_id: str | None, client: httpx.AsyncClient, args: dict
) -> dict:
    if not customer_id:
        return {
            "appointments": [],
            "total": 0,
            "error": {
                "code": "missing_customer",
                "detail": "No se conoce el customer_id de esta conversación. No es posible listar las citas del cliente.",
            },
        }

    params = {}
    # future_only es opt-in: sólo se envía "1" cuando se pide explícitamente.
    # NO enviar "false" (Laravel rechaza 422 la cadena "false"; "0"/omitido =
    # devuelve todas las citas, que es lo que queremos al gestionarlas).
    if args.get("future_only"):
        params["future_only"] = "1"

    resp = await client.get(
        f"/tenants/{tenant_id}/customers/{customer_id}/appointments", params=params
    )
    if resp.status_code != 200:
        try:
            body = resp.json()
        except Exception:
            body = {}
        return {
            "appointments": [],
            "total": 0,
            "error": {
                "code": _problem_code(body, resp.status_code, "LIST"),
                "detail": body.get("detail") or f"Error {resp.status_code} al listar citas.",
            },
        }

    data = resp.json() or {}
    return {
        "appointments": data.get("appointments") or [],
        "total": data.get("total", 0),
    }


def _problem_code(body: dict, status: int, action: str) -> str:
    """Deriva un código de error estable a partir del body problem+json que
    devuelve Laravel (o del status HTTP como fallback)."""
    type_uri = str(body.get("type") or "")
    if "already-cancelled" in type_uri:
        return "already_cancelled"
    if "cancellation-window" in type_uri:
        return "cancellation_window"
    if "booking-conflict" in type_uri:
        return "booking_conflict"
    if "booking-rule-violation" in type_uri:
        errors = body.get("errors") or {}
        if errors.get("code") == "PAST_APPOINTMENT":
            return "past_appointment"
        return "booking_conflict"
    if "customer-not-found" in type_uri:
        return "customer_not_found"
    if "forbidden" in type_uri:
        return "forbidden"
    if status == 409:
        return "already_cancelled" if action == "CANCEL" else "booking_conflict"
    if status == 422:
        return "cancellation_window" if action == "CANCEL" else "booking_conflict"
    if status == 403:
        return "forbidden"
    if status == 404:
        return "not_found"
    return "unknown"


async def _reschedule_or_cancel(
    tenant_id: str, args: dict, client: httpx.AsyncClient, customer_id: str | None = None
) -> dict:
    action = args["action"]
    appt_id = args["appointment_id"]

    # Ownership: Laravel valida que la cita pertenezca a este customer.
    params = {"customer_id": customer_id} if customer_id else {}

    if action == "RESCHEDULE":
        payload = {"new_datetime_start": args["new_datetime_start"]}
        resp = await client.patch(f"/appointments/{appt_id}", json=payload, params=params)
    elif action == "CANCEL":
        resp = await client.delete(f"/appointments/{appt_id}", params=params)
    else:
        raise ValueError(f"Invalid action: {action}")

    if resp.status_code == 204:
        return {
            "action": action,
            "done": True,
            "appointment_id": appt_id,
            "status": "CANCELLED",
        }

    if resp.status_code in (200, 201):
        try:
            body = resp.json() or {}
        except Exception:
            body = {}
        return {
            "action": action,
            "done": True,
            "appointment_id": body.get("appointment_id") or body.get("id") or appt_id,
            "new_start_time": body.get("start_time"),
            "status": body.get("status", "CANCELLED" if action == "CANCEL" else "CONFIRMED"),
        }

    try:
        body = resp.json() or {}
    except Exception:
        body = {}
    return {
        "action": action,
        "done": False,
        "appointment_id": appt_id,
        "error": {
            "code": _problem_code(body, resp.status_code, action),
            "detail": body.get("detail")
            or (
                "La cita ya estaba cancelada."
                if action == "CANCEL" and resp.status_code == 409
                else "No se pudo completar la acción sobre la cita."
            ),
        },
    }
