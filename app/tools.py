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
                "name": "reschedule_or_cancel_appointment",
                "description": "Reagenda o cancela una cita existente. Usa esta tool cuando el cliente quiera mover o cancelar una cita ya agendada.",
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
                            "description": "UUID de la cita a modificar",
                        },
                        "new_datetime_start": {
                            "type": "string",
                            "description": "Nueva fecha/hora ISO 8601 (requerido si action=RESCHEDULE)",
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



async def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    tenant_id: str,
    http_client: httpx.AsyncClient,
    customer_phone: str | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    try:
        result = await _dispatch(tool_name, arguments, tenant_id, http_client, customer_phone)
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
) -> dict[str, Any]:
    if tool_name == "get_services_and_staff":
        return await _get_services_and_staff(tenant_id, client, args.get("rubro"))
    elif tool_name == "check_availability":
        return await _check_availability(tenant_id, args, client)
    elif tool_name == "create_appointment":
        return await _create_appointment(tenant_id, args, client, customer_phone)
    elif tool_name == "reschedule_or_cancel_appointment":
        return await _reschedule_or_cancel(tenant_id, args, client)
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


async def _reschedule_or_cancel(
    tenant_id: str, args: dict, client: httpx.AsyncClient
) -> dict:
    action = args["action"]
    appt_id = args["appointment_id"]

    if action == "RESCHEDULE":
        payload = {"new_datetime_start": args["new_datetime_start"]}
        resp = await client.patch(f"/appointments/{appt_id}", json=payload)
    elif action == "CANCEL":
        payload = {}
        if args.get("reason"):
            payload["reason"] = args["reason"]
        resp = await client.delete(f"/appointments/{appt_id}", json=payload)
    else:
        raise ValueError(f"Invalid action: {action}")

    if resp.status_code == 204:
        return {"cancelled": True}
    return resp.json() if resp.status_code in (200, 201) else {"error": resp.text}
