from __future__ import annotations

import asyncio
import httpx
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agent import (
    _enforce_service_continuity,
    _explicit_service_change_request,
    _strip_accent,
)
from app.tools import (
    _SERVICES_CACHE,
    _SLOT_CACHE,
    _create_appointment,
    get_stored_slots,
    store_services_cache,
    store_slots,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    _SLOT_CACHE.clear()
    _SERVICES_CACHE.clear()
    yield
    _SLOT_CACHE.clear()
    _SERVICES_CACHE.clear()


def _slots_cache(conv: str, service_id: str = "svc-frenos", staff_id: str = "staff-1") -> None:
    store_slots(
        conv,
        "taller_01",
        service_id,
        staff_id,
        "2026-09-12",
        [
            {
                "start_time": "2026-09-12T14:00:00Z",
                "staff_id": staff_id,
                "staff_name": "Mec. Torres",
            },
        ],
    )


def _services_cache(conv: str) -> None:
    store_services_cache(conv, "taller_01", [
        {"id": "svc-frenos", "name": "Reparación de Frenos"},
        {"id": "svc-aceite", "name": "Cambio de Aceite"},
        {"id": "svc-suspension", "name": "Suspensión y Alineación"},
    ])


# ---------------------------------------------------------------------------
# _strip_accent: normalización de tildes para cotejo de nombres
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source,expected", [
    ("Reparación de Frenos", "Reparacion de Frenos"),
    ("Cambio de Aceite", "Cambio de Aceite"),
    ("Mantenimiento Único", "Mantenimiento Unico"),
    ("", ""),
    (None, ""),
])
def test_strip_accent(source, expected):
    assert _strip_accent(source) == expected


# ---------------------------------------------------------------------------
# _enforce_service_continuity
# ---------------------------------------------------------------------------
def test_keeps_same_service_unchanged():
    conv = "conv-1"
    _slots_cache(conv)
    args = {
        "service_id": "svc-frenos",
        "staff_id": "staff-1",
        "date": "2026-09-12",
    }
    result = _enforce_service_continuity(conv, args, "¿qué horarios te quedan?")
    assert result == args


def test_forces_current_service_when_llm_switches_after_conflict():
    """Bug real: tras un conflicto de slot el usuario pregunta 'qué horarios te
    quedan' y el LLM intentaba consultar 'Cambio de Aceite' en vez del servicio
    en curso 'Reparación de Frenos'."""
    conv = "conv-conflicto"
    _slots_cache(conv)  # en curso: svc-frenos / staff-1
    _services_cache(conv)
    args = {
        "service_id": "svc-aceite",
        "staff_id": "staff-2",
        "date": "2026-09-12",
    }
    result = _enforce_service_continuity(conv, args, "¿qué horarios te quedan?")
    assert result["service_id"] == "svc-frenos"
    assert result["staff_id"] == "staff-1"
    assert result["date"] == "2026-09-12"


def test_forces_current_service_when_user_reasks_availability():
    conv = "conv-2"
    _slots_cache(conv)
    _services_cache(conv)
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(conv, args, "hay disponibilidad para hoy?")
    assert result["service_id"] == "svc-frenos"


def test_allows_explicit_service_change_by_name():
    conv = "conv-3"
    _slots_cache(conv)  # en curso: frenos
    _services_cache(conv)
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(conv, args, "mejor quiero el cambio de aceite")
    assert result["service_id"] == "svc-aceite"


def test_allows_explicit_service_change_phrase():
    conv = "conv-4"
    _slots_cache(conv)
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(conv, args, "quiero ver otro servicio")
    assert result["service_id"] == "svc-aceite"


def test_allows_explicit_service_change_by_name_with_accent():
    conv = "conv-5"
    _slots_cache(conv)  # en curso: frenos
    _services_cache(conv)
    args = {"service_id": "svc-suspension", "date": "2026-09-13"}
    result = _enforce_service_continuity(
        conv, args, "mejor quiero la suspensión y alineación"
    )
    assert result["service_id"] == "svc-suspension"


def test_no_conversation_returns_args_unchanged():
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(None, args, "qué horarios te quedan")
    assert result == args


def test_no_cached_service_returns_args_unchanged():
    conv = "conv-6"
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(conv, args, "qué horarios te quedan")
    assert result == args


def test_reminder_pending_disables_guard():
    conv = "conv-7"
    _slots_cache(conv)
    args = {"service_id": "svc-aceite", "date": "2026-09-13"}
    result = _enforce_service_continuity(
        conv, args, "qué horarios te quedan", reminder_pending=True
    )
    assert result == args


def test_missing_service_id_returns_args_unchanged():
    conv = "conv-8"
    _slots_cache(conv)
    args = {"date": "2026-09-13"}
    result = _enforce_service_continuity(conv, args, "qué horarios te quedan")
    assert result == args


# ---------------------------------------------------------------------------
# _explicit_service_change_request
# ---------------------------------------------------------------------------
def test_explicit_change_by_name_positive():
    conv = "conv-9"
    _slots_cache(conv)  # en curso: frenos
    _services_cache(conv)
    assert _explicit_service_change_request("quiero el cambio de aceite", conv) is True


def test_explicit_change_by_name_negative_for_current_service():
    conv = "conv-10"
    _slots_cache(conv)  # en curso: frenos
    _services_cache(conv)
    assert _explicit_service_change_request("la reparación de frenos", conv) is False


def test_availability_requery_is_not_a_change():
    conv = "conv-11"
    _slots_cache(conv)
    _services_cache(conv)
    for msg in ("qué horarios te quedan", "hay disponibilidad?", "ahora sí, muéstrame"):
        assert _explicit_service_change_request(msg, conv) is False, msg


def test_explicit_change_phrase_positive():
    conv = "conv-12"
    _slots_cache(conv)
    assert _explicit_service_change_request("quiero ver otro servicio", conv) is True
    assert _explicit_service_change_request("cambiar de servicio", conv) is True
    assert _explicit_service_change_request("¿tienes otro?", conv) is True


# ---------------------------------------------------------------------------
# Regresión E2E 28-sep-2026: el guard NO debe secuestrar un cambio de servicio
# explícito en un turno previo, ni dejar que un slot cache "servicio en curso"
# stale (de una reserva YA completada) fuerce de vuelta el servicio viejo.
# ORIGEN: "para hoy en la tarde" / "que horario tenes..." (Limpieza Dental)
# respondían 2× con el fallback "Tengo la información que necesitaba" porque el
# SERVICE-GUARD forzaba check_availability de Limpieza (…102) → Consulta (…101,
# servicio de una cita previa ya creada) 3 veces → anti-loop del LLM.
# ---------------------------------------------------------------------------
def _clinic_slots(conv: str, service_id: str = "svc-consulta") -> None:
    store_slots(
        conv,
        "clinic_dent_01",
        service_id,
        "staff-1",
        "2026-09-28",
        [
            {
                "start_time": "2026-09-28T13:00:00Z",
                "staff_id": "staff-1",
                "staff_name": "Dra. Pérez",
            },
        ],
    )


def _clinic_services(conv: str) -> None:
    store_services_cache(conv, "clinic_dent_01", [
        {"id": "svc-consulta", "name": "Consulta General"},
        {"id": "svc-limpieza", "name": "Limpieza Dental"},
    ])


def test_guard_respects_explicit_service_change_from_previous_turn():
    """El cliente dijo 'deseo realizarme una limpieza dental' (turno previo) y
    el turno actual solo dice 'para hoy en la tarde'. El LLM consulta Limpieza
    (svc-limpieza) y el guard NO debe forzarlo a Consulta (en curso stale)."""
    conv = "conv-cambio-previo"
    _clinic_slots(conv)  # en curso cacheado: svc-consulta
    _clinic_services(conv)
    args = {"service_id": "svc-limpieza", "date": "2026-09-28"}
    result = _enforce_service_continuity(
        conv,
        args,
        "para hoy en la tarde",
        recent_user_messages=["deseo realizarme una limpieza dental"],
    )
    assert result == args
    assert result["service_id"] == "svc-limpieza"


def test_guard_still_forces_when_no_previous_change_named():
    """Control: sin turno previo que nombre otro servicio, el guard SÍ fuerza el
    servicio en curso (comportamiento original intacto)."""
    conv = "conv-control"
    _clinic_slots(conv)  # en curso: svc-consulta
    _clinic_services(conv)
    args = {"service_id": "svc-limpieza", "date": "2026-09-28"}
    result = _enforce_service_continuity(
        conv,
        args,
        "para hoy en la tarde",
        recent_user_messages=["¿como estás?", "ok"],
    )
    assert result["service_id"] == "svc-consulta"


def test_guard_respects_change_phrase_from_previous_turn():
    conv = "conv-cambio-frase"
    _clinic_slots(conv)
    _clinic_services(conv)
    args = {"service_id": "svc-limpieza", "date": "2026-09-28"}
    result = _enforce_service_continuity(
        conv,
        args,
        "para hoy en la tarde",
        recent_user_messages=["quiero ver otro servicio", "la limpieza dental"],
    )
    assert result["service_id"] == "svc-limpieza"


@pytest.mark.asyncio
async def test_create_appointment_success_clears_slot_cache():
    """Tras una reserva exitosa, el 'servicio en curso' stale se elimina: un
    agendamiento NUEVO (turno posterior) no hereda el servicio de la cita ya
    creada ni es forzado de vuelta por el SERVICE-GUARD."""
    conv = "conv-post-booking"
    _clinic_slots(conv)  # cache con svc-consulta / slot 2026-09-28T13:00Z
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 201
    resp.json.return_value = {
        "id": "appt-a",
        "booking_code": "281973",
        "status": "CONFIRMED",
    }
    mock_client.post = AsyncMock(return_value=resp)

    result = await _create_appointment(
        "clinic_dent_01",
        {
            "customer_name": "carlos zapata",
            "service_id": "svc-consulta",
            "staff_id": "staff-1",
            "datetime_start": "2026-09-28T13:00:00Z",
        },
        mock_client,
        conversation_id=conv,
        customer_phone="584245791021",
    )
    assert result["done"] is True
    assert result["booking_code"] == "281973"
    # El slot cache quedó limpio: una reserva nueva no hereda el servicio stale.
    assert get_stored_slots(conv) is None

    # Tras el create, un check_availability de Limpieza ya no es forzado a Consulta.
    args = {"service_id": "svc-limpieza", "date": "2026-09-28"}
    forced = _enforce_service_continuity(conv, args, "para hoy en la tarde")
    assert forced == args