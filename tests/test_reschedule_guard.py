"""Regresión 15-nov-2026 (global, no por tenant): el cliente pidió REAGENDAR una
cita, el modelo mostró los horarios del otro profesional y, al elegir el número,
llamó create_appointment → creó una SEGUNDA cita (876233) y dejó la original
(102950) intacta.

El guard es determinista y aplica a cualquier conversación que tenga un objetivo
de reagendamiento resuelto.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app import agent
from app.tools import (
    clear_reschedule_target,
    clear_slots_cache,
    get_reschedule_target,
    store_reschedule_target,
    store_slots,
)

CONV = "conv-reschedule-guard"


@pytest.fixture(autouse=True)
def _limpia():
    clear_reschedule_target(CONV)
    clear_slots_cache(CONV)
    yield
    clear_reschedule_target(CONV)
    clear_slots_cache(CONV)


# ---------------------------------------------------------------------------
# Estado
# ---------------------------------------------------------------------------

def test_store_y_get_reschedule_target():
    assert get_reschedule_target(CONV) is None
    store_reschedule_target(CONV, "appt-1", service_id="svc-1", staff_id="stf-1", booking_code="102950")
    t = get_reschedule_target(CONV)
    assert t["appointment_id"] == "appt-1"
    assert t["booking_code"] == "102950"
    assert t["service_id"] == "svc-1"
    assert t["staff_id"] == "stf-1"


def test_clear_reschedule_target():
    store_reschedule_target(CONV, "appt-1")
    clear_reschedule_target(CONV)
    assert get_reschedule_target(CONV) is None


def test_reschedule_target_expira_por_ttl(monkeypatch):
    import app.tools as tools_mod

    store_reschedule_target(CONV, "appt-1")
    real = tools_mod._now_ts()
    monkeypatch.setattr(tools_mod, "_now_ts", lambda: real + 31 * 60)
    assert get_reschedule_target(CONV) is None


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("msg", [
    "puedes reagendar la cita para el 17 a las 2 pm",
    "quiero cambiar mi cita de fecha",
    "mover mi turno para el lunes",
    "y con otro medico",
])
def test_detecta_intencion_de_reagendar(msg):
    assert agent._RESCHEDULE_INTENT_RE.search(msg) is not None


@pytest.mark.parametrize("msg", [
    "hola",
    "quiero agendar una cita",
    "que servicios tienen",
])
def test_no_detecta_reagendar(msg):
    assert agent._RESCHEDULE_INTENT_RE.search(msg) is None


def test_una_cita_futura_fija_el_objetivo():
    client = AsyncMock()
    client.get.return_value = _resp(200, {
        "appointments": [
            {"id": "appt-1", "booking_code": "102950", "service_id": "svc-1", "staff_id": "stf-1"},
        ],
        "total": 1,
    })
    import asyncio
    asyncio.run(agent._remember_reschedule_target(
        "puedes reagendar la cita para el 17 a las 2 pm",
        "clinic_dent_01", "584245791021", "me", CONV, client,
    ))
    t = get_reschedule_target(CONV)
    assert t is not None and t["appointment_id"] == "appt-1"


def test_el_codigo_de_cita_elige_la_cita_correcta():
    client = AsyncMock()
    client.get.return_value = _resp(200, {
        "appointments": [
            {"id": "appt-1", "booking_code": "111111"},
            {"id": "appt-2", "booking_code": "102950"},
        ],
        "total": 2,
    })
    import asyncio
    asyncio.run(agent._remember_reschedule_target(
        "reagenda la cita 102950 para el 18",
        "clinic_dent_01", "584245791021", "me", CONV, client,
    ))
    t = get_reschedule_target(CONV)
    assert t is not None and t["appointment_id"] == "appt-2"


def test_ambiguedad_no_fija_objetivo():
    """Dos citas futuras y sin código: el modelo debe preguntar, no adivinar."""
    client = AsyncMock()
    client.get.return_value = _resp(200, {
        "appointments": [
            {"id": "appt-1", "booking_code": "111111"},
            {"id": "appt-2", "booking_code": "222222"},
        ],
        "total": 2,
    })
    import asyncio
    asyncio.run(agent._remember_reschedule_target(
        "quiero reagendar mi cita",
        "clinic_dent_01", "584245791021", "me", CONV, client,
    ))
    assert get_reschedule_target(CONV) is None


def test_una_cita_nueva_rompe_el_estado_de_reagendamiento():
    store_reschedule_target(CONV, "appt-1")
    client = AsyncMock()
    import asyncio
    asyncio.run(agent._remember_reschedule_target(
        "mejor agenda una cita nueva",
        "clinic_dent_01", "584245791021", "me", CONV, client,
    ))
    assert get_reschedule_target(CONV) is None


def _resp(status: int, body: dict):
    import httpx
    return httpx.Response(status, json=body, request=httpx.Request("GET", "http://x"))