from __future__ import annotations

import asyncio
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