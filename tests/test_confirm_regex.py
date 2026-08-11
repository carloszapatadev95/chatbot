from __future__ import annotations
import pytest
from app.agent import (
    _is_confirmed_appointment_text,
    _is_booking_promise_text,
    _missing_required_args,
)


@pytest.mark.parametrize("text", [
    "✅ ¡Listo! Tu cita quedó agendada. ID de cita: abc-123",
    "✔️ cita confirmada con éxito para mañana",
    "🎉 tu turno fue agendado, número de cita: xyz",
    "ID de cita: 7f6c9a25-6d7d. Estado pendiente.",
    "La cita quedó agendada para las 9am",
])
def test_is_confirmed_true(text):
    assert _is_confirmed_appointment_text(text) is True


@pytest.mark.parametrize("text", [
    "Hola, ¿cómo estás?",
    "Quiero agendar una cita",
    "¿Qué horarios tienen?",
    "gracias",
])
def test_is_confirmed_false_on_generic(text):
    assert _is_confirmed_appointment_text(text) is False


@pytest.mark.parametrize("text", [
    "¡Perfecto, Carlos! Voy a verificar y agendar tu cita.",
    "Te agendo en el horario que elegiste, dame un momento",
    "Voy a agendar tu cita ahora mismo",
    "Verifico y te agendo, un momento por favor",
    "Perfecto, voy a reservar tu turno",
])
def test_is_booking_promise_true(text):
    assert _is_booking_promise_text(text) is True


@pytest.mark.parametrize("text", [
    "Tu cita quedó agendada. ID de cita: abc-123",
    "Hola, ¿cómo estás?",
    "Quiero agendar una cita",
    "✅ Tu cita quedó agendada",
])
def test_is_booking_promise_false(text):
    assert _is_booking_promise_text(text) is False


@pytest.mark.parametrize("tool_name, args, missing", [
    ("get_services_and_staff", {}, []),
    ("get_services_and_staff", {"rubro": "dental"}, []),
    ("check_availability", {"service_id": "s", "date": "2025-01-01"}, []),
    ("check_availability", {}, ["service_id", "date"]),
    ("check_availability", {"service_id": "s"}, ["date"]),
    ("create_appointment", {"customer_phone": "x", "customer_name": "y",
                            "service_id": "s", "staff_id": "t",
                            "datetime_start": "2025-01-01T10:00:00"}, []),
    ("create_appointment", {}, ["customer_phone", "customer_name", "service_id",
                                "staff_id", "datetime_start"]),
    ("reschedule_or_cancel_appointment", {"action": "CANCEL", "appointment_id": "a"}, []),
    ("reschedule_or_cancel_appointment", {"action": "CANCEL"}, ["appointment_id"]),
    ("reschedule_or_cancel_appointment", {}, ["action", "appointment_id"]),
])
def test_missing_required_args(tool_name, args, missing):
    assert _missing_required_args(tool_name, args) == missing
