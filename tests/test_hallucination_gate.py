"""Test para el gate anti-hallucinación final en agent.py.

Verifica que si el modelo confirma una cita sin haberla creado (porque
no llamó a create_appointment), el agente devuelve un fallback honesto
en vez del texto alucinado.
"""

from __future__ import annotations

import pytest

from app.agent import _is_confirmed_appointment_text, _is_booking_promise_text


class TestHallucinationGateFlags:
    """Los textos que disparan el gate anti-hallucinación final."""

    def test_confirmation_texts_flag_true(self):
        """Textos explícitos de confirmación deben ser detectados."""
        assert _is_confirmed_appointment_text(
            "¡Listo! Tu cita quedó confirmada para las 9am."
        )
        assert _is_confirmed_appointment_text(
            "Tu cita quedó agendada. ID: abc-123"
        )
        assert _is_confirmed_appointment_text(
            "🎉 Cita confirmada con éxito"
        )
        assert _is_confirmed_appointment_text(
            "ID de cita: 7f6c9a25. Estado confirmado."
        )
        assert _is_confirmed_appointment_text(
            "Turno agendado para el lunes"
        )

    def test_promise_texts_flag_true(self):
        """Textos que prometen agendar sin haberlo hecho."""
        assert _is_booking_promise_text(
            "Voy a verificar y agendar tu cita"
        )
        assert _is_booking_promise_text(
            "Te agendo en el horario que elegiste"
        )
        assert _is_booking_promise_text(
            "Verifico y te agendo, un momento"
        )
        assert _is_booking_promise_text(
            "Confirmo tu cita ahora mismo"
        )

    def test_normal_texts_flag_false(self):
        """Textos normales NO disparan el gate."""
        assert not _is_confirmed_appointment_text("Hola, cómo estás?")
        assert not _is_confirmed_appointment_text("Quiero agendar una cita")
        assert not _is_confirmed_appointment_text("Necesito ayuda")
        assert not _is_booking_promise_text("Hola, qué horarios tienen?")
        assert not _is_booking_promise_text("Gracias por tu ayuda")