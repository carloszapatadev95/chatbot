"""Tests CASO-04: interpretación de la respuesta al recordatorio 24h/2h.

El cliente responde al recordatorio con "1/2/3" (o variantes en español) y el
agente debe categorizar la intención: CONFIRM / RESCHEDULE / CANCEL / None.
"""

from __future__ import annotations

import pytest

from app.agent import _detect_reminder_intent


@pytest.mark.parametrize(
    "message,expected",
    [
        ("1", "CONFIRM"),
        ("1️⃣", "CONFIRM"),
        ("si", "CONFIRM"),
        ("sí", "CONFIRM"),
        ("confirmo", "CONFIRM"),
        ("si confirmo", "CONFIRM"),
        ("sí, confirmo", "CONFIRM"),
        ("voy", "CONFIRM"),
        ("voy a ir", "CONFIRM"),
        ("confirmada", "CONFIRM"),
        ("confirmar", "CONFIRM"),
        ("asistiré", "CONFIRM"),
        ("cuenta conmigo", "CONFIRM"),
        ("estoy seguro", "CONFIRM"),
        ("2", "RESCHEDULE"),
        ("2️⃣", "RESCHEDULE"),
        ("reprogramar", "RESCHEDULE"),
        ("quiero reprogramar", "RESCHEDULE"),
        ("reagendar", "RESCHEDULE"),
        ("cambiar la fecha", "RESCHEDULE"),
        ("otra fecha", "RESCHEDULE"),
        ("otro día", "RESCHEDULE"),
        ("modificar", "RESCHEDULE"),
        ("3", "CANCEL"),
        ("3️⃣", "CANCEL"),
        ("cancelar", "CANCEL"),
        ("cancelar cita", "CANCEL"),
        ("cancelo", "CANCEL"),
        ("no voy", "CANCEL"),
        ("no voy a poder", "CANCEL"),
        ("no puedo ir", "CANCEL"),
        ("no asistiré", "CANCEL"),
        ("anular", "CANCEL"),
        ("hola, que tal", None),
        ("gracias", None),
        ("", None),
        (None, None),
    ],
)
def test_detect_reminder_intent(message, expected):
    assert _detect_reminder_intent(message) == expected
