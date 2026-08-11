"""Tests para el fallback de reasoning_content (P0-1) y respuesta vacía."""

from __future__ import annotations

import pytest

from app.agent import _looks_like_tool_call_text
from app.providers.base import ProviderResponse
from app.providers.openai import (
    _MAX_REASONING_FALLBACK_CHARS,
    _extract_client_text_from_reasoning,
)


class TestReasoningFallback:
    """El provider OpenAI expone reasoning_content; agent.py y el provider
    deben evitar que un modelo de razonamiento (big-pickle) que agota tokens
    en `reasoning_content` deje `content` vacío y dispare el fallback
    "no te escuché bien"."""

    def test_provider_response_carries_reasoning(self):
        r = ProviderResponse(
            text="",
            reasoning_content="El usuario pide horarios. Debo responderle.",
        )
        assert r.text == ""
        assert r.reasoning_content is not None

    def test_extracts_tail_of_reasoning_as_client_text(self):
        reasoning = (
            "El usuario preguntó por horarios. Reviso los datos disponibles.\n"
            "tool_call function get_services_and_staff() {}\n"
            "Responde: Los horarios son de lunes a viernes de 9 a 18 hs."
        )
        out = _extract_client_text_from_reasoning(reasoning)
        assert "tool_call" not in out
        assert "Los horarios son de lunes a viernes" in out

    def test_drops_pure_noise_reasoning(self):
        reasoning = "tool_call function get_services_and_staff() {}"
        assert _extract_client_text_from_reasoning(reasoning) == ""

    def test_strips_structure_labels(self):
        out = _extract_client_text_from_reasoning("respuesta: Hola, ¿en qué te ayudo?")
        assert out.startswith("Hola")

    def test_truncates_very_long_reasoning(self):
        long_line = "El cliente pregunta algo y esta es la parte hablada. " * 100
        out = _extract_client_text_from_reasoning(long_line)
        assert len(out) <= _MAX_REASONING_FALLBACK_CHARS
        assert out.endswith("...")


class TestToolCallTextLeak:
    """Respuestas que filtran notación interna de tool_call como texto deben
    descartarse en agent.py y forzar reintento."""

    @pytest.mark.parametrize("text", [
        "tool_call function get_services_and_staff() {}",
        "tool_call\nfunction get_services_and_staff() {}",
        "function get_services_and_staff()",
        # Modelo envolviendo la notación en bloque de código markdown:
        # el leak real que llegó al cliente empezaba con ``` (por eso el
        # guard startswith("tool_call") no lo detectaba).
        "```tool_call\nfunction create_appointment(customer_name=\"x\") {}\n```",
        "```tool_call\nfunction get_services_and_staff() {}\n```",
        "```\ntool_call function get_services_and_staff() {}\n```",
    ])
    def test_detects_leak(self, text):
        assert _looks_like_tool_call_text(text) is True

    @pytest.mark.parametrize("text", [
        "Hola, ¿en qué puedo ayudarte?",
        "La cita quedó agendada a las 9am",
        "",
        "  ",
        "```\nEsto es un bloque de código normal sin notación de tools\n```",
        "Te muestro los horarios disponibles: ```1. 9am\n2. 10am```",
    ])
    def test_does_not_trigger_on_normal_text(self, text):
        assert _looks_like_tool_call_text(text) is False
