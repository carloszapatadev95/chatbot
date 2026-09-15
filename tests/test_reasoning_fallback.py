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
            "El usuario pidió pastillas de freno. Reviso el catálogo disponible.\n"
            "tool_call function search_catalog() {}\n"
            "Responde: Tenemos pastillas para corsa a $25."
        )
        out = _extract_client_text_from_reasoning(reasoning)
        assert "tool_call" not in out
        assert "Tenemos pastillas para corsa a $25" in out

    def test_drops_pure_noise_reasoning(self):
        reasoning = "tool_call function search_catalog() {}"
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
        "tool_call function search_catalog() {}",
        "tool_call\nfunction search_catalog() {}",
        "function search_catalog()",
        # Modelo envolviendo la notación en bloque de código markdown:
        # el leak real que llegó al cliente empezaba con ``` (por eso el
        # guard startswith("tool_call") no lo detectaba).
        "```tool_call\nfunction add_to_cart(product_id=\"x\") {}\n```",
        "```tool_call\nfunction search_catalog() {}\n```",
        "```\ntool_call function search_catalog() {}\n```",
        # Llamada "desnuda" sin prefijo function/tool_call (leak real 11-ago-2026):
        # el modelo escribió la invocación como texto de respuesta al cliente.
        'search_catalog(query_text: "pastillas de freno")',
        "search_catalog(query_text: \"pastillas de freno\")",
        "Déjame buscar eso: search_catalog()",
        "checkout_order(customer_name: \"Carlos\", payment_method: \"PAGO_MOVIL\")",
        "add_to_cart(product_id: \"p-1\", product_name: \"Freno\", quantity: 1)",
    ])
    def test_detects_leak(self, text):
        assert _looks_like_tool_call_text(text) is True

    @pytest.mark.parametrize("text", [
        "Hola, ¿en qué puedo ayudarte?",
        "Tu pedido quedó confirmado, llega en 30 min",
        "",
        "  ",
        "```\nEsto es un bloque de código normal sin notación de tools\n```",
        "Tenemos pastillas de freno a $25: ```1. Std\n2. Premium```",
        "gracias (me sirvió mucho)",
        "la hamburguesa es a las 9 (sin cebolla por favor)",
        "add_to_cart sin confirmar todavía",
        "Hola, esto es una prueba (texto con paréntesis)",
    ])
    def test_does_not_trigger_on_normal_text(self, text):
        assert _looks_like_tool_call_text(text) is False
