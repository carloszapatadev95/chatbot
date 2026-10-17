"""Refactor de ahorro de tokens (22-sep-2026).

Garantiza que:
1. Los prompts por modelo de negocio NO vuelvan a crecer sin control
   (cada request reenvía el system prompt completo → es la cuota fija por turno).
2. Los helpers de acotado `_cap_context` / `_compact_tool_result` funcionan
   y NUNCA dejan de aplicarse (balancean el historial y los tool_results).
3. Las reglas con marcadores de comportamiento (guards) sobreviven a la
   compresión de prompts.
"""
from app.agent import (
    _PROMPT_HYBRID,
    _PROMPT_RETAIL,
    _PROMPT_SERVICES,
    _cap_context,
    _compact_tool_result,
    _hard_guard_rules,
    _temporal_anchor,
)

# Techos de runtime (chars) para el prompt BASE de cada rubro. Son presupuestos
# deliberadamente holgados (~120% de los valores del refactor) para que un
# cambio marginal de redacción no los rompa, pero cualquier regla nueva
# sustancial debe caber o compensarse recortando verborrea.
# Baseline re-medido 17-oct-2026 (D6: reglas de formato de opciones con
# iconos/keycaps, _OPTIONS_FORMAT_RULES ≈ +490 chars en los tres prompts).
_EXPECTED = {
    "services": 2481,
    "retail": 5010,
    "hybrid": 5506,
}

_LIMITS = {
    "services": 2977,
    "retail": 6012,
    "hybrid": 6607,
}


def _chars(s: str) -> int:
    return len(s)


def test_prompt_sizes_within_budget():
    assert len(_PROMPT_SERVICES("V", "a")) <= _LIMITS["services"]
    assert len(_PROMPT_RETAIL("V", "a")) <= _LIMITS["retail"]
    assert len(_PROMPT_HYBRID("A", "a")) <= _LIMITS["hybrid"]


def test_prompt_sizes_close_to_refactor_values():
    """Cercanía al valor del refactor: real (no solo techo holgado)."""
    assert _chars(_PROMPT_SERVICES("Valeria", "amable")) <= _EXPECTED["services"] * 1.15
    assert _chars(_PROMPT_RETAIL("Vendedor", "amable")) <= _EXPECTED["retail"] * 1.15
    assert _chars(_PROMPT_HYBRID("Asistente", "amable")) <= _EXPECTED["hybrid"] * 1.15


def test_hard_guard_rules_sizes():
    for bm in ("services", "retail", "hybrid"):
        assert len(_hard_guard_rules(bm)) <= 1000


def test_temporal_anchor_size():
    assert len(_temporal_anchor({"tenant_timezone": "America/Caracas"})) <= 650


def test_cap_context_limits_turns():
    context = [{"role": "user", "content": f"mensaje {i}"} for i in range(50)]
    out = _cap_context(context)
    assert len(out) == 16  # MAX_CONTEXT_TURNS
    assert out[0]["content"] == "mensaje 34"  # conserva los MÁS recientes


def test_cap_context_truncates_long_messages():
    context = [{"role": "model", "content": "X" * 5000}]
    out = _cap_context(context)
    assert len(out) == 1
    assert len(out[0]["content"]) == 901  # 900 chars + marca de truncado
    assert out[0]["content"].endswith("…")


def test_cap_context_keeps_short_messages_untouched():
    context = [{"role": "user", "content": "hola"}]
    assert _cap_context(context) == [{"role": "user", "content": "hola"}]


def test_cap_context_none_or_empty():
    assert _cap_context(None) == []
    assert _cap_context([]) == []


def test_compact_tool_result_keeps_small_results():
    payload = _compact_tool_result("get_services_and_staff", {"ok": True}, None)
    assert '"tool": "get_services_and_staff"' in payload
    assert '"result": {"ok": true}' in payload
    assert "truncado" not in payload


def test_compact_tool_result_truncates_large_results():
    big = {"products": [{"id": f"p-{i}", "name": "x" * 50} for i in range(500)]}
    payload = _compact_tool_result("search_catalog", big, None)
    assert len(payload) <= 3500  # MAX_TOOL_RESULT_CHARS + margen de la marca
    assert "truncado" in payload


def test_compact_tool_result_preserves_error():
    payload = _compact_tool_result("check_availability", None, "boom")
    assert '"error": "boom"' in payload


# ---------------------------------------------------------------------------
# Marcadores de comportamiento que DEBEN sobrevivir a la compresión
# ---------------------------------------------------------------------------
def test_services_prompt_keeps_loaded_rules():
    p = _PROMPT_SERVICES("Valeria", "amable")
    for marker in (
        "create_appointment", "check_availability", "get_customer_appointments",
        "reschedule_or_cancel_appointment", "CONTINUIDAD DE SERVICIO",
        "MISMO orden cronológico", "citas que YA pasaron",
    ):
        assert marker in p, f"falta marcador {marker!r} en _PROMPT_SERVICES"


def test_retail_prompt_keeps_loaded_rules():
    p = _PROMPT_RETAIL("Vendedor", "amable")
    for marker in (
        "catálogo COMPLETO", "SIN query_text", "NUNCA inventes términos parciales",
        "search_catalog", "add_to_cart", "checkout_order", "done:true",
        "VALIDACIÓN CRUZADA DE OPCIONES", "SELECCIÓN AFIRMATIVA TRAS EL CATÁLOGO",
        "ORD-XXXX", "PICKUP", "PAGO_MOVIL", "unidades",
    ):
        assert marker in p, f"falta marcador {marker!r} en _PROMPT_RETAIL"
    assert "cantidad" in p.lower(), "falta 'cantidad' en _PROMPT_RETAIL"


def test_hybrid_prompt_keeps_loaded_rules():
    p = _PROMPT_HYBRID("Asistente", "amable")
    for marker in (
        "CONTINUIDAD DE FLUJO", "TODOS los productos activos", "SIN query_text",
        "NUNCA inventes términos parciales", "VALIDACIÓN CRUZADA DE OPCIONES",
        "SELECCIÓN AFIRMATIVA TRAS EL CATÁLOGO", "CONTINUIDAD DE SERVICIO",
        "MISMO orden cronológico", "VISIBILIDAD DUAL", "VENTA CRUZADA",
        "LISTADO COMBINADO", "ORD-XXXX", "CANTIDAD",
    ):
        assert marker in p, f"falta marcador {marker!r} en _PROMPT_HYBRID"


def test_hard_guard_rules_keeps_markers():
    for bm in ("services", "retail", "hybrid"):
        rules = _hard_guard_rules(bm)
        assert "ANTI-LEAK DE IDENTIFICADORES" in rules
        assert "PRIORIDAD ABSOLUTA" in rules
        assert "NUNCA escribas 'ID:'" in rules
    assert "REGLA DE DISPONIBILIDAD ESTRICTA" in _hard_guard_rules("services")
    assert "REGLA DE AGENDAMIENTO" in _hard_guard_rules("services")
    assert "create_appointment" in _hard_guard_rules("services")
    assert "REGLA DE VERIFICACIÓN ESTRICTA" in _hard_guard_rules("retail")
    assert "search_catalog" in _hard_guard_rules("retail")