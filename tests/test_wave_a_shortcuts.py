from __future__ import annotations

import asyncio

import pytest

from app.agent import (
    _info_query_name_tokens,
    _neutral_ground,
    _try_catalog_price_info,
    _try_wave_a_shortcuts,
)
from app.config import Settings

# Ola A — Atajos informativos/sociales deterministas (sin LLM). Estos tests
# verifican que los 6 interceptores (catalog_price_info, faq_capabilities,
# whois_bot, gratitude_close, order_status_ask_code, onboarding_guide) se
# disparan SOLO en terreno neutral, responden con datos REALES del sistema
# (catálogo cacheado) y NUNCA tocan al proveedor LLM (provider_factory boom en
# los tests de integración vía process()).

TENANT = "repuestos_01"
CONV = "conv-wave-a"

_CATALOG = [
    {"id": "p-aceite", "name": "Aceite de Motor 15W40 (4L)", "price": 22.0, "currency": "USD", "stock": 5},
    {"id": "p-frenos", "name": "Frenos delanteros", "price": 40.0, "currency": "USD", "stock": 2},
    {"id": "p-filtro", "name": "Filtro GM", "price": 8.5, "currency": "USD", "stock": 0},
    {"id": "p-balatas", "name": "Balatas", "price": 28.0, "currency": "USD", "stock": 3},
]


@pytest.fixture(autouse=True)
def _clean_caches():
    from app.tools import _CART_CACHE, _CHECKOUT_STATE_CACHE, _PENDING_PRODUCT_CACHE

    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()
    yield
    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()


def _seed_catalog(conv: str = CONV) -> None:
    from app.tools import store_catalog_products

    store_catalog_products(conv, TENANT, _CATALOG)


def _dispatch(message, bm="retail", config=None, conv=CONV):
    """Llama al dispatcher Ola A directamente (sin la malla de _process_impl)."""
    return _try_wave_a_shortcuts(
        message=message,
        tenant_id=TENANT,
        conversation_id=conv,
        business_model=bm,
        config=config or {"business_model": bm, "agent_name": "Asistente"},
    )


def _assert_route(result, route):
    assert result is not None, "el atajo debería haber aplicado"
    response, gotten = result
    assert gotten == route
    return response["reply"]


# ---------------------------------------------------------------------------
# Extracción del nombre candidato en preguntas de precio
# ---------------------------------------------------------------------------
def test_info_query_name_tokens_extracts_product():
    assert _info_query_name_tokens("¿cuánto cuesta el aceite?") == ["aceite"]
    assert _info_query_name_tokens("¿tienen filtros?") == ["filtros"]
    assert _info_query_name_tokens("¿precio del aceite?") == ["aceite"]
    assert _info_query_name_tokens("¿cuánto valen los frenos?") == ["frenos"]


def test_info_query_name_tokens_rejects_fillers():
    assert _info_query_name_tokens("como estas de precio") == []
    assert _info_query_name_tokens("¿cuánto cuesta?") == []
    assert _info_query_name_tokens("¿qué puedes hacer?") == []
    assert _info_query_name_tokens("¿cuánto valen?") == []
    assert _info_query_name_tokens("¿a qué hora atienden?") == []


# ---------------------------------------------------------------------------
# A1 — catalog_price_info (precio de catálogo cacheado)
# ---------------------------------------------------------------------------
def test_catalog_price_info_answers_cached_price():
    from app.tools import get_pending_product

    _seed_catalog()
    result = _dispatch("¿cuánto valen los frenos?")
    reply = _assert_route(result, "catalog_price_info")
    assert "Frenos delanteros" in reply
    assert "$40.00 USD" in reply
    # Deja el producto REAL pendiente: un "sí" posterior entra directo al carrito.
    pending = get_pending_product(CONV)
    assert pending and pending["id"] == "p-frenos"


def test_catalog_price_info_common_phrase():
    _seed_catalog()
    reply = _assert_route(_dispatch("¿cuánto cuesta el aceite?"), "catalog_price_info")
    assert "$22.00 USD" in reply


def test_catalog_price_info_without_cached_catalog_goes_to_llm():
    assert _dispatch("¿cuánto vale el aceite?") is None


def test_catalog_price_info_ambiguous_goes_to_llm():
    _seed_catalog()
    assert _dispatch("¿cuánto cuestan los frenos y las balatas?") is None


def test_catalog_price_info_no_stock_is_deterministic():
    from app.tools import get_pending_product

    _seed_catalog()
    reply = _assert_route(_dispatch("¿tienen filtros?"), "catalog_price_info")
    assert "no tenemos stock" in reply
    assert get_pending_product(CONV) is None


def test_catalog_price_info_social_filler_ignored():
    _seed_catalog()
    assert _dispatch("como estas de precio") is None
    assert _dispatch("¿cuánto valen?") is None


def test_catalog_price_info_never_answers_business_intents():
    """Preguntas de datos del negocio / agenda / catálogo genérico: nunca se
    contesta con el precio de un producto (sería una alucinación funcional)."""
    _seed_catalog()
    for msg in [
        "¿me pueden dar el número de teléfono?",
        "¿a qué hora atienden?",
        "¿cuánto cuesta el cambio de aceite?",  # es un SERVICIO, no el producto
        "¿qué ofrecen?",
        "¿qué venden?",
    ]:
        assert _dispatch(msg) is None, f"'{msg}' no debe responder precio de producto"


def test_catalog_price_info_works_with_active_cart():
    """A1 refuerza la venta incluso con carrito activo (a diferencia de los
    atajos sociales, que exigen carrito vacío)."""
    from app.tools import add_to_cart_cache

    _seed_catalog()
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })
    reply = _assert_route(_dispatch("¿cuánto valen los frenos?"), "catalog_price_info")
    assert "$40.00 USD" in reply


# ---------------------------------------------------------------------------
# A2 — faq_capabilities
# ---------------------------------------------------------------------------
def test_capabilities_retail():
    reply = _assert_route(_dispatch("¿qué puedes hacer?"), "faq_capabilities")
    assert "carrito" in reply
    assert "Asistente" in reply


def test_capabilities_hybrid_mentions_both_verticals():
    reply = _assert_route(_dispatch("en qué me puedes ayudar", bm="hybrid"), "faq_capabilities")
    assert "agenda" in reply and "tienda" in reply


def test_capabilities_does_not_steal_catalog_listing():
    assert _dispatch("¿qué ofrecen?") is None
    assert _dispatch("¿qué venden?") is None
    assert _dispatch("¿qué productos tienen?") is None


def test_capabilities_leaves_open_recommendation_to_llm():
    assert _dispatch("¿qué me recomiendas?") is None


def test_capabilities_blocked_with_active_cart():
    from app.tools import add_to_cart_cache

    _seed_catalog()
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })
    assert _dispatch("¿qué puedes hacer?") is None


# ---------------------------------------------------------------------------
# A3 — whois_bot
# ---------------------------------------------------------------------------
def test_whois_answers_with_agent_name():
    reply = _assert_route(_dispatch("¿quién eres?"), "whois_bot")
    assert "Asistente" in reply


def test_whois_robot_variants():
    for msg in ["eres un robot?", "¿eres humano?", "cómo te llamas", "¿con quién hablo?"]:
        reply = _assert_route(_dispatch(msg), "whois_bot")
        assert "asistente virtual" in reply


# ---------------------------------------------------------------------------
# A4 — gratitude_close (gracias / despedidas, solo en terreno neutral)
# ---------------------------------------------------------------------------
def test_thanks_reply():
    reply = _assert_route(_dispatch("gracias"), "gratitude_close")
    assert "Con gusto" in reply


def test_thanks_with_emoji_and_punctuation():
    reply = _assert_route(_dispatch("¡muchas gracias! 😊🙏"), "gratitude_close")
    assert "Con gusto" in reply


def test_farewell_reply():
    reply = _assert_route(_dispatch("chao"), "gratitude_close")
    assert "Hasta luego" in reply


def test_thanks_with_intent_not_shortcircuited():
    assert _dispatch("gracias, quiero comprar un filtro") is None


def test_gratitude_blocked_with_active_cart():
    from app.tools import add_to_cart_cache

    _seed_catalog()
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })
    assert _dispatch("gracias") is None


def test_gratitude_blocked_with_pending_checkout():
    from app.tools import store_checkout_state

    store_checkout_state(CONV, TENANT, name="Carlos")
    assert _dispatch("gracias") is None


def test_gratitude_blocked_with_pending_product():
    _seed_catalog()
    _assert_route(_dispatch("¿cuánto valen los frenos?"), "catalog_price_info")
    assert _dispatch("gracias") is None


# ---------------------------------------------------------------------------
# A5 — order_status_ask_code (sin código ORD → pedir el código)
# ---------------------------------------------------------------------------
def test_order_status_asks_for_code():
    reply = _assert_route(_dispatch("¿dónde está mi pedido?"), "order_status_ask_code")
    assert "ORD-" in reply


def test_order_status_mis_compras():
    reply = _assert_route(_dispatch("mis compras"), "order_status_ask_code")
    assert "ORD-" in reply


def test_order_status_with_code_not_here():
    """Un mensaje con ORD lo gestiona direct_order_manage ANTES en la malla real;
    aquí solo verificamos que este atajo no se lo roba."""
    assert _dispatch("¿dónde está mi pedido ORD-0001?") is None


def test_order_status_blocked_with_active_cart():
    from app.tools import add_to_cart_cache

    _seed_catalog()
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })
    assert _dispatch("mis compras") is None


# ---------------------------------------------------------------------------
# A6 — onboarding_guide
# ---------------------------------------------------------------------------
def test_onboarding_services():
    reply = _assert_route(_dispatch("¿cómo agendo una cita?", bm="services"), "onboarding_guide")
    assert "horarios disponibles" in reply


def test_onboarding_retail():
    reply = _assert_route(_dispatch("¿cómo compro?", bm="retail"), "onboarding_guide")
    assert "catálogo" in reply


def test_onboarding_hybrid_both_verticals():
    reply = _assert_route(_dispatch("¿cómo funciona la tienda?", bm="hybrid"), "onboarding_guide")
    assert "tienda" in reply and "taller" in reply


def test_onboarding_first_time():
    reply = _assert_route(_dispatch("es mi primera vez por aquí", bm="retail"), "onboarding_guide")
    assert "catálogo" in reply


# ---------------------------------------------------------------------------
# _neutral_ground — terreno neutral
# ---------------------------------------------------------------------------
def test_neutral_ground_flags():
    from app.tools import add_to_cart_cache

    assert _neutral_ground(CONV, require_empty_cart=True) is True
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })
    assert _neutral_ground(CONV, require_empty_cart=True) is False
    # Sin require_empty_cart el carrito no bloquea (A1 sí opera con carrito).
    assert _neutral_ground(CONV, require_empty_cart=False) is True


# ---------------------------------------------------------------------------
# Integración vía process(): respuesta determinista sin tocar al LLM, y
# respeto del recordatorio pendiente (el flujo transaccional gana).
# ---------------------------------------------------------------------------
def _run_process(agent, message, config, reminder_pending=False):
    return asyncio.run(agent.process(
        message=message,
        tenant_id=TENANT,
        customer_id="cust-1",
        customer_phone=None,
        context=[],
        conversation_id=CONV,
        reminder_pending=reminder_pending,
        config=config,
        settings=Settings(),
        http_client=None,
    ))


def test_process_capabilities_no_llm(monkeypatch):
    from app import agent

    _seed_catalog()

    def boom(*args, **kwargs):
        raise AssertionError("el atajo determinista no debe llegar al LLM")

    monkeypatch.setattr(agent, "provider_factory", boom)

    out = _run_process(
        agent, "¿qué puedes hacer?",
        {"tenant_id": TENANT, "business_model": "retail", "agent_name": "Asistente"},
    )
    assert "carrito" in out["reply"]
    assert out["tool_calls"] == []


def test_process_catalog_price_info_no_llm(monkeypatch):
    from app import agent

    _seed_catalog()

    def boom(*args, **kwargs):
        raise AssertionError("el atajo de precio no debe llegar al LLM")

    monkeypatch.setattr(agent, "provider_factory", boom)

    out = _run_process(
        agent, "¿cuánto valen los frenos?",
        {"tenant_id": TENANT, "business_model": "retail", "agent_name": "Asistente"},
    )
    assert "Frenos delanteros" in out["reply"]
    assert "$40.00" in out["reply"]


def test_process_gratitude_no_llm(monkeypatch):
    from app import agent

    def boom(*args, **kwargs):
        raise AssertionError("el agradecimiento no debe llegar al LLM")

    monkeypatch.setattr(agent, "provider_factory", boom)

    out = _run_process(
        agent, "gracias",
        {"tenant_id": TENANT, "business_model": "retail", "agent_name": "Asistente"},
    )
    assert "Con gusto" in out["reply"]


def test_process_wave_a_blocked_on_reminder(monkeypatch):
    """En flujo de recordatorio la Ola A NO corta: el LLM procesa (la respuesta
    del cliente al recordatorio es parte del flujo transaccional)."""
    from app import agent

    def boom(*args, **kwargs):
        raise AssertionError("el atajo determinista no debe cortar el flujo de recordatorio")

    monkeypatch.setattr(agent, "provider_factory", boom)

    with pytest.raises(AssertionError):
        _run_process(
            agent, "gracias",
            {"tenant_id": TENANT, "business_model": "retail", "agent_name": "Asistente"},
            reminder_pending=True,
        )


def test_process_gratitude_blocked_with_active_cart(monkeypatch):
    """Con carrito activo el agradecimiento NO corta: el flujo de venta sigue
    (el LLM recordaría el carrito pendiente)."""
    from app import agent
    from app.tools import add_to_cart_cache

    _seed_catalog()
    add_to_cart_cache(CONV, TENANT, {
        "product_id": "p-aceite", "product_name": "Aceite de Motor", "quantity": 1, "price": 22.0,
    })

    def boom(*args, **kwargs):
        raise AssertionError("con carrito activo el agradecimiento no debe cortar la venta")

    monkeypatch.setattr(agent, "provider_factory", boom)

    with pytest.raises(AssertionError):
        _run_process(
            agent, "gracias",
            {"tenant_id": TENANT, "business_model": "retail", "agent_name": "Asistente"},
        )