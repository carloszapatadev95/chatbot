from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from app import agent
from app.agent import (
    _has_active_purchase_flow,
    _is_booking_request,
    _is_purchase_request,
    _parse_slot_selection,
    _retail_flow_locked,
)
from app.tools import (
    add_to_cart_cache,
    store_catalog_products,
    store_slots,
)

TENANT = "taller_01"
CONV = "conv-flow-isolation"
PRODUCT = "prod-filtro-18"


def _seed_catalog(conversation_id: str = CONV, tenant_id: str = TENANT) -> None:
    store_catalog_products(conversation_id, tenant_id, [
        {
            "id": PRODUCT,
            "product_id": PRODUCT,
            "name": "Filtro 1.8",
            "price": 8.5,
            "stock": 9,
        },
    ])


def _seed_cart(conversation_id: str = CONV, tenant_id: str = TENANT) -> None:
    _seed_catalog(conversation_id, tenant_id)
    add_to_cart_cache(
        conversation_id,
        tenant_id,
        {"product_id": PRODUCT, "quantity": 3, "price": 8.5, "name": "Filtro 1.8"},
    )


def _seed_slots(conversation_id: str = CONV, tenant_id: str = TENANT) -> None:
    store_slots(
        conversation_id,
        tenant_id,
        "svc-111",
        "stf-222",
        "2026-09-11",
        [
            {"staff_id": "stf-222", "start_time": "2026-09-11T14:30:00+00:00"},
            {"start_time": "2026-09-11T15:00:00+00:00"},
        ],
    )


# ---------------------------------------------------------------------------
# Detectores de intención
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "message",
    [
        "quiero comprar el filtro",
        "si, agregalo al carrito",
        "3 unidades del filtro",
        "agregar el repuesto",
        "que productos tienen",
        "quiero saber el precio de la pieza",
        "carrito por favor",
    ],
)
def test_is_purchase_request_true(message: str):
    # Incluye frases con verbos de compra o nombres de ítems del cache. Nombres
    # de producto "sueltos" (aceite/filtro) NO se marcan solos por mensaje: la
    # señal robusta de flujo de venta es el cache (search_catalog ya ejecutado).
    assert _is_purchase_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "quiero agendar una cita",
        "reagendar mi cita",
        "cambio de aceite",
        "hola",
        "si",
        "1",
        "quiero ver mis citas",
    ],
)
def test_is_purchase_request_false_for_non_purchase(message: str):
    assert _is_purchase_request(message) is False


@pytest.mark.parametrize(
    "message",
    [
        "quiero agendar una cita",
        "reagenda mi cita",
        "necesito una reparación",
        "quiero un cambio de aceite",
        "quiero ver mis citas",
        "cancelar mi turno",
    ],
)
def test_is_booking_request_true(message: str):
    assert _is_booking_request(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "3 unidades del filtro",
        "si, agregalo al carrito",
        "hola",
        "si",
        "1",
        "quiero comprar un repuesto",
    ],
)
def test_is_booking_request_false_for_purchase(message: str):
    assert _is_booking_request(message) is False


def test_parse_slot_selection_number_with_purchase_tail_still_parses():
    # "3 unidades del filtro" SÍ se parsea (3, ...) por el parser de slots...
    # pero a partir de ahora el FLOW-GUARD que añadimos bloquea que ese número
    # llegue jamás a agendar una cita: cae a la venta (add_to_cart).
    parsed = _parse_slot_selection("3 unidades del filtro")
    assert parsed is not None
    assert parsed[0] == 3


# ---------------------------------------------------------------------------
# Estado de flujo de compra
# ---------------------------------------------------------------------------
def test_active_purchase_flow_from_cached_catalog():
    _seed_catalog()
    assert _has_active_purchase_flow(CONV, "si") is True


def test_active_purchase_flow_from_cached_cart():
    _seed_cart()
    assert _has_active_purchase_flow(CONV, "hola") is True


def test_active_purchase_flow_from_message_without_cache():
    assert _has_active_purchase_flow(None, "quiero comprar 3 unidades") is True


def test_active_purchase_flow_false_without_signals():
    assert _has_active_purchase_flow("conv-sin-cache", "quiero agendar una cita") is False


def test_retail_flow_locked_hybrid_with_active_purchase():
    _seed_catalog()
    assert _retail_flow_locked("hybrid", CONV, "si el 1.8") is True
    assert _retail_flow_locked("hybrid", CONV, "3 unidades del filtro") is True
    assert _retail_flow_locked("hybrid", None, "quiero comprar un filtro") is True


def test_retail_flow_not_locked_when_explicit_booking():
    _seed_catalog()
    assert _retail_flow_locked("hybrid", CONV, "quiero agendar una cita") is False
    assert _retail_flow_locked("hybrid", CONV, "cambio de aceite") is False


def test_retail_flow_not_locked_for_services_model():
    _seed_catalog()
    assert _retail_flow_locked("services", CONV, "3 unidades") is False


def test_retail_flow_not_locked_without_purchase_signals():
    assert _retail_flow_locked("hybrid", "conv-sin-cache", "1") is False


# ---------------------------------------------------------------------------
# _try_direct_book: nunca agendar durante una compra
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_direct_book_blocked_when_purchase_flow_active(monkeypatch):
    _seed_slots()
    _seed_catalog()
    called = {"n": 0}

    async def fake_execute(*args, **kwargs):
        called["n"] += 1
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = await agent._try_direct_book(
        message="3 unidades del filtro",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    )
    assert out is None
    assert called["n"] == 0


@pytest.mark.asyncio
async def test_direct_book_blocked_on_short_confirmation_after_catalog(monkeypatch):
    _seed_slots()
    _seed_catalog()
    called = {"n": 0}

    async def fake_execute(*args, **kwargs):
        called["n"] += 1
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = await agent._try_direct_book(
        message="si el 1.8",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    )
    assert out is None
    assert called["n"] == 0


@pytest.mark.asyncio
async def test_direct_book_blocked_on_plain_quantity_with_retail_state(monkeypatch):
    _seed_slots()
    _seed_cart()
    called = {"n": 0}

    async def fake_execute(*args, **kwargs):
        called["n"] += 1
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = await agent._try_direct_book(
        message="2",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    )
    assert out is None
    assert called["n"] == 0


@pytest.mark.asyncio
async def test_direct_book_allowed_without_purchase_state(monkeypatch):
    conv_clean = "conv-clean-no-venta"
    _seed_slots(conv_clean)
    called = {"n": 0}

    async def fake_execute(*args, **kwargs):
        called["n"] += 1
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = await agent._try_direct_book(
        message="1",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=[{"role": "user", "content": "quiero agendar una cita"}],
        conversation_id=conv_clean,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    )
    assert out is not None
    assert called["n"] == 1


@pytest.mark.asyncio
async def test_direct_book_allowed_when_explicit_booking_beats_retail_state(monkeypatch):
    _seed_slots()
    _seed_catalog()
    called = {"n": 0}

    async def fake_execute(*args, **kwargs):
        called["n"] += 1
        return {"result": {"done": True, "appointment_id": "appt-1"}, "duration_ms": 1, "error": None}

    monkeypatch.setattr(agent, "execute_tool", fake_execute)
    out = await agent._try_direct_book(
        message="el 1 para el cambio de aceite",
        tenant_id=TENANT,
        customer_phone=None,
        customer_id=None,
        context=None,
        conversation_id=CONV,
        business_model="hybrid",
        tenant_tz="UTC",
        http_client=None,
    )
    assert out is not None
    assert called["n"] == 1


# ---------------------------------------------------------------------------
# Prompts de continuidad de flujo
# ---------------------------------------------------------------------------
def test_hybrid_prompt_has_flow_continuity_rule():
    prompt = agent._PROMPT_HYBRID("Asistente", "amable")
    assert "CONTINUIDAD DE FLUJO" in prompt
    assert "add_to_cart" in prompt
    assert "checkout_order" in prompt
    assert "CANTIDAD" in prompt.upper() or "cantidades" in prompt


def test_retail_prompt_mentions_quantities_add_to_cart():
    prompt = agent._PROMPT_RETAIL("Vendedor", "amable")
    assert "CANTIDAD" in prompt or "cantidad" in prompt
    assert "cantidades" in prompt


def test_hybrid_system_prompt_isolation_rule():
    prompt = agent._build_system_prompt(
        {"business_model": "hybrid", "agent_name": "Asistente", "tenant_timezone": "America/Caracas"},
        None,
    )
    assert "CONTINUIDAD DE FLUJO" in prompt
    assert "'3 unidades del filtro' NO es una " in prompt or "CANTIDAD" in prompt