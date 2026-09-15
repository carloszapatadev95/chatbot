from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import (
    _line_total,
    _parse_option_selections,
    _try_direct_cart_selection,
)
from app.tools import get_cart_cache, store_catalog_products

_CATALOG = [
    {"id": "p-aceite", "name": "Aceite de Motor 15W40 (4L)", "price": 22.0},
    {"id": "p-bujias", "name": "Bujías NGK estándar (juego 4)", "price": 12.0},
    {"id": "p-filtro", "name": "Filtro GM", "price": 8.5},
    {"id": "p-balatas", "name": "Balatas", "price": 28.0},
    {"id": "p-pastillas", "name": "Pastillas", "price": 45.0},
]


@pytest.fixture(autouse=True)
def _clean_cart_cache():
    from app.tools import _CART_CACHE

    _CART_CACHE.clear()
    yield
    _CART_CACHE.clear()


def _client() -> AsyncMock:
    return AsyncMock(spec=httpx.AsyncClient)


@pytest.mark.parametrize("message,expected", [
    ("quiero 3 de la opción 1, 1 de la opción 3, 2 de la opción 5", [(3, 1), (1, 3), (2, 5)]),
    ("quiero la opción 1", [(1, 1)]),
    ("opción 2", [(1, 2)]),
    ("2 de la 1 y 1 de la 3", [(2, 1), (1, 3)]),
    ("dame 1 de la opción 3", [(1, 3)]),
    ("opciones 1 y opción 3", [(1, 1), (1, 3)]),
])
def test_parse_option_selections(message, expected):
    assert _parse_option_selections(message) == expected


@pytest.mark.parametrize("message", [
    "hola",
    "quiero agendar una cita",
    "3 del filtro",
    "me interesa el aceite",
    "",
    None,
    "quiero la opción abc",
])
def test_parse_option_selections_no_match(message):
    assert _parse_option_selections(message) == []


def test_line_total():
    assert _line_total(22.0, 3) == 66.0
    assert _line_total(8.5, 1) == 8.5
    assert _line_total(None, 2) == 0.0


def test_direct_cart_selection_maps_exact_catalog_indices():
    conv = "conv-map"
    store_catalog_products(conv, "t-1", _CATALOG)

    result = asyncio.run(_try_direct_cart_selection(
        "quiero 3 de la opción 1, 1 de la opción 3, 2 de la opción 5",
        "t-1", conv, _client(),
    ))

    assert result is not None
    calls = result["tool_calls"]
    assert [c["tool"] for c in calls] == ["add_to_cart"] * 3
    got = [(c["arguments"]["product_id"], c["arguments"]["quantity"]) for c in calls]
    assert got == [
        ("p-aceite", 3),
        ("p-filtro", 1),
        ("p-pastillas", 2),
    ]
    assert result["reply"] == (
        "¡Listo! Agregué a tu carrito:\n"
        "• Aceite de Motor 15W40 (4L) × 3 — $66.00\n"
        "• Filtro GM × 1 — $8.50\n"
        "• Pastillas × 2 — $90.00\n\n"
        "Total: $164.50.\n"
        "¿Deseas agregar algo más o procedemos a procesar el pedido?"
    )


def test_direct_cart_selection_no_catalog_returns_none():
    conv = "conv-nocat"
    result = asyncio.run(_try_direct_cart_selection(
        "3 de la opción 1", "t-1", conv, _client(),
    ))
    assert result is None


def test_direct_cart_selection_out_of_range_returns_none():
    conv = "conv-range"
    store_catalog_products(conv, "t-1", _CATALOG)
    result = asyncio.run(_try_direct_cart_selection(
        "1 de la opción 9", "t-1", conv, _client(),
    ))
    assert result is None


def test_direct_cart_selection_merges_existing_items():
    conv = "conv-merge"
    store_catalog_products(conv, "t-1", _CATALOG)
    # El carrito ya tiene 1 aceite de un turno previo.
    from app.tools import add_to_cart_cache
    add_to_cart_cache(conv, "t-1", {
        "product_id": "p-aceite", "product_name": "Aceite de Motor 15W40 (4L)",
        "quantity": 1, "price": 22.0,
    })

    result = asyncio.run(_try_direct_cart_selection(
        "2 de la opción 1", "t-1", conv, _client(),
    ))

    assert result is not None
    cart = get_cart_cache(conv)
    assert cart["items"][0]["quantity"] == 3
    assert cart["items"][0]["product_id"] == "p-aceite"


def test_direct_cart_selection_rejects_malformed_product():
    conv = "conv-malformed"
    store_catalog_products(conv, "t-1", [
        {"id": "", "name": "Sin id", "price": 10.0},
        {"id": "p-ok", "name": "Ok", "price": 5.0},
    ])
    result = asyncio.run(_try_direct_cart_selection(
        "1 de la opción 1", "t-1", conv, _client(),
    ))
    assert result is None


def test_direct_cart_selection_no_option_intent_returns_none():
    conv = "conv-intent"
    store_catalog_products(conv, "t-1", _CATALOG)
    # Pregunta informativa → NUNCA dispara add_to_cart (el LLM responde/busca).
    result = asyncio.run(_try_direct_cart_selection(
        "¿cuánto cuesta el filtro?", "t-1", conv, _client(),
    ))
    assert result is None
    # Tentativa sin orden ("me interesa...") tampoco es una selección.
    result = asyncio.run(_try_direct_cart_selection(
        "me interesa el aceite", "t-1", conv, _client(),
    ))
    assert result is None
    # Negación → no es una selección.
    result = asyncio.run(_try_direct_cart_selection(
        "no, gracias", "t-1", conv, _client(),
    ))
    assert result is None


@pytest.mark.parametrize("message,expected", [
    ("el 1 y el 2", [(1, 1), (1, 2)]),
    ("quiero el 1 y el 2", [(1, 1), (1, 2)]),
    ("quiero opción 1 y opción 3", [(1, 1), (1, 3)]),
    ("la primera y la tercera", [(1, 1), (1, 3)]),
    ("quiero el primero y el segundo", [(1, 1), (1, 2)]),
    ("1 y 2", [(1, 1), (1, 2)]),
])
def test_parse_option_selections_bare_numbers(message, expected):
    assert _parse_option_selections(message) == expected


def test_parse_option_selections_bare_numbers_ignores_product_words():
    # "2 ventiladores" NO es selección numérica: lo resuelve la ruta por NOMBRE.
    assert _parse_option_selections("quiero 2 ventiladores y un colchón") == []


def test_direct_cart_selection_affirmative_names():
    conv = "conv-aff-names"
    catalog_vent_colchon = [
        {"id": "p-ventilador", "name": "Ventilador de Pie Samsung 16\"", "price": 85.0},
        {"id": "p-colchon", "name": "Colchón Matrimonial Clásico", "price": 240.0},
    ]
    store_catalog_products(conv, "t-1", catalog_vent_colchon)

    result = asyncio.run(_try_direct_cart_selection(
        "sí, un ventilador y un colchón", "t-1", conv, _client(),
    ))

    assert result is not None
    assert [c["tool"] for c in result["tool_calls"]] == ["add_to_cart"] * 2
    got = {c["arguments"]["product_id"]: c["arguments"]["quantity"] for c in result["tool_calls"]}
    assert got == {"p-ventilador": 1, "p-colchon": 1}
    assert "Ventilador de Pie Samsung 16" in result["reply"]
    assert "Colchón Matrimonial Clásico" in result["reply"]
    assert "procesar el pedido" in result["reply"]
    # El carrito quedó con ambos productos.
    cart = get_cart_cache(conv)
    assert len(cart["items"]) == 2


def test_direct_cart_selection_affirmative_with_quantities():
    conv = "conv-qty"
    store_catalog_products(conv, "t-1", _CATALOG)

    result = asyncio.run(_try_direct_cart_selection(
        "quiero 2 aceites y 3 filtros de aire", "t-1", conv, _client(),
    ))

    assert result is not None
    got = {c["arguments"]["product_id"]: c["arguments"]["quantity"] for c in result["tool_calls"]}
    # "filtros de aire" → Filtro GM (substring acentuado/plural); "aceites" → Aceite.
    assert got.get("p-aceite") == 2
    assert got.get("p-filtro") == 3


def test_direct_cart_selection_both_means_all():
    conv = "conv-both"
    store_catalog_products(conv, "t-1", _CATALOG)

    result = asyncio.run(_try_direct_cart_selection(
        "ambos", "t-1", conv, _client(),
    ))

    assert result is not None
    got = {c["arguments"]["product_id"]: c["arguments"]["quantity"] for c in result["tool_calls"]}
    assert got == {
        "p-aceite": 1, "p-bujias": 1, "p-filtro": 1, "p-balatas": 1, "p-pastillas": 1,
    }


def test_direct_cart_selection_affirmative_mixed_qty_and_names():
    conv = "conv-mixed"
    store_catalog_products(conv, "t-1", _CATALOG)

    result = asyncio.run(_try_direct_cart_selection(
        "sí, quiero 3 de la opción 1 y el filtro", "t-1", conv, _client(),
    ))

    assert result is not None
    got = {c["arguments"]["product_id"]: c["arguments"]["quantity"] for c in result["tool_calls"]}
    assert got == {"p-aceite": 3, "p-filtro": 1}


def test_direct_cart_selection_affirmative_info_query_never_fires():
    conv = "conv-info"
    store_catalog_products(conv, "t-1", _CATALOG)
    for msg in ("¿tienen filtros?", "cuánto cuesta el aceite", "¿qué precio tiene el filtro?"):
        result = asyncio.run(_try_direct_cart_selection(msg, "t-1", conv, _client()))
        assert result is None, msg


def test_direct_cart_selection_bare_name_after_catalog():
    conv = "conv-bare"
    catalog = [
        {"id": "p-1", "name": "Ventilador de Pie 16\"", "price": 85.0},
        {"id": "p-2", "name": "Ventilador de Mesa 12\"", "price": 60.0},
        {"id": "p-3", "name": "Colchón Matrimonial", "price": 240.0},
    ]
    store_catalog_products(conv, "t-1", catalog)

    # Nombre parcial que coincide con DOS productos → ambos entran al carrito.
    result = asyncio.run(_try_direct_cart_selection(
        "quiero los dos ventiladores", "t-1", conv, _client(),
    ))
    assert result is not None
    got = {c["arguments"]["product_id"] for c in result["tool_calls"]}
    assert got == {"p-1", "p-2"}