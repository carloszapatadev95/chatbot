from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import _add_to_cart_args_valid, _dedupe_duplicate_add_to_cart
from app.tools import (
    add_to_cart_cache,
    execute_tool,
    get_cart_cache,
    store_catalog_products,
)


@pytest.fixture(autouse=True)
def _clean_cart_cache():
    from app.tools import _CART_CACHE

    _CART_CACHE.clear()
    yield
    _CART_CACHE.clear()


def test_cart_cache_add_and_merge():
    add_to_cart_cache("conv-1", "t-1", {
        "product_id": "p-1", "product_name": "Pastillas", "quantity": 2, "price": 25.0,
    })
    add_to_cart_cache("conv-1", "t-1", {
        "product_id": "p-1", "product_name": "Pastillas", "quantity": 3, "price": 25.0,
    })
    cart = get_cart_cache("conv-1")
    assert cart is not None
    assert len(cart["items"]) == 1
    assert cart["items"][0]["quantity"] == 5
    assert cart["items"][0]["price"] == 25.0


def test_cart_cache_notes_keep_separate_items():
    add_to_cart_cache("conv-2", "t-1", {
        "product_id": "p-2", "product_name": "Pizza", "quantity": 1, "price": 10.0,
        "notes": "sin cebolla",
    })
    add_to_cart_cache("conv-2", "t-1", {
        "product_id": "p-2", "product_name": "Pizza", "quantity": 1, "price": 10.0,
        "notes": "doble salsa",
    })
    cart = get_cart_cache("conv-2")
    assert len(cart["items"]) == 2


def test_catalog_guard_rejects_unverified_add_to_cart():
    args = {
        "product_id": "p-fake",
        "product_name": "Inventado",
        "quantity": 1,
        "price": 999.0,
    }
    # Sin catálogo conocido -> rechazado
    assert _add_to_cart_args_valid("conv-3", args) is False

    store_catalog_products("conv-3", "t-1", [
        {"id": "p-real", "name": "Freno", "price": 45.5},
    ])
    # product_id distinto -> rechazado
    assert _add_to_cart_args_valid("conv-3", args) is False

    # product_id real pero precio inventado -> rechazado
    bad_price = {**args, "product_id": "p-real", "price": 1.0}
    assert _add_to_cart_args_valid("conv-3", bad_price) is False

    # product_id y precio EXACTOS -> válido
    good = {**args, "product_id": "p-real", "price": 45.5}
    assert _add_to_cart_args_valid("conv-3", good) is True


@pytest.mark.asyncio
async def test_search_catalog_tool():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"products": [
        {"id": "p-1", "name": "Pastillas de freno", "price": 25.0},
    ]}
    mock_client.get = AsyncMock(return_value=resp)

    result = await execute_tool(
        "search_catalog", {"query_text": "pastillas"}, "t-1", mock_client
    )
    assert result["error"] is None
    assert result["result"]["total"] == 1
    _, kwargs = mock_client.get.call_args
    assert kwargs["params"]["q"] == "pastillas"


@pytest.mark.asyncio
async def test_checkout_clears_cart_after_success():
    add_to_cart_cache("conv-4", "t-1", {
        "product_id": "p-1", "product_name": "Freno", "quantity": 1, "price": 80.0,
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 201
    resp.json.return_value = {"id": "ord-1", "order_number": "ORD-0001", "status": "PENDING", "total": 80.0}
    mock_client.post = AsyncMock(return_value=resp)

    result = await execute_tool(
        "checkout_order",
        {
            "customer_name": "Ana",
            "delivery_address": "PICKUP",
            "payment_method": "PAGO_MOVIL",
        },
        "t-1",
        mock_client,
        conversation_id="conv-4",
    )
    assert result["error"] is None
    assert result["result"]["done"] is True
    assert get_cart_cache("conv-4") is None

    payload = mock_client.post.call_args.kwargs["json"]
    assert payload["delivery_address"] == "PICKUP"
    assert payload["payment_method"] == "PAGO_MOVIL"
    assert len(payload["items"]) == 1
    assert payload["total"] == 80.0


@pytest.mark.asyncio
async def test_checkout_empty_cart_rejected():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "checkout_order",
        {"customer_name": "Ana", "delivery_address": "PICKUP", "payment_method": "PAGO_MOVIL"},
        "t-1",
        mock_client,
        conversation_id="conv-5",
    )
    assert result["result"]["done"] is False
    assert result["result"]["error"]["code"] == "empty_cart"


def _add_tc(product_id, quantity, notes=None):
    tc = {
        "name": "add_to_cart",
        "arguments": {
            "product_id": product_id,
            "product_name": "Producto",
            "quantity": quantity,
            "price": 10.0,
        },
    }
    if notes is not None:
        tc["arguments"]["notes"] = notes
    return tc


def test_dedupe_add_to_cart_duplicates_keeps_max_quantity():
    batch = [_add_tc("p-1", 3), _add_tc("p-2", 1), _add_tc("p-1", 1)]
    out = _dedupe_duplicate_add_to_cart(batch)
    assert len(out) == 2
    assert out[0]["arguments"]["quantity"] == 3
    assert out[1]["arguments"]["quantity"] == 1


def test_dedupe_add_to_cart_other_tools_untouched():
    batch = [
        {"name": "search_catalog", "arguments": {"query_text": "aceite"}},
        _add_tc("p-1", 2),
        {"name": "checkout_order", "arguments": {}},
    ]
    out = _dedupe_duplicate_add_to_cart(batch)
    assert [c["name"] for c in out] == ["search_catalog", "add_to_cart", "checkout_order"]
    assert [c for c in out if c["name"] == "add_to_cart"][0]["arguments"]["quantity"] == 2


def test_dedupe_add_to_cart_distinct_notes_keep_both():
    batch = [_add_tc("p-1", 1, notes="sin cebolla"), _add_tc("p-1", 1, notes="doble salsa")]
    out = _dedupe_duplicate_add_to_cart(batch)
    assert len(out) == 2


def test_dedupe_add_to_cart_empty_batch():
    assert _dedupe_duplicate_add_to_cart([]) == []


def test_dedupe_add_to_cart_no_quantity_default_winning():
    batch = [_add_tc("p-1", 1), _add_tc("p-1", None)]
    out = _dedupe_duplicate_add_to_cart(batch)
    assert len(out) == 1
    assert out[0]["arguments"]["quantity"] == 1