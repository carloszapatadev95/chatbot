from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.tools import (
    add_to_cart_cache,
    execute_tool,
    get_cart_cache,
)


@pytest.fixture(autouse=True)
def _clean_cache():
    from app.tools import _CART_CACHE

    _CART_CACHE.clear()
    yield
    _CART_CACHE.clear()


@pytest.mark.asyncio
async def test_search_catalog_ok():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"products": [
        {"id": "p-1", "name": "Pastillas de freno", "price": 25.0},
        {"id": "p-2", "name": "Aceite 10w30", "price": 12.0},
    ]}
    mock_client.get = AsyncMock(return_value=resp)

    result = await execute_tool(
        "search_catalog", {"query_text": "pastillas"}, "t-1", mock_client
    )

    assert result["error"] is None
    assert result["result"]["total"] == 2
    assert result["result"]["products"][0]["price"] == 25.0
    _, kwargs = mock_client.get.call_args
    assert kwargs["params"]["q"] == "pastillas"
    assert kwargs["timeout"] == 20.0


@pytest.mark.asyncio
async def test_search_catalog_404_no_results():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 404
    mock_client.get = AsyncMock(return_value=resp)

    result = await execute_tool(
        "search_catalog", {"query_text": "nada"}, "t-1", mock_client
    )
    assert result["error"] is None
    assert result["result"]["products"] == []
    assert result["result"]["total"] == 0


@pytest.mark.asyncio
async def test_search_catalog_request_error():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    result = await execute_tool(
        "search_catalog", {"query_text": "x"}, "t-1", mock_client
    )
    assert result["error"] is None
    assert result["result"]["error"]["code"] == "catalog_unreachable"


@pytest.mark.asyncio
async def test_search_catalog_timeout():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("slow"))

    result = await execute_tool(
        "search_catalog", {"query_text": "x"}, "t-1", mock_client
    )
    assert result["error"] is None
    assert result["result"]["error"]["code"] == "catalog_timeout"


@pytest.mark.asyncio
async def test_add_to_cart_tool_returns_cart_state():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "add_to_cart",
        {
            "product_id": "p-1",
            "product_name": "Pastillas",
            "quantity": 2,
            "price": 25.0,
            "notes": "corsa",
        },
        "t-1",
        mock_client,
        conversation_id="conv-cart",
    )
    assert result["error"] is None
    body = result["result"]
    assert body["items_count"] == 1
    assert body["total"] == 50.0
    assert body["cart"]["items"][0]["quantity"] == 2

    # Un add_to_cart posterior suma al mismo item (mismo product_id + notes)
    await execute_tool(
        "add_to_cart",
        {
            "product_id": "p-1",
            "product_name": "Pastillas",
            "quantity": 1,
            "price": 25.0,
            "notes": "corsa",
        },
        "t-1",
        mock_client,
        conversation_id="conv-cart",
    )
    cart = get_cart_cache("conv-cart")
    assert cart["items"][0]["quantity"] == 3


@pytest.mark.asyncio
async def test_checkout_order_success():
    add_to_cart_cache("conv-co", "t-1", {
        "product_id": "p-1", "product_name": "Freno", "quantity": 1, "price": 80.0,
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 201
    resp.json.return_value = {"id": "ord-1", "order_number": "ORD-0001", "status": "PENDING", "total": 80.0}
    mock_client.post = AsyncMock(return_value=resp)

    result = await execute_tool(
        "checkout_order",
        {"customer_name": "Ana", "delivery_address": "PICKUP", "payment_method": "PAGO_MOVIL"},
        "t-1",
        mock_client,
        conversation_id="conv-co",
    )
    assert result["error"] is None
    assert result["result"]["done"] is True
    assert result["result"]["order_id"] == "ord-1"
    # El carrito se limpia tras el checkout exitoso
    assert get_cart_cache("conv-co") is None

    payload = mock_client.post.call_args.kwargs["json"]
    assert payload["total"] == 80.0
    assert len(payload["items"]) == 1
    assert payload["payment_method"] == "PAGO_MOVIL"
    assert payload["delivery_address"] == "PICKUP"


@pytest.mark.asyncio
async def test_checkout_order_empty_cart():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "checkout_order",
        {"customer_name": "Ana", "delivery_address": "PICKUP", "payment_method": "PAGO_MOVIL"},
        "t-1",
        mock_client,
        conversation_id="conv-empty",
    )
    assert result["result"]["done"] is False
    assert result["result"]["error"]["code"] == "empty_cart"


@pytest.mark.asyncio
async def test_checkout_order_invalid_payment_method():
    add_to_cart_cache("conv-pm", "t-1", {
        "product_id": "p-1", "product_name": "X", "quantity": 1, "price": 10.0,
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "checkout_order",
        {"customer_name": "Ana", "delivery_address": "PICKUP", "payment_method": "TARJETA"},
        "t-1",
        mock_client,
        conversation_id="conv-pm",
    )
    assert result["result"]["done"] is False
    assert result["result"]["error"]["code"] == "invalid_payment_method"


@pytest.mark.asyncio
async def test_checkout_order_missing_customer_name():
    add_to_cart_cache("conv-cn", "t-1", {
        "product_id": "p-1", "product_name": "X", "quantity": 1, "price": 10.0,
    })
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool(
        "checkout_order",
        {"customer_name": "", "delivery_address": "PICKUP", "payment_method": "ZELLE"},
        "t-1",
        mock_client,
        conversation_id="conv-cn",
    )
    assert result["result"]["done"] is False
    assert result["result"]["error"]["code"] == "missing_customer_name"


@pytest.mark.asyncio
async def test_unknown_tool_returns_error():
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    result = await execute_tool("bogus_tool", {}, "t-1", mock_client)
    assert result["error"] is not None
    assert "Unknown tool" in result["error"]