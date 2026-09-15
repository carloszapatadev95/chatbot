import pytest
import httpx
import asyncio
from unittest.mock import AsyncMock, patch
from app.agent import _try_direct_order_manage
from app.tools import clear_last_order_code


@pytest.fixture(autouse=True)
def _clean_order_cache():
    clear_last_order_code("conv-1")
    clear_last_order_code("conv-remember-cancel")
    clear_last_order_code("conv-remember-query")
    clear_last_order_code("conv-none")
    clear_last_order_code("conv-cancel-clears")
    clear_last_order_code("conv-paid-remember")
    clear_last_order_code("conv-no-cache-history")
    yield
    clear_last_order_code("conv-1")
    clear_last_order_code("conv-remember-cancel")
    clear_last_order_code("conv-remember-query")
    clear_last_order_code("conv-none")
    clear_last_order_code("conv-cancel-clears")
    clear_last_order_code("conv-paid-remember")
    clear_last_order_code("conv-no-cache-history")

@pytest.mark.asyncio
async def test_order_manage_query_pending():
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, 
        json={
            "order_number": "ORD-0001", 
            "status": "PENDING", 
            "total": 100.0,
            "items": [{"product_name": "Aceite", "quantity": 1, "subtotal": 100.0}]
        }
    )
    
    res = await _try_direct_order_manage(
        "estado del ORD-0001", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0001" in res["reply"]
    assert "Pendiente" in res["reply"]

@pytest.mark.asyncio
async def test_order_manage_cancel_pending():
    mock_client = AsyncMock()
    # get_order
    mock_client.get.return_value = httpx.Response(
        200, 
        json={"order_number": "ORD-0001", "status": "PENDING"}
    )
    # cancel_order (POST /cancel)
    mock_client.post.return_value = httpx.Response(
        200, 
        json={"order_number": "ORD-0001", "status": "CANCELLED"}
    )
    
    res = await _try_direct_order_manage(
        "cancela el ORD-0001", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "Ya cancelé" in res["reply"]
    assert res["order_completed"] is True

@pytest.mark.asyncio
async def test_order_manage_paid_rejects_cancel():
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, 
        json={"order_number": "ORD-0001", "status": "PAID"}
    )
    
    res = await _try_direct_order_manage(
        "cancela el ORD-0001", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ya fue PAGADO" in res["reply"]


# ---------------------------------------------------------------------------
# Consulta de historial SIN código ORD (bug: LLM decía "no tengo herramientas")
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "message",
    [
        "qué pedido tengo",
        "que pedido tengo",
        "mis compras",
        "cómo va mi pedido",
        "como va mi pedido",
        "estado de mi pedido",
        "dónde está mi pedido",
        "mis órdenes",
        "tengo algún pedido",
    ],
)
@pytest.mark.asyncio
async def test_order_history_query_without_code_asks_for_ord(message):
    """Frases de consulta de pedido SIN código ORD → pide el código amablemente,
    NUNCA dice 'no tengo herramientas'."""
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        message, "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-XXXX" in res["reply"] or "ORD-" in res["reply"]
    # PROHIBIDO decir que no tiene herramientas
    assert "no dispones" not in res["reply"].lower()
    assert "no tengo herramientas" not in res["reply"].lower()
    assert "sin herramientas" not in res["reply"].lower()
    assert "no cuento con" not in res["reply"].lower()
    assert "no dispongo" not in res["reply"].lower()
    # No debe haber hecho HTTP (no hay código para consultar)
    mock_client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_history_query_with_code_still_works():
    """Si la frase de historial incluye un código ORD, consulta normalmente."""
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={"order_number": "ORD-0001", "status": "PENDING", "total": 50.0},
    )
    res = await _try_direct_order_manage(
        "cómo va mi pedido ORD-0001", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0001" in res["reply"]
    mock_client.get.assert_awaited_once()


@pytest.mark.asyncio
async def test_order_history_query_services_model_returns_none():
    """Services model no tiene tools retail → None (LLM procesa)."""
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "qué pedido tengo", "t-1", "123", "conv-1", "services", "UTC", mock_client
    )
    assert res is None


# ---------------------------------------------------------------------------
# Fix 1: carrito + checkout state se limpian tras checkout_order exitoso
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_checkout_clears_cart_and_checkout_state_on_success():
    """Tras checkout_order exitoso, tanto el carrito como el estado de checkout
    (nombre/pago/entrega) deben quedar limpios para que la próxima compra
    arranque de cero."""
    from app.tools import (
        add_to_cart_cache,
        get_cart_cache,
        store_checkout_state,
        get_checkout_state,
        clear_checkout_state,
    )
    conv = "conv-clear-test"
    # Simular carrito con items
    add_to_cart_cache(conv, "t-1", {
        "product_id": "p-1", "name": "Aceite", "price": 22.0, "quantity": 2,
    })
    # Simular estado de checkout acumulado
    store_checkout_state(conv, "t-1", name="Carlos", payment="EFECTIVO", delivery="PICKUP")
    assert get_cart_cache(conv) is not None
    assert get_checkout_state(conv) is not None

    # Simular respuesta exitosa del backend
    mock_client = AsyncMock()
    mock_client.post.return_value = httpx.Response(
        201,
        json={
            "id": "ord-uuid-1",
            "order_number": "ORD-0001",
            "status": "PENDING",
            "total": 44.0,
        },
    )

    from app.tools import _checkout_order
    result = await _checkout_order(
        "t-1",
        {
            "customer_name": "Carlos",
            "payment_method": "EFECTIVO",
            "fulfillment_type": "PICKUP",
        },
        mock_client,
        conv,
        "123",
        None,
    )
    assert result["done"] is True
    assert result["order_number"] == "ORD-0001"
    # Carrito debe estar vacío
    assert get_cart_cache(conv) is None
    # Estado de checkout debe estar limpio
    state = get_checkout_state(conv)
    assert state is None or state.get("name") is None
    # Limpieza manual por si acaso
    clear_checkout_state(conv)


# ---------------------------------------------------------------------------
# Cache del último código ORD-XXXX: frases anafóricas reusan el código
# mencionado en el turno anterior sin obligar al cliente a reescribirlo.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_order_manage_remembers_last_code_for_cancel():
    """Turno 1: cliente consulta ORD-0001. Turno 2: 'cancélalo' sin código →
    reusa el código cacheado y ejecuta la cancelación."""
    from app.tools import clear_last_order_code
    conv = "conv-remember-cancel"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json={"order_number": "ORD-0001", "status": "PENDING", "total": 50.0},
    )
    mock_client.post.return_value = httpx.Response(
        200, json={"order_number": "ORD-0001", "status": "CANCELLED"},
    )

    # Turno 1: consultar ORD-0001 explícito
    r1 = await _try_direct_order_manage(
        "estado del ORD-0001", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r1 is not None
    assert "ORD-0001" in r1["reply"]

    # Turno 2: "cancélalo" sin código → reusa el cacheado
    r2 = await _try_direct_order_manage(
        "cancélalo", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r2 is not None
    assert "Ya cancelé" in r2["reply"]
    assert "ORD-0001" in r2["reply"]
    assert r2["order_completed"] is True
    clear_last_order_code(conv)


@pytest.mark.asyncio
async def test_order_manage_remembers_last_code_for_query():
    """Turno 1: consulta ORD-0001. Turno 2: '¿cuánto era?' sin código →
    reusa el código cacheado y muestra el resumen."""
    from app.tools import clear_last_order_code
    conv = "conv-remember-query"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json={
            "order_number": "ORD-0001",
            "status": "PENDING",
            "total": 88.50,
            "items": [{"product_name": "Aceite", "quantity": 3, "subtotal": 66.0}],
        },
    )

    # Turno 1: consultar ORD-0001 explícito
    r1 = await _try_direct_order_manage(
        "consulta ORD-0001", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r1 is not None
    assert "ORD-0001" in r1["reply"]

    # Turno 2: "¿cuánto era?" sin código → reusa cacheado
    r2 = await _try_direct_order_manage(
        "¿cuánto era?", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r2 is not None
    assert "ORD-0001" in r2["reply"]
    assert "88.50" in r2["reply"]
    clear_last_order_code(conv)


@pytest.mark.asyncio
async def test_order_manage_no_code_no_cache_no_intent_returns_none():
    """Sin código, sin cache, sin intención de gestión → None (LLM procesa)."""
    from app.tools import clear_last_order_code
    conv = "conv-none"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "hola", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert res is None


@pytest.mark.asyncio
async def test_order_manage_cancel_clears_cached_code():
    """Tras cancelar exitosamente, el código cacheado se limpia: un 'muéstramelo
    de nuevo' posterior NO debe reusar el código cancelado."""
    from app.tools import clear_last_order_code, get_last_order_code
    conv = "conv-cancel-clears"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json={"order_number": "ORD-0001", "status": "PENDING", "total": 30.0},
    )
    mock_client.post.return_value = httpx.Response(
        200, json={"order_number": "ORD-0001", "status": "CANCELLED"},
    )

    # Turno 1: cancelar ORD-0001 explícito
    r1 = await _try_direct_order_manage(
        "cancela el ORD-0001", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r1 is not None
    assert "Ya cancelé" in r1["reply"]

    # El código cacheado debe estar limpio
    assert get_last_order_code(conv) is None
    clear_last_order_code(conv)


@pytest.mark.asyncio
async def test_order_manage_paid_order_remembered_then_cancel_rejected():
    """Turno 1: consulta ORD-0001 (PAID). Turno 2: 'cancélalo' → reusa el
    código pero rechaza la cancelación porque está PAID."""
    from app.tools import clear_last_order_code
    conv = "conv-paid-remember"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json={"order_number": "ORD-0001", "status": "PAID", "total": 100.0},
    )

    # Turno 1: consulta
    r1 = await _try_direct_order_manage(
        "estado ORD-0001", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r1 is not None
    assert "PAGADO" in r1["reply"]

    # Turno 2: "la puedo cancelar?" sin código → reusa cacheado, rechaza
    r2 = await _try_direct_order_manage(
        "¿la puedo cancelar?", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert r2 is not None
    assert "PAGADO" in r2["reply"] or "no admite" in r2["reply"]
    clear_last_order_code(conv)


@pytest.mark.asyncio
async def test_order_manage_history_query_without_code_no_cache_asks_for_ord():
    """Consulta de historial sin código ni cache → pide el código amablemente."""
    from app.tools import clear_last_order_code
    conv = "conv-no-cache-history"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "qué pedido tengo", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-" in res["reply"]
    mock_client.get.assert_not_awaited()
    clear_last_order_code(conv)
