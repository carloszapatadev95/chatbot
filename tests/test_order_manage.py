import pytest
import httpx
import asyncio
from unittest.mock import AsyncMock, patch
from app.agent import _try_direct_order_manage
from app.tools import (
    clear_last_order_code,
    clear_cart_cache,
    store_catalog_products,
    store_last_order_code,
    get_last_order_code,
    _payment_window_label,
)


@pytest.fixture(autouse=True)
def _clean_order_cache():
    clear_last_order_code("conv-1")
    clear_last_order_code("conv-remember-cancel")
    clear_last_order_code("conv-remember-query")
    clear_last_order_code("conv-none")
    clear_last_order_code("conv-cancel-clears")
    clear_last_order_code("conv-paid-remember")
    clear_last_order_code("conv-no-cache-history")
    clear_last_order_code("conv-modify-add")
    clear_last_order_code("conv-modify-none")
    clear_last_order_code("conv-modify-unknown")
    clear_last_order_code("conv-modify-remove")
    clear_last_order_code("conv-modify-undirected")
    clear_last_order_code("conv-modify-notmod")
    yield
    clear_last_order_code("conv-1")
    clear_last_order_code("conv-remember-cancel")
    clear_last_order_code("conv-remember-query")
    clear_last_order_code("conv-none")
    clear_last_order_code("conv-cancel-clears")
    clear_last_order_code("conv-paid-remember")
    clear_last_order_code("conv-no-cache-history")
    clear_last_order_code("conv-modify-add")
    clear_last_order_code("conv-modify-none")
    clear_last_order_code("conv-modify-unknown")
    clear_last_order_code("conv-modify-remove")
    clear_last_order_code("conv-modify-undirected")
    clear_cart_cache("conv-modify-add")
    clear_cart_cache("conv-modify-remove")
    clear_cart_cache("conv-modify-undirected")
    clear_cart_cache("conv-modify-notmod")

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
        "mis ordenes",
        "tengo algún pedido",
    ],
)
@pytest.mark.asyncio
async def test_order_history_query_without_code_lists_by_phone(message):
    """Frases de consulta de pedido SIN código ORD → lista los pedidos del
    cliente por su teléfono (sin obligar a escribir el ORD)."""
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={
            "orders": [
                {
                    "order_number": "ORD-0001",
                    "status": "PENDING",
                    "total": 60.0,
                    "currency": "USD",
                    "payment_method": "EFECTIVO",
                    "fulfillment_type": "PICKUP",
                    "items_count": 1,
                    "items": [{"product_name": "Ventilador", "quantity": 1, "unit_price": 60.0}],
                }
            ],
            "total": 1,
        },
    )
    res = await _try_direct_order_manage(
        message, "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0001" in res["reply"]
    assert "Ventilador" in res["reply"]
    # El subtotal del ítem debe mostrarse con el precio real (regresión del
    # "$0.00" en vivo: el summary del tool descartaba subtotal de la API).
    assert "— $60.00" in res["reply"]
    # Ya no pide el código: se resuelve por el teléfono del remitente.
    assert "necesito el código" not in res["reply"]
    mock_client.get.assert_awaited()

@pytest.mark.asyncio
async def test_order_history_query_lists_orders_sorted_by_tails():
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={
            "orders": [
                {"order_number": "ORD-0002", "status": "PENDING", "total": 80.0, "currency": "USD", "payment_method": "ZELLE", "fulfillment_type": "PICKUP", "items_count": 2, "items": [{"product_name": "Aceite", "quantity": 2, "unit_price": 40.0}]},
                {"order_number": "ORD-0001", "status": "PAID", "total": 17.0, "currency": "USD", "payment_method": "EFECTIVO", "fulfillment_type": "DELIVERY", "items_count": 1, "items": [{"product_name": "Plancha", "quantity": 1, "unit_price": 17.0}]},
            ],
            "total": 2,
        },
    )
    res = await _try_direct_order_manage(
        "cuáles son mis pedidos", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0002" in res["reply"]
    assert "ORD-0001" in res["reply"]
    assert "Tus pedidos (2)" in res["reply"] or "Tus pedidos" in res["reply"]

@pytest.mark.asyncio
async def test_order_history_query_no_orders_returns_empty_state():
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json={"orders": [], "total": 0}
    )
    res = await _try_direct_order_manage(
        "qué pedido tengo", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "Aún no tienes pedidos" in res["reply"]

@pytest.mark.asyncio
async def test_order_history_query_without_phone_fail_closed_never_calls_api():
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "qué pedido tengo", "t-1", None, "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "mismo número" in res["reply"]
    mock_client.get.assert_not_awaited()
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
async def test_order_manage_history_query_without_code_no_cache_lists_by_phone():
    """Consulta de historial sin código ni cache → lista por el teléfono
    (ya no pide el código ORD)."""
    from app.tools import clear_last_order_code
    conv = "conv-no-cache-history"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={"orders": [{"order_number": "ORD-0007", "status": "PENDING", "total": 9.0, "currency": "USD", "payment_method": "EFECTIVO", "fulfillment_type": "PICKUP", "items_count": 1, "items": [{"product_name": "Filtro", "quantity": 1, "unit_price": 9.0}]}], "total": 1},
    )
    res = await _try_direct_order_manage(
        "qué pedido tengo", "t-1", "123", conv, "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0007" in res["reply"]
    mock_client.get.assert_awaited()
    clear_last_order_code(conv)


# ---------------------------------------------------------------------------
# Fail-closed de ownership: sin teléfono del remitente NADIE puede consultar
# modificar ni cancelar un pedido (bug: ORD-0017 filtrado a otro comprador).
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_order_manage_without_phone_rejects_query_never_calls_api():
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "estado del ORD-0001", "t-1", None, "conv-none", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "pertenece a otro cliente" in res["reply"]
    mock_client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_manage_without_phone_rejects_cancel_never_calls_api():
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "cancela el ORD-0001", "t-1", None, "conv-none", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "pertenece a otro cliente" in res["reply"]
    mock_client.get.assert_not_awaited()
    mock_client.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_manage_with_empty_phone_rejects():
    mock_client = AsyncMock()
    res = await _try_direct_order_manage(
        "muéstrame el ORD-0001", "t-1", "", "conv-none", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "pertenece a otro cliente" in res["reply"]
    mock_client.get.assert_not_awaited()


def test_require_customer_phone_fail_closed():
    from app.tools import _require_customer_phone
    assert _require_customer_phone(None, "consultar") is not None
    assert _require_customer_phone("", "consultar") is not None
    assert _require_customer_phone("   ", "consultar") is not None
    assert _require_customer_phone("+58-424-579-10-21", "consultar") is None
    assert _require_customer_phone("584245791021", "consultar") is None


@pytest.mark.asyncio
async def test_execute_get_order_without_phone_fail_closed():
    from app.tools import execute_tool
    mock_client = AsyncMock()
    res = await execute_tool(
        "get_order",
        {"order_number": "ORD-0001"},
        "t-1",
        mock_client,
        None,
        None,
        "conv-none",
    )
    result = res.get("result") or {}
    assert result.get("error")
    assert result["error"]["code"] == "order_forbidden"
    mock_client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_modify_order_without_phone_fail_closed():
    from app.tools import execute_tool
    mock_client = AsyncMock()
    res = await execute_tool(
        "modify_order",
        {"order_number": "ORD-0001", "add_items": [{"product_id": "p1", "quantity": 1}]},
        "t-1",
        mock_client,
        None,
        None,
        "conv-none",
    )
    result = res.get("result") or {}
    assert result.get("error")
    assert result["error"]["code"] == "order_forbidden"
    mock_client.patch.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_cancel_order_without_phone_fail_closed():
    from app.tools import execute_tool
    mock_client = AsyncMock()
    res = await execute_tool(
        "cancel_order",
        {"order_number": "ORD-0001"},
        "t-1",
        mock_client,
        None,
        None,
        "conv-none",
    )
    result = res.get("result") or {}
    assert result.get("error")
    assert result["error"]["code"] == "order_forbidden"
    mock_client.post.assert_not_awaited()


# ---------------------------------------------------------------------------
# REGLA GLOBAL anti-bucle (whashat-guardian R9): modificación de pedidos.
# Un interceptor determinista debe ACTUAR (producto nombrado → modify_order con
# product_id REAL del catálogo) o DELEGAR (None → LLM). Prohibido re-preguntar
# en bucle ("¿cuál es el cambio?") sin ejecutar ni delegar.
# ---------------------------------------------------------------------------

def _pending_order(items, total):
    return {
        "order_number": "ORD-0004",
        "status": "PENDING",
        "total": total,
        "currency": "USD",
        "payment_method": "PAGO_MOVIL",
        "fulfillment_type": "PICKUP",
        "items": items,
    }


_CATALOG_FIXTURE = [
    {"id": "p-vent", "name": "Ventilador de Pie", "price": 60.0},
    {"id": "p-plancha", "name": "Plancha", "price": 17.0},
]


@pytest.mark.asyncio
async def test_order_manage_modify_add_named_product_executes_direct():
    """'ord-0004 quiero agregar un ventilador' → modify_order DIRECTO con el
    product_id real del catálogo (sin re-preguntar '¿cuál es el cambio?')."""
    conv = "conv-modify-add"
    clear_last_order_code(conv)
    store_catalog_products(conv, "t-1", _CATALOG_FIXTURE)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json=_pending_order(
            [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
        )
    )
    mock_client.patch.return_value = httpx.Response(
        200, json=_pending_order(
            [
                {"product_name": "Plancha", "quantity": 1, "subtotal": 17.0},
                {"product_name": "Ventilador de Pie", "quantity": 1, "subtotal": 60.0},
            ],
            77.0,
        )
    )

    res = await _try_direct_order_manage(
        "ord-0004 quiero agregar un ventilador",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is not None
    assert "Ventilador de Pie" in res["reply"]
    assert "Total: $77.00" in res["reply"]
    assert "¿Cuál es el cambio" not in res["reply"]
    assert res["order_completed"] is True
    mock_client.patch.assert_awaited_once()
    payload = mock_client.patch.await_args.kwargs["json"]
    assert payload["add_items"] == [
        {"product_id": "p-vent", "quantity": 1, "notes": "Ventilador de Pie"}
    ]
    # Sticky roto: el ORD deja de ser el "último" referenciado.
    assert get_last_order_code(conv) is None


@pytest.mark.asyncio
async def test_order_manage_modify_remove_named_product_executes_direct():
    """'ord-0004 quita la plancha' → modify_order con remove_items (sin LLM)."""
    conv = "conv-modify-remove"
    clear_last_order_code(conv)
    store_catalog_products(conv, "t-1", _CATALOG_FIXTURE)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json=_pending_order(
            [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
        )
    )
    mock_client.patch.return_value = httpx.Response(200, json=_pending_order([], 0.0))

    res = await _try_direct_order_manage(
        "ord-0004 quita la plancha",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is not None
    assert "retiré" in res["reply"]
    mock_client.patch.assert_awaited_once()
    payload = mock_client.patch.await_args.kwargs["json"]
    assert payload["remove_items"] == ["p-plancha"]
    assert "add_items" not in payload


@pytest.mark.asyncio
async def test_order_manage_modify_without_product_fails_open_to_llm():
    """Bug del bucle: 'agregar un producto' SEGUIDO (sin nombre) con el ORD
    cacheado → devuelve None (fail-open al LLM); NUNCA re-pregunta lo mismo."""
    conv = "conv-modify-none"
    clear_last_order_code(conv)
    store_last_order_code(conv, "ORD-0004")  # cache de la consulta previa
    store_catalog_products(conv, "t-1", _CATALOG_FIXTURE)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json=_pending_order(
            [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
        )
    )

    res = await _try_direct_order_manage(
        "agregar un producto",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is None
    mock_client.patch.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_manage_modify_unknown_product_fails_open():
    """Producto inexistente (search_catalog 404 sin cache) → None; jamás se
    inventa un product_id ni se responde en bucle."""
    conv = "conv-modify-unknown"
    clear_last_order_code(conv)
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        httpx.Response(
            200, json=_pending_order(
                [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
            )
        ),
        httpx.Response(404, json={"detail": "sin coincidencias"}),
    ]

    res = await _try_direct_order_manage(
        "ord-0004 quiero agregar una tablet",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is None
    mock_client.patch.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_manage_modify_without_direction_fails_open():
    """'quiero modificar algo' (sin agregar/quitar) → None; el LLM pide el
    cambio concreto. Nunca se adivina la dirección."""
    conv = "conv-modify-undirected"
    clear_last_order_code(conv)
    store_catalog_products(conv, "t-1", _CATALOG_FIXTURE)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json=_pending_order(
            [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
        )
    )

    res = await _try_direct_order_manage(
        "ord-0004 quiero modificar algo",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is None
    mock_client.patch.assert_not_awaited()


@pytest.mark.asyncio
async def test_order_manage_modify_not_modifiable_friendly_error():
    """PATCH rechazado (pedido ya pagado mientras tanto) → respuesta amable,
    no None ni bucle."""
    conv = "conv-modify-notmod"
    clear_last_order_code(conv)
    store_catalog_products(conv, "t-1", _CATALOG_FIXTURE)
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200, json=_pending_order(
            [{"product_name": "Plancha", "quantity": 1, "subtotal": 17.0}], 17.0
        )
    )
    mock_client.patch.return_value = httpx.Response(
        422, json={"errors": {"code": "order_not_modifiable"}}
    )

    res = await _try_direct_order_manage(
        "ord-0004 quiero agregar un ventilador",
        "t-1", "123", conv, "retail", "UTC", mock_client,
    )
    assert res is not None
    assert "ya no está pendiente" in res["reply"]
    assert res["order_completed"] is False
    mock_client.patch.assert_awaited_once()


# ---------------------------------------------------------------------------
# Ventana de pago: orden PENDING con expires_at vencido NO se presenta como
# pendiente (regresión viva 08-oct-2026: el bot dijo "siguen vigentes en su
# plazo de 24 horas" con órdenes vencidas desde el 02-oct).
# ---------------------------------------------------------------------------

def _order_row(number, status, expires_at, total=17.0):
    return {
        "order_number": number,
        "status": status,
        "total": total,
        "currency": "USD",
        "payment_method": "PAGO_MOVIL",
        "fulfillment_type": "PICKUP",
        "items_count": 1,
        "expires_at": expires_at,
        "items": [
            {"product_name": "Plancha", "quantity": 1, "unit_price": total, "subtotal": total}
        ],
    }


@pytest.mark.asyncio
async def test_listado_marca_vencida_la_orden_pending_fuera_de_plazo():
    """PENDING con expires_at pasado → badge '❌ Vencido', nunca 'Pendiente'."""
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={
            "orders": [_order_row("ORD-0013", "PENDING", "2026-10-02T10:12:44+00:00")],
            "total": 1,
        },
    )
    res = await _try_direct_order_manage(
        "mis ordenes", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "❌ Vencido" in res["reply"]
    assert "⏳ Pendiente" not in res["reply"]


@pytest.mark.asyncio
async def test_listado_muestra_cuenta_regresiva_si_aun_esta_en_plazo():
    from datetime import datetime, timedelta, timezone

    expires = (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat()
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={"orders": [_order_row("ORD-0050", "PENDING", expires)], "total": 1},
    )
    res = await _try_direct_order_manage(
        "mis ordenes", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "⏳ expira en ~" in res["reply"]
    assert "Vencido" not in res["reply"]


@pytest.mark.asyncio
async def test_listado_multi_distingue_vencido_vigente_y_pagado():
    from datetime import datetime, timedelta, timezone

    expires = (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat()
    mock_client = AsyncMock()
    mock_client.get.return_value = httpx.Response(
        200,
        json={
            "orders": [
                _order_row("ORD-0013", "PENDING", "2026-10-02T10:12:44+00:00"),
                _order_row("ORD-0019", "PAID", None, total=240.0),
                _order_row("ORD-0050", "PENDING", expires),
            ],
            "total": 3,
        },
    )
    res = await _try_direct_order_manage(
        "mis ordenes", "t-1", "123", "conv-1", "retail", "UTC", mock_client
    )
    assert res is not None
    assert "ORD-0013 — ❌ Vencido" in res["reply"]
    assert "ORD-0019 — ✅ Pagado" in res["reply"]
    assert "⏳ expira en ~" in res["reply"]


def test_payment_window_label_vencido_varios_dias():
    """Etiqueta precalculada para el path LLM: el dato es imposible de ignorar."""
    label = _payment_window_label("2026-10-02T10:12:44+00:00", "PENDING")
    assert label.startswith("VENCIDO hace")


def test_payment_window_label_vigente():
    from datetime import datetime, timedelta, timezone

    fut = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    assert _payment_window_label(fut, "PENDING").startswith("Vigente")


def test_payment_window_label_solo_pending_y_fechas_validas():
    assert _payment_window_label("2026-10-02T10:12:44+00:00", "PAID") == ""
    assert _payment_window_label(None, "PENDING") == ""
    assert _payment_window_label("no-es-fecha", "PENDING") == ""
