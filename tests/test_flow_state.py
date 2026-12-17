from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import (
    _extract_customer_name_checkout,
    _extract_delivery,
    _extract_payment_method,
    _slot_selection_pending,
    _try_checkout_confirmation,
)
from app.tools import (
    add_to_cart_cache,
    clear_checkout_state,
    get_cart_cache,
    get_checkout_state,
    _SLOT_CACHE,
    store_checkout_state,
    store_slots,
)


def _checkout_payload(client) -> dict:
    """Payload del POST a /orders (checkout_order).

    El agente hace más de un POST por turno (checkout + aviso al owner por
    /notifications/owner), así que `await_args` (el ÚLTIMO) ya no es el checkout.
    """
    for call in client.post.await_args_list:
        url = call.args[0] if call.args else call.kwargs.get("url", "")
        if isinstance(url, str) and url.endswith("/orders"):
            return call.kwargs.get("json") or {}
    raise AssertionError(f"no se hizo POST a /orders; llamadas: {client.post.await_args_list}")


@pytest.fixture(autouse=True)
def _clean_caches():
    from app.tools import _CART_CACHE, _CHECKOUT_STATE_CACHE

    _SLOT_CACHE.clear()
    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()
    yield
    _SLOT_CACHE.clear()
    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()


def _store_slots(
    conv: str,
    starts: tuple[str, ...] = ("2026-09-13T12:40:00Z",),
):
    store_slots(
        conv,
        "t-1",
        "srv-1",
        "staff-1",
        "2026-09-13",
        [
            {
                "start_time": s,
                "end_time": "2026-09-13T13:00:00Z",
                "staff_id": "staff-1",
                "staff_name": "Mec. Ríos",
            }
            for s in starts
        ],
    )


# ---------------------------------------------------------------------------
# Bloqueo de transición Cita→Venta (_slot_selection_pending)
# ---------------------------------------------------------------------------
def test_slot_pending_true_con_reserva_pendiente():
    _store_slots("conv", ("2026-09-13T12:40:00Z", "2026-09-13T12:55:00Z"))
    # Fuera de rango
    assert _slot_selection_pending("hybrid", "conv", "t-1", "7, carlos") is False
    # Dentro de rango, número limpio
    assert _slot_selection_pending("hybrid", "conv", "t-1", "2") is True
    assert _slot_selection_pending("services", "conv", "t-1", "opción 1") is True


def test_slot_pending_false_sin_slots_cacheados():
    assert _slot_selection_pending("hybrid", "conv", "t-1", "1") is False


def test_slot_pending_false_compra_explicita():
    _store_slots("conv", ("2026-09-13T12:40:00Z", "2026-09-13T12:55:00Z"))
    # "3 unidades del filtro" es CANTIDAD de una compra → NO slot
    assert _slot_selection_pending("hybrid", "conv", "t-1", "3 unidades del filtro") is False


def test_slot_pending_false_opcion_carrito():
    _store_slots("conv", ("2026-09-13T12:40:00Z",) * 3)
    # "2 de la opción 1" → frase de cantidad/opción → no slot
    assert _slot_selection_pending("hybrid", "conv", "t-1", "2 de la opción 1") is False


def test_slot_pending_false_otro_tenant():
    _store_slots("conv", ("2026-09-13T12:40:00Z",))
    assert _slot_selection_pending("hybrid", "conv", "t-OTRO", "1") is False


def test_slot_pending_false_reminder():
    _store_slots("conv", ("2026-09-13T12:40:00Z",))
    assert _slot_selection_pending(
        "hybrid", "conv", "t-1", "1", reminder_pending=True
    ) is False


def test_slot_pending_false_mensaje_vacio():
    _store_slots("conv", ("2026-09-13T12:40:00Z",))
    assert _slot_selection_pending("hybrid", "conv", "t-1", "") is False
    assert _slot_selection_pending("hybrid", "conv", "t-1", None) is False


# ---------------------------------------------------------------------------
# Checkout Trigger: extracción de pago/entrega y confirmación de cierre
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "message,expected",
    [
        ("pagar con zelle", "ZELLE"),
        ("pago efectivo", "EFECTIVO"),
        ("pago movil", "PAGO_MOVIL"),
        ("transferencia", "PAGO_MOVIL"),
        ("quiero confirmar mi pedido", None),
        ("hola", None),
        ("", None),
    ],
)
def test_extract_payment_method(message, expected):
    assert _extract_payment_method(message) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        ("retiro en el local", "PICKUP"),
        ("pickup por favor", "PICKUP"),
        ("envíenmelo a domicilio", "HOME"),
        ("entrega a domicilio", "HOME"),
        ("", "PICKUP"),
    ],
)
def test_extract_delivery(message, expected):
    assert _extract_delivery(message) == expected


def _client(order_status=201):
    client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = order_status
    resp.json.return_value = {
        "id": "order-uuid-1",
        "order_id": "ORD-123",
        "status": "PENDING",
        "order_number": "ORD-1234",
        "total": 66.0,
    }
    client.post.return_value = resp
    return client


def _with_cart(conv: str, delivery: str | None = "PICKUP"):
    add_to_cart_cache(
        conv,
        "t-1",
        {
            "product_id": "p-aceite",
            "product_name": "Aceite de Motor 15W40 (4L)",
            "quantity": 3,
            "price": 22.0,
        },
    )
    # La entrega ahora es un dato obligatorio del checkout: sin ella el bot
    # pregunta (antes asumia PICKUP en silencio). Los tests de flujo la fijan
    # al inicio para no depender de que el mensaje la traiga.
    if delivery:
        store_checkout_state(conv, "t-1", delivery=delivery)


def _with_cart2(conv: str):
    add_to_cart_cache(
        conv,
        "t-1",
        {
            "product_id": "p-filtro",
            "product_name": "Filtro de Aire",
            "quantity": 1,
            "price": 12.0,
        },
    )


def test_checkout_trigger_executes():
    conv = "conv-ok"
    _with_cart(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="confirmar pago movil",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=[{"role": "user", "content": "soy Juan Pérez"}],
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client,
        )
    )
    assert result is not None
    assert result["order_completed"] is True
    assert "Pedido confirmado" in result["reply"]
    assert "$66.00" in result["reply"]
    submitted = _checkout_payload(client)
    assert submitted["payment_method"] == "PAGO_MOVIL"
    assert submitted["customer_name"] == "Juan Pérez"
    assert submitted["delivery_address"] == "PICKUP"


def test_checkout_trigger_no_cart_returns_none():
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="listo",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id="conv-empty",
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert result is None
    client.post.assert_not_awaited()


def test_checkout_trigger_ignores_booking_message():
    conv = "conv-cita"
    _with_cart(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="agendar una cita",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert result is None
    client.post.assert_not_awaited()


def test_checkout_trigger_asks_missing_payment_and_name():
    conv = "conv-missing"
    _with_cart(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="confirmar mi pedido",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert result is not None
    assert result["order_completed"] is False
    assert "nombre" in result["reply"]
    assert "método de pago" in result["reply"]
    client.post.assert_not_awaited()


def test_checkout_trigger_passes_all_data_from_message():
    conv = "conv-full"
    _with_cart(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="finalizar pedido, pago con zelle y envío a domicilio",
            tenant_id="t-1",
            customer_phone=None,
            customer_id="c-1",
            context=[{"role": "user", "content": "mi nombre es Carlos Zapata"}],
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    # Envio a domicilio SIN direccion: no se crea la orden, se pide la direccion.
    assert result is not None
    assert result["order_completed"] is False
    assert "direcci" in (result.get("reply") or "").lower()

    # El turno siguiente con la direccion completa el checkout con el texto real.
    result = asyncio.run(
        _try_checkout_confirmation(
            message="av principal 123, sector centro, Barquisimeto",
            tenant_id="t-1",
            customer_phone=None,
            customer_id="c-1",
            context=[{"role": "user", "content": "mi nombre es Carlos Zapata"}],
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert result is not None
    assert result["order_completed"] is True
    submitted = _checkout_payload(client)
    assert submitted["payment_method"] == "ZELLE"
    assert submitted["delivery_address"] == "av principal 123, sector centro, Barquisimeto"
    assert submitted["customer_name"] == "Carlos Zapata"


def test_checkout_trigger_skips_when_slot_pending():
    conv = "conv-slot"
    _store_slots(conv, ("2026-09-13T12:40:00Z",))
    _with_cart(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="listo",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
            slot_pending=True,
        )
    )
    assert result is None
    client.post.assert_not_awaited()


def test_checkout_trigger_api_error_message():
    conv = "conv-error"
    _with_cart(conv)
    client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 400
    resp.json.return_value = {"detail": "error"}
    client.post.return_value = resp
    result = asyncio.run(
        _try_checkout_confirmation(
            message="listo pago efectivo",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=[{"role": "user", "content": "soy Juan"}],
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert result is not None
    assert result["order_completed"] is False
    assert "No pude" in result["reply"] or "intentarlo" in result["reply"]


# ---------------------------------------------------------------------------
# Checkout: persistencia de datos acumulados, inmutabilidad del carrito y
# disparo automático (anti-amnesia de pago)
# ---------------------------------------------------------------------------


def test_checkout_gathers_name_then_payment_across_turns():
    """El nombre dado en un mensaje anterior se reutiliza: NO se vuelve a pedir."""
    conv = "conv-acum-nombre"
    _with_cart(conv)
    clear_checkout_state(conv)
    client = _client()

    # Turno 1: solo confirma → falta nombre + pago
    r1 = asyncio.run(
        _try_checkout_confirmation(
            message="confirmar",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r1 is not None
    assert r1["order_completed"] is False
    assert "nombre" in r1["reply"]
    assert "método de pago" in r1["reply"]
    client.post.assert_not_awaited()
    assert get_checkout_state(conv) is not None

    # Turno 2: el cliente da SOLO el nombre → solo falta el pago, NO el nombre
    r2 = asyncio.run(
        _try_checkout_confirmation(
            message="soy María González",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r2 is not None
    assert r2["order_completed"] is False
    assert "nombre" not in r2["reply"]
    assert "método de pago" in r2["reply"]
    client.post.assert_not_awaited()
    assert get_checkout_state(conv)["name"] == "María González"

    # Turno 3: da el pago y la entrega → se acumula y DISPARA checkout automático
    r3 = asyncio.run(
        _try_checkout_confirmation(
            message="zelle, retiro en tienda",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r3 is not None
    assert r3["order_completed"] is True
    submitted = _checkout_payload(client)
    assert submitted["customer_name"] == "María González"
    assert submitted["payment_method"] == "ZELLE"
    assert submitted["delivery_address"] == "PICKUP"
    clear_checkout_state(conv)


def test_checkout_does_not_clear_cart_when_answering_logistics():
    """Responder 'pickup'/'zelle' NUNCA vacía el carrito: los ítems quedan
    intactos mientras aún falta algún dato y no se ha disparado el checkout."""
    conv = "conv-cart-intacto"
    _with_cart(conv)
    _with_cart2(conv)
    clear_checkout_state(conv)
    client = _client()

    # Turno 1: confirmar sin nombre ni pago → pide ambos, carrito intacto
    r1 = asyncio.run(
        _try_checkout_confirmation(
            message="finalizar pedido, retiro en tienda",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r1 is not None and r1["order_completed"] is False
    cart_after1 = get_cart_cache(conv)
    assert len((cart_after1 or {}).get("items") or []) == 2

    # Turno 2: el usuario contesta la pregunta de pago pero falta el nombre →
    # NO se dispara checkout (falta dato), y el carrito sigue intacto
    r2 = asyncio.run(
        _try_checkout_confirmation(
            message="efectivo, retiro en tienda",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="hybrid",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    cart_after2 = get_cart_cache(conv)
    assert r2 is not None
    assert r2["order_completed"] is False
    assert "nombre" in r2["reply"]
    assert len((cart_after2 or {}).get("items") or []) == 2
    client.post.assert_not_awaited()
    clear_checkout_state(conv)


def test_checkout_auto_fires_when_all_three_fields_known():
    """Con carrito + nombre + pago + entrega ya acumulados, un 'sí' cualquiera
    dispara checkout_order automáticamente, sin preguntas redundantes."""
    conv = "conv-auto"
    _with_cart(conv)
    store_checkout_state(
        conv, "t-1", name="Pedro López", payment="PAGO_MOVIL", delivery="HOME",
        address="Calle 5, Casa 12, Barquisimeto",
    )
    client = _client()
    r = asyncio.run(
        _try_checkout_confirmation(
            message="sí",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r is not None
    assert r["order_completed"] is True
    submitted = _checkout_payload(client)
    assert submitted["customer_name"] == "Pedro López"
    assert submitted["payment_method"] == "PAGO_MOVIL"
    assert submitted["delivery_address"] == "Calle 5, Casa 12, Barquisimeto"
    clear_checkout_state(conv)


def test_checkout_does_not_mix_fields_across_conversations():
    """Estado de checkout es por conversación: una conv no contamina otra."""
    conv1 = "conv-a"
    conv2 = "conv-b"
    store_checkout_state(conv1, "t-1", name="Ana Ruiz", payment="ZELLE")
    clear_checkout_state(conv2)
    assert get_checkout_state(conv2) is None or get_checkout_state(conv2).get("name") is None


def test_checkout_reset_payment_field_on_invalid_method():
    """Un pago inválido se olvida (reset) para que el cliente re-elija; el nombre
    acumulado se conserva. checkout_order valida el pago localmente (sin HTTP)."""
    conv = "conv-reset"
    _with_cart(conv)
    store_checkout_state(conv, "t-1", name="Luis Mata", payment="BITCOIN")
    client = _client()
    r = asyncio.run(
        _try_checkout_confirmation(
            message="sí",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r is not None
    assert r["order_completed"] is False
    assert "PAGO_MOVIL" in r["reply"]
    state = get_checkout_state(conv)
    assert state is not None
    assert state.get("name") == "Luis Mata"
    assert state.get("payment") is None
    client.post.assert_not_awaited()


# ---------------------------------------------------------------------------
# Checkout: nombre SUELTO (bug 14-sep-2026) — el cliente escribe su nombre sin
# "me llamo/soy" y el checkout quedaba en loop pidiéndolo siempre
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "message,expected",
    [
        ("me llamo Carlos Zapata", "Carlos Zapata"),
        ("soy Ana María Ruiz", "Ana María Ruiz"),
        ("carlos zapata efectivo", "Carlos Zapata"),
        ("Carlos zapata", "Carlos Zapata"),
        ("si carlos zapata", "Carlos Zapata"),
        ("carlos zapata, pago con zelle", "Carlos Zapata"),
        # Sin nombre real → ""
        ("efectivo", ""),
        ("confirmar mi pedido", ""),
        ("si", ""),
        ("no quiero nada más", ""),
        ("hola", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_extract_customer_name_checkout(message, expected):
    assert _extract_customer_name_checkout(message) == expected


def test_checkout_bare_name_with_payment_completes():
    """Con pago ya acumulado (EFECTIVO), el nombre suelto 'carlos zapata' del
    siguiente turno completa la orden (bug: antes solo se capturaba con
    'me llamo/soy' y el nombre se perdía → loop)."""
    conv = "conv-nombre-suelto"
    _with_cart(conv)
    store_checkout_state(conv, "t-1", payment="EFECTIVO")
    client = _client()
    r = asyncio.run(
        _try_checkout_confirmation(
            message="carlos zapata",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r is not None and r["order_completed"] is True
    submitted = _checkout_payload(client)
    assert submitted["customer_name"] == "Carlos Zapata"
    assert submitted["payment_method"] == "EFECTIVO"
    assert submitted["delivery_address"] == "PICKUP"
    clear_checkout_state(conv)


def test_checkout_bare_name_after_confirm_flow():
    """Tras 'confirmar' (pide nombre+pago), un turno con 'carlos zapata efectivo'
    completa la orden sin volver a pedir nada (bug real reportado)."""
    conv = "conv-confirm-nombre"
    _with_cart(conv)
    clear_checkout_state(conv)
    client = _client()

    r1 = asyncio.run(
        _try_checkout_confirmation(
            message="confirma el pedido, retiro en tienda",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r1 is not None and r1["order_completed"] is False
    assert "nombre" in r1["reply"]
    assert "método de pago" in r1["reply"]
    client.post.assert_not_awaited()

    r2 = asyncio.run(
        _try_checkout_confirmation(
            message="carlos zapata efectivo, retiro en tienda",
            tenant_id="t-1",
            customer_phone=None,
            customer_id=None,
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="UTC",
            http_client=client,
        )
    )
    assert r2 is not None and r2["order_completed"] is True
    submitted = _checkout_payload(client)
    assert submitted["customer_name"] == "Carlos Zapata"
    assert submitted["payment_method"] == "EFECTIVO"
    assert submitted["delivery_address"] == "PICKUP"
    clear_checkout_state(conv)
    clear_checkout_state(conv)

def test_checkout_confirmacion_entrega_instrucciones_reales_de_pago():
    """01-oct (motor local): la confirmación del pedido trae las cuentas
    REALES del negocio (payment_instructions) — el LLM jamás las inventa."""
    conv = "conv-instr"
    _with_cart(conv)
    client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 201
    resp.json.return_value = {
        "id": "order-uuid-9",
        "order_id": "ORD-9",
        "order_number": "ORD-9911",
        "status": "PENDING",
        "total": 66.0,
        "payment_instructions": [
            "Pago Móvil: 04241110000 (C.I. V-111) · Banesco (0134)",
            "Monto exacto a pagar: Bs 6.600,00 (tasa BCV del 2026-10-01)",
        ],
    }
    client.post.return_value = resp

    result = asyncio.run(
        _try_checkout_confirmation(
            message="confirmar pago movil",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=[{"role": "user", "content": "soy Juan Pérez"}],
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client,
        )
    )

    assert result is not None and result["order_completed"] is True
    reply = result["reply"]
    assert "04241110000" in reply
    assert "Banesco (0134)" in reply
    assert "Bs 6.600,00" in reply
    assert "Envíame la referencia" in reply


def test_checkout_efectivo_en_tienda_no_muestra_cuentas():
    """PICKUP+EFECTIVO: no hay cuenta bancaria que mostrar (paga en tienda)."""
    conv = "conv-cash"
    _with_cart(conv)
    client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 201
    resp.json.return_value = {
        "order_id": "ORD-2",
        "order_number": "ORD-9922",
        "status": "PENDING",
        "total": 66.0,
        "payment_instructions": ["Efectivo / depósito en tienda", "Pago Móvil: 04241110000"],
    }
    client.post.return_value = resp

    result = asyncio.run(
        _try_checkout_confirmation(
            message="confirmar, pago en efectivo",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=[{"role": "user", "content": "me llamo Juan Pérez"}],
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client,
        )
    )

    assert result is not None and result["order_completed"] is True
    assert "04241110000" not in result["reply"]


# ---------------------------------------------------------------------------
# Validación de CIUDAD en delivery a domicilio (FASE plan 17-dic, cz-shop):
# el negocio entrega SOLO en Barquisimeto; una dirección sin ciudad se
# rechaza y se pide retiro o dirección en Barquisimeto.
# ---------------------------------------------------------------------------

def _home_setup(conv: str):
    add_to_cart_cache(
        conv,
        "t-1",
        {"product_id": "p-bolso", "product_name": "Bolso Táctico", "quantity": 1, "price": 13.0},
    )
    store_checkout_state(conv, "t-1", name="Carlos Zapata", payment="PAGO_MOVIL", delivery="HOME")


def test_domicilio_sin_ciudad_bloquea_y_pide_retiro_o_barquisimeto():
    conv = "conv-ciudad-1"
    _home_setup(conv)
    result = asyncio.run(
        _try_checkout_confirmation(
            message="Puble nuevo calle 20 casa 45",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=_client(),
        )
    )
    assert result is not None
    assert "Barquisimeto" in result["reply"]
    assert result["order_completed"] is False
    # La entrega (HOME) se conserva; la direccion se descarta y se re-arma la
    # captura para que el mensaje siguiente (con la ciudad) entre directo.
    from app.tools import get_checkout_state
    st = get_checkout_state(conv)
    assert st.get("delivery") == "HOME", "la entrega se conserva"
    assert not st.get("address"), "la direccion sin ciudad se descarta"
    assert st.get("address_pending") is True, "re-arma la captura de direccion"


def test_domicilio_con_barquisimeto_procede():
    conv = "conv-ciudad-2"
    _home_setup(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="Av Venezuela calle 8, Barquisimeto",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client,
        )
    )
    assert result is not None
    assert result["order_completed"] is True
    submitted = _checkout_payload(client)
    assert "Barquisimeto" in submitted["delivery_address"]


def test_domicilio_acepta_lara_y_bqto_como_ciudad():
    conv = "conv-ciudad-3"
    _home_setup(conv)
    client = _client()
    result = asyncio.run(
        _try_checkout_confirmation(
            message="Carrera 19 con calle 23, zona centro, Lara",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client,
        )
    )
    assert result["order_completed"] is True

    conv2 = "conv-ciudad-4"
    _home_setup(conv2)
    client2 = _client()
    result2 = asyncio.run(
        _try_checkout_confirmation(
            message="Calle 9 entre 13 y 15, Bqto",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=None,
            conversation_id=conv2,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=client2,
        )
    )
    assert result2["order_completed"] is True


def test_retiro_en_tienda_no_pide_ciudad():
    conv = "conv-ciudad-5"
    add_to_cart_cache(
        conv,
        "t-1",
        {"product_id": "p-bolso", "product_name": "Bolso Táctico", "quantity": 1, "price": 13.0},
    )
    store_checkout_state(conv, "t-1", name="Carlos", payment="EFECTIVO", delivery="PICKUP")
    result = asyncio.run(
        _try_checkout_confirmation(
            message="procedo",
            tenant_id="t-1",
            customer_phone="+584241234567",
            customer_id="c-1",
            context=None,
            conversation_id=conv,
            business_model="retail",
            tenant_tz="America/Caracas",
            http_client=_client(),
        )
    )
    assert result is not None
    assert result["order_completed"] is True
    assert "Barquisimeto" not in result["reply"]
