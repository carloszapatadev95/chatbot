from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import (
    _PAYMENT_CONFIRM_INTENT_RE,
    _REFERENCE_DIGITS_RE,
    _try_payment_confirm,
)
from app.tools import execute_tool


# ---------------------------------------------------------------------------
# Regex de intención y referencia
# ---------------------------------------------------------------------------

def test_intent_re_conocé_intenciones_de_pago():
    positives = [
        "ya pagué la seña",
        "hice el pago",
        "ya lo pagué, aquí está mi comprobante",
        "te transfiero, la referencia es 123456",
        "deposité, referencia 987654321",
        "comprobante 555666777",
        "confirmo el pago, refer nro 445566",
        "ya aboné la seña 223344",
    ]
    for msg in positives:
        assert _PAYMENT_CONFIRM_INTENT_RE.search(msg), f"debe detectar intención: {msg!r}"


def test_intent_re_no_dispara_sin_pago():
    negatives = [
        "hola, quiero agendar una cita",
        "gracias",
        "¿cuánto vale la seña?",
        "no he pagado aún",
        "¿cuándo es mi cita?",
        "quiero saber el estado de mi pedido",
    ]
    for msg in negatives:
        assert not _PAYMENT_CONFIRM_INTENT_RE.search(msg), f"no debe detectar: {msg!r}"


def test_reference_re_extrae_6_a_16_digitos():
    m = _REFERENCE_DIGITS_RE.search("mi referencia es 565761 porfi")
    assert m and m.group(1) == "565761"
    # 16 dígitos standalone: match completo.
    m = _REFERENCE_DIGITS_RE.search("refer 1234567890123456 ok")
    assert m and m.group(1) == "1234567890123456"
    # Un run de 21 dígitos NO matchea (la referencia es 6-16 dígitos; un número
    # más largo suele ser un teléfono u otro dato → fail-open al LLM).
    m = _REFERENCE_DIGITS_RE.search("referencia 000123456789012345")
    assert m is None


# ---------------------------------------------------------------------------
# _try_payment_confirm — unidad
# ---------------------------------------------------------------------------

def _client_ok(body: dict, status: int = 200):
    client = MagicMock(spec=httpx.AsyncClient)
    resp = httpx.Response(status, json=body, request=httpx.Request("POST", "http://x"))
    client.post = AsyncMock(return_value=resp)
    return client


def _client_error(status: int, body: dict):
    client = MagicMock(spec=httpx.AsyncClient)
    resp = httpx.Response(status, json=body, request=httpx.Request("POST", "http://x"))
    client.post = AsyncMock(return_value=resp)
    return client


@pytest.mark.asyncio
async def test_confirm_ok_registra_referencia_y_responde():
    client = _client_ok({
        "done": True,
        "payment": {"reference": "565761", "verification_status": "PENDING", "status": "PENDING"},
        "appointment_id": "appt-1",
        "booking_code": "301455",
    })
    result = await _try_payment_confirm(
        "ya pagué, mi referencia es 565761",
        "clinic_dent_01",
        "+584245791021",
        None,
        "conv-pay-1",
        "services",
        client,
    )
    assert result is not None
    assert "565761" in result["reply"]
    assert "301455" in result["reply"]
    assert result["booking_success"] is False
    assert result["tool_calls"][0]["tool"] == "confirm_payment"
    # El POST fue a la ruta de confirmación por cliente (flujo normal). El agente
    # además avisa al owner (/notifications/owner), así que se busca la llamada
    # de confirmación entre todas, no la última.
    confirm_calls = [
        c for c in client.post.await_args_list
        if "/customers/me/payments/confirm" in (c.args[0] if c.args else "")
    ]
    assert confirm_calls, client.post.await_args_list
    call = confirm_calls[0]
    assert call.kwargs["params"]["phone"] == "+584245791021"


@pytest.mark.asyncio
async def test_confirm_ok_propaga_metodo_de_pago():
    client = _client_ok({
        "done": True,
        "payment": {"reference": "121212", "verification_status": "PENDING", "status": "PENDING"},
        "booking_code": "5088",
    })
    result = await _try_payment_confirm(
        "ya pagué por zelle, refer 121212",
        "clinic_dent_01",
        "+584245791021",
        None,
        "conv-pay-2",
        "services",
        client,
    )
    assert result is not None
    assert "Zelle" in result["reply"]
    call = client.post.call_args
    assert call.kwargs["json"]["payment_method"] == "ZELLE"


@pytest.mark.asyncio
async def test_sin_intencion_o_sin_referencia_devuelve_none():
    client = MagicMock(spec=httpx.AsyncClient)
    assert await _try_payment_confirm("¿cuánto vale la seña?", "c", "+1", None, "cv", "services", client) is None
    assert await _try_payment_confirm("ya pagué!", "c", "+1", None, "cv", "services", client) is None
    # "dame mi comprobante" trae la palabra pero sin dígitos de referencia →
    # no es un confirm de pago; fail-open al LLM.
    assert await _try_payment_confirm(
        "¿me pueden dar mi comprobante de la cita?", "c", "+1", None, "cv", "services", client
    ) is None
    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_sin_cita_pending_devuelve_none_fail_open():
    client = _client_error(404, {"code": "no_pending_payment", "detail": "El cliente no tiene una cita pendiente de pago."})
    result = await _try_payment_confirm(
        "ya pagué, refer 123456",
        "clinic_dent_01", "+584245791021", None, "conv-pay-3", "services", client,
    )
    assert result is None, "Sin cita PENDING_PAYMENT el LLM explica con datos reales."


@pytest.mark.asyncio
async def test_payment_ya_paid_devuelve_none_fail_open():
    client = _client_error(422, {"code": "payment_not_pending", "detail": "El pago no está PENDING."})
    assert await _try_payment_confirm(
        "ya pagué, refer 123456",
        "clinic_dent_01", "+584245791021", None, "conv-pay-4", "services", client,
    ) is None


@pytest.mark.asyncio
async def test_retail_si_aplica_el_interceptor_para_pedido_tienda():
    """Motor local global (01-oct): retail entra igual — la orden de la tienda
    entra al ledger `payments` (anti-fraude igual que las citas). Antes este
    mismo caso devolvía None y el LLM inventaba la confirmaci´on al cliente."""
    client = _client_ok({
        "done": True,
        "payment": {"reference": "9874652", "verification_status": "PENDING", "status": "PENDING"},
        "appointment_id": None,
        "booking_code": None,
    })
    result = await _try_payment_confirm(
        "ya pagué, ref 9874652", "inv-1", "+1", None, "cv", "retail", client,
    )
    assert result is not None
    assert "9874652" in result["reply"]


@pytest.mark.asyncio
async def test_referencia_desnuda_con_pago_pendiente_registra():
    """Cliente pega solo los dígitos cuando acaba de comprar: a tientas el
    agente preguntaba y el LLM improvisaba. Ahora el atajo registra directo."""
    client = _client_ok({
        "done": True,
        "payment": {"reference": "231456", "verification_status": "PENDING", "status": "PENDING"},
    })
    result = await _try_payment_confirm(
        "231456", "inv-1", "+58", None, "cv", "retail", client,
    )
    assert result is not None
    # Se confirma el pago y además se avisa al owner (notificaciones/owner):
    # ya no es un único POST.
    urls = [c.args[0] if c.args else c.kwargs.get("url", "") for c in client.post.await_args_list]
    assert any("/customers/me/payments/confirm" in u for u in urls), urls
    assert any("/notifications/owner" in u for u in urls), urls


@pytest.mark.asyncio
async def test_flujo_recordatorio_bloquea_interceptor():
    client = MagicMock(spec=httpx.AsyncClient)
    assert await _try_payment_confirm(
        "ya pagué, refer 123456", "clinic_dent_01", "+584245791021", None, "cv", "services", client,
        reminder_pending=True,
    ) is None
    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_error_red_devuelve_none_fail_open():
    client = MagicMock(spec=httpx.AsyncClient)
    client.post = AsyncMock(side_effect=httpx.ConnectError("boom"))
    assert await _try_payment_confirm(
        "ya pagué, refer 123456", "clinic_dent_01", "+584245791021", None, "cv", "services", client,
    ) is None


# ---------------------------------------------------------------------------
# Tool confirm_payment (dispatch real)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_execute_tool_confirm_payment_dispatch():
    client = MagicMock(spec=httpx.AsyncClient)
    resp = httpx.Response(200, json={"done": True, "payment": {"reference": "998877", "verification_status": "PENDING", "status": "PENDING"}},
                         request=httpx.Request("POST", "http://x"))
    client.post = AsyncMock(return_value=resp)

    r = await execute_tool(
        "confirm_payment",
        {"reference": "998877", "payment_method": "PAGO_MOVIL"},
        "clinic_dent_01",
        client,
        "+584245791021",
        None,
        "conv-pay-5",
    )
    assert r["error"] is None
    out = r["result"]
    assert out["done"] is True
    assert out["verification_status"] == "PENDING"
    call = client.post.call_args
    assert "/customers/me/payments/confirm" in call.args[0]
    assert "phone" in call.kwargs["params"]


@pytest.mark.asyncio
async def test_execute_tool_confirm_payment_sin_referencia_error():
    client = MagicMock(spec=httpx.AsyncClient)
    r = await execute_tool("confirm_payment", {}, "t", client)
    assert r["error"] is None
    assert r["result"]["error"]["code"] == "missing_args"
    client.post.assert_not_called()