"""01-oct — Shortcut determinista de métodos de pago por WhatsApp.

"¿cómo les pago?" / "pago móvil" / "datos bancarios" → responde con las cuentas
REALES del tenant (endpoint /tenants/{id}/payment-methods), SIN LLM y sin
inventar. No roba flujos (slot pendiente, recordatorio, carrito activo).
"""

from __future__ import annotations

import httpx
import pytest

from app.agent import _try_payment_methods_info


INSTRUCCIONES = [
    "Pago Móvil: 04241110000 (C.I. V-1) · Banesco (0134)",
    "Zelle: pagos@test.local",
]


class _FakeResponse:
    def __init__(self, data=None, status=200):
        self._data = data or {"business_name": "Negocio T", "instructions": INSTRUCCIONES}
        self.status_code = status

    def json(self):
        return self._data


class _FakeClient:
    def __init__(self, data=None, status=200):
        self._resp = _FakeResponse(data, status)
        self.calls: list[str] = []

    async def get(self, path, timeout=None):
        self.calls.append(path)
        return self._resp


async def _call(message: str, client=None, cart=None):
    """Wrapper: sin lógica de carrito (los tests no la necesitan)."""
    return await _try_payment_methods_info(
        message=message,
        tenant_id="t1",
        business_model="retail",
        http_client=client or _FakeClient(),
        conversation_id="conv-1",
        reminder_pending=False,
    )


@pytest.mark.asyncio
async def test_pregunta_como_pagar_responde_con_metodos_reales():
    client = _FakeClient()

    r = await _call("hola, cómo les pago?", client=client)

    assert r is not None
    assert client.calls == ["/tenants/t1/payment-methods"]
    reply = str(r["reply"])
    assert "Pago Móvil: 04241110000" in reply
    assert "Banesco (0134)" in reply
    assert "Zelle: pagos@test.local" in reply
    assert "skill" not in reply.lower()  # nada inventado


@pytest.mark.asyncio
async def test_no_dispara_ante_saludo():
    assert await _call("hola buenas tardes") is None
    assert await _call("quiero agendar una cita") is None


@pytest.mark.asyncio
async def test_fail_open_si_laravel_cae():
    class Boom(_FakeClient):
        async def get(self, path, timeout=None):
            raise httpx.ConnectError("caído")

    assert await _call("cómo pago?", client=Boom()) is None


@pytest.mark.asyncio
async def test_no_roba_cuando_la_lista_esta_vacia():
    client = _FakeClient(data={"business_name": "T", "instructions": []})
    assert await _call("métodos de pago?", client=client) is None  # → LLM pregunta


@pytest.mark.asyncio
async def test_status_no_200_devuelve_none():
    client = _FakeClient(status=500)
    assert await _call("datos para pagar?", client=client) is None


@pytest.mark.asyncio
async def test_tenant_404_no_inventa():
    client = _FakeClient(status=404)
    assert await _call("pago móvil?", client=client) is None


@pytest.mark.asyncio
async def test_no_toca_recordatorio_pendiente():
    out = await _try_payment_methods_info(
        message="cómo pago?",
        tenant_id="t1",
        business_model="services",
        http_client=_FakeClient(),
        conversation_id="c2",
        reminder_pending=True,
    )
    assert out is None


@pytest.mark.asyncio
async def test_con_carrito_activo_se_queda_en_checkout():
    from app.tools import store_cart_snapshot, clear_agent_caches

    clear_agent_caches("conv-cart")
    store_cart_snapshot("conv-cart", "t1", [{"id": "p1", "name": "X", "price": 10.0, "quantity": 1}])

    out = await _try_payment_methods_info(
        message="pago móvil?",
        tenant_id="t1",
        business_model="retail",
        http_client=_FakeClient(),
        conversation_id="conv-cart",
        reminder_pending=False,
    )
    clear_agent_caches("conv-cart")

    assert out is None, "El carrito activo no se interrumpe por una consulta de pagos."
