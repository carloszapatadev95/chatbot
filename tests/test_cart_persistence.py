from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import process
from app.tools import (
    _CART_CACHE,
    _CHECKOUT_STATE_CACHE,
    _PENDING_PRODUCT_CACHE,
    add_to_cart_cache,
    clear_cart_cache,
    get_cart_cache,
    store_checkout_state,
    store_pending_product,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()
    yield
    _CART_CACHE.clear()
    _CHECKOUT_STATE_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()


def _config(**overrides) -> dict:
    base = {
        "tenant_id": "t-1",
        "agent_name": "Javier",
        "tone": "directo",
        "business_model": "retail",
        "provider_name": "ollama",
        "llm_model_name": "qwen2.5:3b",
        "model_name": None,
        "llm_model_id": 9,
        "temperature": 0.7,
        "max_output_tokens": 1024,
        "top_p": 0.95,
        "resolved_api_key": None,
        "provider_config": {},
        "system_prompt_override": None,
    }
    base.update(overrides)
    return base


def _settings():
    from app.config import Settings

    return Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        tool_base_url="http://testserver/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )


class _CartClient:
    """Fake httpx.AsyncClient que simula el API de Laravel para el carrito:
    GET /customers/me/cart?phone= devuelve el estado guardado en `self.state`;
    PUT lo pisa (snapshot) y DELETE lo borra."""

    def __init__(self, state: dict | None = None):
        self.state = state or {}
        self.puts: list[dict] = []
        self.deletes = 0
        self.gets = 0

    async def _resp(self, status: int, json_body: dict):
        resp = MagicMock()
        resp.status_code = status
        resp.json.return_value = json_body
        resp.text = ""
        return resp

    async def get(self, url: str, **kwargs):
        self.gets += 1
        if not self.state:
            return await self._resp(404, {
                "type": "problem/customer-not-found",
                "title": "Customer not found",
                "detail": "No existe.",
            })
        return await self._resp(200, {
            "customer_id": "c-1",
            **self.state,
        })

    async def put(self, url: str, **kwargs):
        self.puts.append(kwargs.get("json") or {})
        body = kwargs.get("json") or {}
        for key in ("items", "checkout_state", "pending_product"):
            if key in body:
                self.state[key] = body[key]
            else:
                self.state.pop(key, None)
        return await self._resp(200, {"stored": True, **self.state})

    async def delete(self, url: str, **kwargs):
        self.deletes += 1
        self.state = {}
        return await self._resp(200, {"deleted": True})


class _FakeProvider:
    async def generate(self, **kwargs):
        class _R:
            text = "En un momento te confirmo los detalles."
        return _R()


# ---------------------------------------------------------------------------
# hydrate: tras un "reinicio" (RAM vacía) el carrito se restaura desde Laravel
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_hydrate_restores_cart_after_process_restart():
    client = _CartClient(state={
        "items": [{"product_id": "p-1", "name": "Ventilador", "quantity": 2, "price": 60.0, "notes": ""}],
        "checkout_state": {"name": "Carlos", "payment": "EFECTIVO"},
        "pending_product": {"id": "p-2", "name": "Cama", "price": 180.0, "currency": "USD"},
    })

    with patch("app.agent.provider_factory", return_value=_FakeProvider()), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        await process(
            message="gracias por la informacion",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-restart",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )

    cart = get_cart_cache("conv-restart")
    assert cart is not None
    assert len(cart["items"]) == 1
    assert cart["items"][0]["product_id"] == "p-1"
    assert cart["items"][0]["quantity"] == 2


@pytest.mark.asyncio
async def test_hydrate_does_not_persist_for_agenda_only_tenant():
    client = _CartClient(state={"items": []})
    with patch("app.agent.provider_factory", return_value=_FakeProvider()), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        await process(
            message="hola",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-agenda",
            reminder_pending=False,
            config=_config(business_model="services"),
            settings=_settings(),
            http_client=client,
        )
    # business_model=services → ni GET ni PUT ni DELETE (sin carrito nunca)
    assert client.gets == 0
    assert client.puts == []
    assert client.deletes == 0


@pytest.mark.asyncio
async def test_persist_pushes_full_snapshot_after_turn():
    from app.tools import persist_conversation_state

    client = _CartClient()
    add_to_cart_cache("conv-turn", "t-1", {
        "product_id": "p-1", "product_name": "Ventilador", "quantity": 2, "price": 60.0,
    })
    store_checkout_state("conv-turn", "t-1", name="Carlos", payment="EFECTIVO", delivery="PICKUP")
    store_pending_product("conv-turn", "t-1", {"id": "p-2", "name": "Cama", "price": 180.0})

    await persist_conversation_state(
        client, "t-1", "+584241234567", "c-1", "conv-turn"
    )

    # Se persistió el snapshot completo en PUT
    assert len(client.puts) == 1
    payload = client.puts[0]
    assert payload["items"][0]["product_id"] == "p-1"
    assert payload["checkout_state"]["name"] == "Carlos"
    assert payload["pending_product"]["id"] == "p-2"


@pytest.mark.asyncio
async def test_persist_without_phone_is_fail_closed():
    from app.tools import persist_conversation_state

    client = _CartClient()
    add_to_cart_cache("conv-nophone", "t-1", {
        "product_id": "p-1", "product_name": "Ventilador", "quantity": 1, "price": 60.0,
    })

    await persist_conversation_state(client, "t-1", None, "me", "conv-nophone")

    assert client.puts == []
    assert client.deletes == 0


@pytest.mark.asyncio
async def test_clean_greeting_with_cart_asks_and_keeps_items():
    """El 'hola' con carrito NO borra: pregunta y conserva los items (opcion 3).
    El carrito remoto no debe tocarse todavia."""
    client = _CartClient(state={
        "items": [{"product_id": "p-1", "name": "Ventilador", "quantity": 1, "price": 60.0, "notes": ""}],
    })

    with patch("app.agent.provider_factory", return_value=_FakeProvider()), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        out = await process(
            message="Hola",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-greet",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )

    assert "seguir con este carrito" in (out.get("reply") or ""), out
    # Puede haber un PUT de refresco del estado, pero NUNCA con items vacios:
    # el carrito del cliente sigue intacto.
    assert client.deletes == 0, client.deletes
    assert all(p2.get("items") for p2 in client.puts), client.puts


@pytest.mark.asyncio
async def test_clean_greeting_declined_clears_remote_cart():
    """Si el cliente responde 'no' a la pregunta, SI se vacia el carrito remoto."""
    client = _CartClient(state={
        "items": [{"product_id": "p-1", "name": "Ventilador", "quantity": 1, "price": 60.0, "notes": ""}],
    })

    with patch("app.agent.provider_factory", return_value=_FakeProvider()), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        await process(
            message="Hola",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-greet-2",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )
        out = await process(
            message="no",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-greet-2",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )

    assert "vaci" in (out.get("reply") or "").lower(), out
    assert client.deletes >= 1 or any(p.get("items") == [] for p in client.puts)


@pytest.mark.asyncio
async def test_clean_greeting_accepted_keeps_cart_and_shows_summary():
    """Si el cliente responde 'si', se conserva el carrito y se muestra el resumen."""
    client = _CartClient(state={
        "items": [{"product_id": "p-1", "name": "Ventilador", "quantity": 1, "price": 60.0, "notes": ""}],
    })

    with patch("app.agent.provider_factory", return_value=_FakeProvider()), \
         patch("app.agent.generate_embedding", new_callable=AsyncMock):
        await process(
            message="Hola",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-greet-3",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )
        out = await process(
            message="si",
            tenant_id="t-1",
            customer_id="me",
            customer_phone="+584241234567",
            context=None,
            conversation_id="conv-greet-3",
            reminder_pending=False,
            config=_config(),
            settings=_settings(),
            http_client=client,
        )

    assert "Ventilador" in (out.get("reply") or ""), out
    assert client.deletes == 0
