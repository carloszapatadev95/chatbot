"""Regresión 16-nov-2026: 'vacia el carrito' no vaciaba nada.

El trigger de checkout interpretaba la frase como un NOMBRE ("Vacia Carrito")
y arrancaba el pedido. Y aunque se vaciara en RAM, el `checkout_state` viejo
seguía persistiendo en Postgres porque el snapshot omitía el campo.
"""
from __future__ import annotations

from app.agent import _try_clear_cart
from app.tools import (
    add_to_cart_cache,
    clear_agent_caches,
    get_cart_cache,
    get_checkout_state,
    store_checkout_state,
)

CONV = "conv-clear-cart"


def _seed():
    clear_agent_caches(CONV)
    add_to_cart_cache(CONV, "t-1", {
        "product_id": "p-1", "product_name": "Plancha", "quantity": 2, "price": 17,
    })
    store_checkout_state(CONV, "t-1", {"name": "Vacia Carrito", "delivery": "PICKUP"})


def test_vacia_el_carrito():
    _seed()
    out = _try_clear_cart("vacia el carrito", CONV)
    assert out is not None
    assert "vacié tu carrito" in out["reply"]
    assert (get_cart_cache(CONV) or {}).get("items") == []
    assert get_checkout_state(CONV) is None


def test_limpia_el_carrito_tambien():
    _seed()
    out = _try_clear_cart("limpia el carrito por favor", CONV)
    assert out is not None
    assert (get_cart_cache(CONV) or {}).get("items") == []


def test_carrito_ya_vacio():
    clear_agent_caches(CONV)
    out = _try_clear_cart("vacia el carrito", CONV)
    assert out is not None
    assert "ya estaba vacío" in out["reply"]


def test_no_dispara_con_una_pregunta():
    _seed()
    assert _try_clear_cart("¿cómo vacío el carrito?", CONV) is None
    assert len((get_cart_cache(CONV) or {}).get("items") or []) == 1


def test_no_dispara_sin_mencionar_el_carrito():
    _seed()
    assert _try_clear_cart("quiero comprar una plancha", CONV) is None
    assert len((get_cart_cache(CONV) or {}).get("items") or []) == 1