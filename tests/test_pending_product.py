from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import (
    _confirm_pending_product,
    _extract_pending_product,
    _PENDING_CONFIRM_RE,
    _pick_best_catalog_match,
    _try_pending_product_flow,
)
from app.tools import (
    clear_pending_product,
    get_cart_cache,
    get_pending_product,
    store_catalog_products,
    store_pending_product,
)

_CATALOG = [
    {"id": "p-vent", "name": "Ventilador de Pie", "price": 60.0, "currency": "USD", "stock": 10},
    {"id": "p-colch", "name": "Colchón Matrimonial", "price": 120.0, "currency": "USD", "stock": 4},
    {"id": "p-filtro", "name": "Filtro GM", "price": 8.5, "currency": "USD", "stock": 3},
    {"id": "p-aceite", "name": "Aceite de Motor 15W40 (4L)", "price": 22.0, "currency": "USD", "stock": 2},
    {"id": "p-bujias", "name": "Bujías NGK", "price": 12.0, "currency": "USD", "stock": 0},
]

_VITRINA_VENT = '¡Hola! Me interesa el producto "Ventilador" (60.00 USD). ¿Está disponible?'


@pytest.fixture(autouse=True)
def _clean_caches():
    from app.tools import _CART_CACHE, _PENDING_PRODUCT_CACHE

    _CART_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()
    yield
    _CART_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()


def _client() -> AsyncMock:
    return AsyncMock(spec=httpx.AsyncClient)


def _search_ok(client: AsyncMock, products: list[dict], status: int = 200) -> None:
    resp = MagicMock()
    resp.status_code = status
    resp.json = MagicMock(return_value={"products": products, "total": len(products)})
    client.get = AsyncMock(return_value=resp)


# ---------------------------------------------------------------------------
# Extracción del producto desde el mensaje de la vitrina/chat
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("message,expected", [
    # Formato exacto de la vitrina pública (clic en el producto).
    ('¡Hola! Me interesa el producto "Ventilador" (60.00 USD). ¿Está disponible?', ("Ventilador", 60.0)),
    ('Me interesa el producto "Ventilador". ¿Está disponible?', ("Ventilador", None)),
    ('me interesa el producto "Colchón Matrimonial" (120.00 USD)', ("Colchón Matrimonial", 120.0)),
    # Interés por un producto concreto en chat libre.
    ("me interesa el filtro GM", ("filtro GM", None)),
    ("¿está disponible el ventilador?", ("ventilador", None)),
    ("están disponibles los colchones matrimoniales?", None),
    ("quería saber si tienes bujías NGK", None),
    ("¿cuánto cuesta el aceite?", ("aceite", None)),
    # No-producto: no secuestra citas, negaciones, trámites ni multiproducto.
    ("quiero agendar una cita", None),
    ("quiero cancelar mi pedido ORD-0001", None),
    ("no quiero nada", None),
    ("sí", None),
    ("no", None),
    ("quiero ver mis citas", None),
    ("ambos, el 1 y el 2", None),
    ("quiero el 1 y el 2", None),
    ("", None),
    (None, None),
])
def test_extract_pending_product(message, expected):
    assert _extract_pending_product(message) == expected


# ---------------------------------------------------------------------------
# Regex de confirmación corta
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("message", [
    "si", "sí", "SI", "SÍ", "si, dale", "sí claro", "si por favor", "dale", "dalo",
    "ok", "okey", "claro", "claro, que sí", "adelante", "de acuerdo",
    "perfecto", "agrégalo", "cóbralo", "cóbramelo", "me lo llevo", "lo quiero",
    "sí lo quiero", "por supuesto", "vamos", "vámonos",
])
def test_pending_confirm_re_matches(message):
    assert _PENDING_CONFIRM_RE.fullmatch(message)


@pytest.mark.parametrize("message", [
    "no", "no quiero", "listo", "confirmar", "si, un ventilador y un colchón",
    "quiero el 1 y el 2", "no, gracias",
])
def test_pending_confirm_re_rejects(message):
    assert not _PENDING_CONFIRM_RE.fullmatch(message)


# ---------------------------------------------------------------------------
# Match contra el catálogo real
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,expected_id,expected_name", [
    ("Ventilador", "p-vent", "Ventilador de Pie"),
    ("ventilador", "p-vent", "Ventilador de Pie"),
    ("Colchón Matrimonial", "p-colch", "Colchón Matrimonial"),
    ("colchón", "p-colch", "Colchón Matrimonial"),
    ("filtro GM", "p-filtro", "Filtro GM"),
])
def test_pick_best_catalog_match_exact(name, expected_id, expected_name):
    p = _pick_best_catalog_match(name, _CATALOG)
    assert p is not None
    assert p["id"] == expected_id
    assert p["name"] == expected_name


@pytest.mark.parametrize("name", [
    "chapista", "algo que no existe", "ventilador y colchón", "",
])
def test_pick_best_catalog_match_no_or_ambiguous(name):
    assert _pick_best_catalog_match(name, _CATALOG) is None


def test_pick_best_catalog_match_ambiguous_ventiladores():
    catalog = [
        {"id": "a", "name": "Ventilador de Pie", "price": 60.0},
        {"id": "b", "name": "Ventilador de Mesa", "price": 40.0},
    ]
    # "ventilador" matchea ambos por substring -> ambiguo -> None (el LLM aclara).
    assert _pick_best_catalog_match("ventilador", catalog) is None
    # Nombre exacto desambigua.
    assert _pick_best_catalog_match("Ventilador de Mesa", catalog)["id"] == "b"


# ---------------------------------------------------------------------------
# Flujo completo: captura -> confirmación -> carrito (sin re-listar catálogo)
# ---------------------------------------------------------------------------
def test_pending_flow_captures_vitrina_product_and_confirms():
    conv = "conv-vitrina"
    # La vitrina es el primer contacto: NO hay catálogo cacheado. El agente debe
    # resolver el producto REAL vía search_catalog (como haría el LLM).
    client = _client()
    _search_ok(client, _CATALOG)

    # Paso 1: clic en la vitrina -> captura determinista + pregunta "¿lo agrego?".
    first = asyncio.run(_try_pending_product_flow(
        _VITRINA_VENT, "t-1", conv, client,
    ))
    assert first is not None
    assert first["tool_calls"] == []
    assert "Ventilador de Pie" in first["reply"]
    assert "¿Deseas que lo agregue a tu carrito?" in first["reply"]
    pending = get_pending_product(conv)
    assert pending is not None
    assert pending["id"] == "p-vent"
    assert pending["price"] == 60.0

    # Paso 2: "sí" -> add_to_cart DIRECTO con el producto real, resumen de carrito.
    second = asyncio.run(_try_pending_product_flow(
        "sí", "t-1", conv, _client(),
    ))
    assert second is not None
    assert second["tool_calls"][0]["tool"] == "add_to_cart"
    args = second["tool_calls"][0]["arguments"]
    assert args["product_id"] == "p-vent"
    assert args["price"] == 60.0
    assert "Ventilador de Pie × 1 — $60.00" in second["reply"]
    assert "Total: $60.00." in second["reply"]
    cart = get_cart_cache(conv)
    assert cart["items"][0]["product_id"] == "p-vent"
    # El pending se limpia tras la confirmación.
    assert get_pending_product(conv) is None


def test_pending_flow_resolves_from_cached_catalog_without_search():
    conv = "conv-cached"
    store_catalog_products(conv, "t-1", _CATALOG)

    first = asyncio.run(_try_pending_product_flow(
        "me interesa el colchón", "t-1", conv, _client(),
    ))
    assert first is not None
    assert "Colchón Matrimonial" in first["reply"]
    assert get_pending_product(conv)["id"] == "p-colch"

    second = asyncio.run(_try_pending_product_flow(
        "dale", "t-1", conv, _client(),
    ))
    assert second is not None
    assert second["tool_calls"][0]["arguments"]["product_id"] == "p-colch"


def test_pending_flow_buy_verb_adds_directly_without_asking():
    conv = "conv-buy"
    # Sin catálogo cacheado (el shortcut de selección no aplica): "quiero el
    # ventilador" debe resolver por search_catalog y agregar DIRECTO (sin la
    # pregunta "¿lo agrego?"), que es lo que el shortcut no cubre.
    client = _client()
    _search_ok(client, _CATALOG)

    result = asyncio.run(_try_pending_product_flow(
        "quiero el ventilador", "t-1", conv, client,
    ))
    assert result is not None
    assert result["tool_calls"][0]["tool"] == "add_to_cart"
    assert result["tool_calls"][0]["arguments"]["product_id"] == "p-vent"
    assert "Ventilador de Pie × 1 — $60.00" in result["reply"]
    cart = get_cart_cache(conv)
    assert cart["items"][0]["product_id"] == "p-vent"
    assert get_pending_product(conv) is None


def test_pending_flow_dame_verb_adds_directly():
    conv = "conv-dame"
    client = _client()
    _search_ok(client, _CATALOG)
    result = asyncio.run(_try_pending_product_flow(
        "dame un colchón", "t-1", conv, client,
    ))
    assert result is not None
    assert result["tool_calls"][0]["arguments"]["product_id"] == "p-colch"


def test_pending_flow_vitrina_question_still_asks_first():
    conv = "conv-q"
    store_catalog_products(conv, "t-1", _CATALOG)
    # La vitrina termina en "¿Está disponible?" → pregunta, NO compra directa.
    result = asyncio.run(_try_pending_product_flow(
        _VITRINA_VENT, "t-1", conv, _client(),
    ))
    assert result is not None
    assert result["tool_calls"] == []
    assert "¿Deseas que lo agregue a tu carrito?" in result["reply"]
    assert get_pending_product(conv)["id"] == "p-vent"

    confirm = asyncio.run(_try_pending_product_flow(
        "sí", "t-1", conv, _client(),
    ))
    assert confirm["tool_calls"][0]["arguments"]["product_id"] == "p-vent"


def test_pending_flow_cached_catalog_buy_verb_delegates_to_selection_shortcut():
    conv = "conv-delegate"
    store_catalog_products(conv, "t-1", _CATALOG)
    # Con catálogo cacheado y orden de compra, el pending flow cede al shortcut
    # de selección (que corre después) → devuelve None para no duplicar.
    result = asyncio.run(_try_pending_product_flow(
        "quiero el ventilador", "t-1", conv, _client(),
    ))
    assert result is None
    assert get_pending_product(conv) is None


def test_pending_flow_negation_clears_pending_without_action():
    conv = "conv-neg"
    store_pending_product(conv, "t-1", {"id": "p-vent", "name": "Ventilador de Pie", "price": 60.0})

    result = asyncio.run(_try_pending_product_flow(
        "no gracias", "t-1", conv, _client(),
    ))
    assert result is None
    assert get_pending_product(conv) is None
    assert get_cart_cache(conv) is None


def test_pending_flow_confirmation_without_pending_returns_none():
    conv = "conv-sinembedido"
    result = asyncio.run(_try_pending_product_flow(
        "sí", "t-1", conv, _client(),
    ))
    assert result is None


def test_pending_flow_no_catalog_search_hit_returns_none():
    conv = "conv-nohit"
    client = _client()
    _search_ok(client, [], status=200)

    result = asyncio.run(_try_pending_product_flow(
        'Me interesa el producto "Turbo 5000" (999.00 USD). ¿Está disponible?',
        "t-1", conv, client,
    ))
    assert result is None
    assert get_pending_product(conv) is None


def test_pending_flow_search_unreachable_returns_none():
    conv = "conv-unreach"
    client = _client()
    client.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    result = asyncio.run(_try_pending_product_flow(
        "me interesa el filtro GM", "t-1", conv, client,
    ))
    assert result is None


def test_pending_flow_out_of_stock_replies_without_pending():
    conv = "conv-stock"
    store_catalog_products(conv, "t-1", _CATALOG)

    result = asyncio.run(_try_pending_product_flow(
        "me interesa las bujías NGK", "t-1", conv, _client(),
    ))
    assert result is not None
    assert result["tool_calls"] == []
    assert "stock" in result["reply"].lower()
    assert get_pending_product(conv) is None


def test_pending_flow_never_hijacks_explicit_option_selection():
    conv = "conv-opt"
    store_catalog_products(conv, "t-1", _CATALOG)
    # Selección por índice/ambos → la resuelve el shortcut de selección, no este.
    assert asyncio.run(_try_pending_product_flow(
        "quiero el 1 y el 2", "t-1", conv, _client(),
    )) is None
    assert asyncio.run(_try_pending_product_flow(
        "ambos", "t-1", conv, _client(),
    )) is None
    assert get_pending_product(conv) is None


def test_pending_flow_booking_request_never_captures():
    conv = "conv-book"
    store_catalog_products(conv, "t-1", _CATALOG)
    # Extracción devuelve None para intención de agenda; el flujo no captura.
    assert _extract_pending_product("quiero agendar una cita") is None
    assert get_pending_product(conv) is None


def test_confirm_pending_product_builds_cart_and_reply():
    conv = "conv-direct"
    store_catalog_products(conv, "t-1", _CATALOG)
    result = asyncio.run(_confirm_pending_product(
        {"id": "p-filtro", "name": "Filtro GM", "price": 8.5},
        "t-1", conv, _client(),
    ))
    assert result is not None
    assert result["tool_calls"][0]["arguments"]["product_id"] == "p-filtro"
    assert "Filtro GM × 1 — $8.50" in result["reply"]
    assert "Total: $8.50." in result["reply"]


def test_confirm_pending_product_malformed_returns_none_and_clears():
    conv = "conv-malformed"
    result = asyncio.run(_confirm_pending_product(
        {"id": "", "name": "Sin id", "price": 0.0},
        "t-1", conv, _client(),
    ))
    assert result is None
    assert get_pending_product(conv) is None


def test_pending_flow_two_products_merges_in_cart():
    conv = "conv-merge"
    store_catalog_products(conv, "t-1", _CATALOG)

    # Primero el ventilador.
    asyncio.run(_try_pending_product_flow(_VITRINA_VENT, "t-1", conv, _client()))
    asyncio.run(_try_pending_product_flow("sí", "t-1", conv, _client()))

    # Luego el colchón.
    asyncio.run(_try_pending_product_flow(
        "me interesa el colchón", "t-1", conv, _client(),
    ))
    asyncio.run(_try_pending_product_flow("dale", "t-1", conv, _client()))

    cart = get_cart_cache(conv)
    assert [i["product_id"] for i in cart["items"]] == ["p-vent", "p-colch"]
    assert cart["items"][0]["quantity"] == 1
    assert cart["items"][1]["quantity"] == 1