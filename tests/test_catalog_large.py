from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agent import (
    _PROMPT_RETAIL,
    _PROMPT_HYBRID,
    _build_system_prompt,
    _catalog_large,
    _is_broad_catalog_query,
    _try_big_catalog_redirect,
)
from app.tools import (
    clear_agent_caches,
    get_catalog_products,
    get_cart_cache,
    store_catalog_products,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_caches():
    """Limpia caches de carrito/catálogo entre tests para evitar cross-talk."""
    from app.tools import _CART_CACHE, _SLOT_CACHE, _PENDING_PRODUCT_CACHE
    _CART_CACHE.clear()
    _SLOT_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()
    yield
    _CART_CACHE.clear()
    _SLOT_CACHE.clear()
    _PENDING_PRODUCT_CACHE.clear()


def _large_config(url: str = "https://turnia.test/t/repuestos-el-turbo") -> dict:
    """Config simulando un tenant con catálogo grande (>50 productos)."""
    return {
        "business_model": "retail",
        "active_products_count": 65,
        "catalog_large_threshold": 50,
        "catalog_landing_url": url,
        "tenant_timezone": "America/Caracas",
        "agent_name": "Vendedor",
        "tone": "amable",
    }


# ---------------------------------------------------------------------------
# _is_broad_catalog_query — consultas genéricas del catálogo
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message", [
    "qué venden",
    "qué vende",
    "qué vendes",
    "qué productos tienen",
    "qué productos tienes",
    "qué productos hay",
    "qué productos hay para la venta",
    "qué tienes para ofrecer",
    "qué tiene la tienda",
    "catálogo",
    "catálogo completo",
    "todos los productos",
    "qué venden?",
    "muéstrame el catálogo",
    "quiero ver el catálogo",
    "quiero ver el catálogo completo",
    "dame el catálogo",
])
def test_is_broad_catalog_query_true(message):
    """Consultas que piden TODO el catálogo de forma genérica → True."""
    assert _is_broad_catalog_query(message) is True


@pytest.mark.parametrize("message", [
    "qué venden de aceite",
    "qué productos tienen de frenos",
    "me interesa el ventilador",
    "quiero un colchón",
    "cuánto cuesta el aceite",
    "hola",
    "quiero agendar una cita",
    None,
    "",
    " ",
    "3 de la opción 1",
    "buscar pastillas de freno",
])
def test_is_broad_catalog_query_false(message):
    """Consultas con producto/categoría específico o vacías → False."""
    assert _is_broad_catalog_query(message) is False


# ---------------------------------------------------------------------------
# _catalog_large — umbral de catálogo grande
# ---------------------------------------------------------------------------

def test_catalog_large_above_threshold():
    assert _catalog_large({"active_products_count": 51, "catalog_large_threshold": 50}) is True


def test_catalog_large_at_threshold():
    assert _catalog_large({"active_products_count": 50, "catalog_large_threshold": 50}) is False


def test_catalog_large_below_threshold():
    assert _catalog_large({"active_products_count": 5, "catalog_large_threshold": 50}) is False


def test_catalog_large_no_count():
    assert _catalog_large({"catalog_large_threshold": 50}) is False


def test_catalog_large_default_threshold():
    assert _catalog_large({"active_products_count": 60}) is True


# ---------------------------------------------------------------------------
# _try_big_catalog_redirect — interceptor determinista
# ---------------------------------------------------------------------------

def test_big_catalog_retail_broad_query_redirects():
    """Catálogo grande + consulta genérica retail → respuesta con URL."""
    config = _large_config()
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="retail",
        config=config,
    ))
    assert result is not None
    assert "turnia.test/t/repuestos-el-turbo" in result["reply"]
    assert result["tool_calls"] == []


def test_big_catalog_hybrid_broad_query_redirects():
    """Híbrido + catálogo grande + consulta genérica → respuesta con URL."""
    config = _large_config("https://turnia.test/t/taller-mecanico-rapido")
    config["business_model"] = "hybrid"
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué productos tienen",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="hybrid",
        config=config,
    ))
    assert result is not None
    assert "turnia.test/t/taller-mecanico-rapido" in result["reply"]


def test_big_catalog_below_threshold_returns_none():
    """Catálogo pequeño → None (no deriva, pasa al LLM/search_catalog)."""
    config = {
        "business_model": "retail",
        "active_products_count": 5,
        "catalog_large_threshold": 50,
        "catalog_landing_url": "https://turnia.test/t/tienda",
    }
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="retail",
        config=config,
    ))
    assert result is None


def test_big_catalog_services_model_returns_none():
    """Services (no tiene catálogo de venta) → None."""
    config = _large_config()
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="services",
        config=config,
    ))
    assert result is None


def test_big_catalog_specific_query_returns_none():
    """Consulta específica con producto/categoría → None (Nivel B)."""
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden de aceite",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="retail",
        config=_large_config(),
    ))
    assert result is None


def test_big_catalog_booking_request_returns_none():
    """Booking request → None (no interrumpir flujo de cita)."""
    result = asyncio.run(_try_big_catalog_redirect(
        message="quiero agendar una cita",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="hybrid",
        config=_large_config(),
    ))
    assert result is None


def test_big_catalog_reminder_pending_returns_none():
    """Reminder pendiente → None."""
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="retail",
        config=_large_config(),
        reminder_pending=True,
    ))
    assert result is None


def test_big_catalog_active_catalog_cache_returns_none():
    """Cache de catálogo activo (venta en curso) → None (no sacar del flujo)."""
    conv = "conv-active"
    store_catalog_products(conv, "t-1", [{"id": "p-1", "name": "Aceite", "price": 22.0}])
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id=conv,
        business_model="retail",
        config=_large_config(),
    ))
    assert result is None


def test_big_catalog_active_cart_returns_none():
    """Carrito con ítems → None (no interrumpir la venta en curso)."""
    conv = "conv-cart"
    from app.tools import _CART_CACHE, _now_ts
    _CART_CACHE[conv] = {
        "items": [{"product_id": "p-1", "quantity": 1, "price": 22.0}],
        "products": [],
        "tenant_id": "t-1",
        "ts": _now_ts(),
    }
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id=conv,
        business_model="retail",
        config=_large_config(),
    ))
    assert result is None


def test_big_catalog_no_landing_url_returns_none():
    """Sin URL de landing configurada → None (slug ausente en BD)."""
    config = _large_config()
    config["catalog_landing_url"] = None
    result = asyncio.run(_try_big_catalog_redirect(
        message="qué venden",
        tenant_id="t-1",
        conversation_id="conv-1",
        business_model="retail",
        config=config,
    ))
    assert result is None


# ---------------------------------------------------------------------------
# Prompt Nivel A/B — sección condicional
# ---------------------------------------------------------------------------

def test_retail_prompt_no_large_catalog():
    """Sin landing_url → prompt no contiene sección Nivel A/B."""
    prompt = _PROMPT_RETAIL("Vendedor", "amable")
    assert "CATÁLOGO GRANDE" not in prompt
    # Los strings existentes NO se rompen
    assert "TODOS los productos" in prompt
    assert "SIN query_text" in prompt


def test_retail_prompt_with_large_catalog():
    """Con landing_url → sección Nivel A/B aparece con la URL.

    La sección se extrajo a `_catalog_large_section(bm, url)` (cola volátil del
    prompt) y `_PROMPT_RETAIL(name, tone)` ya no recibe la URL.
    """
    from app.agent import _catalog_large_section

    section = _catalog_large_section("retail", "https://turnia.test/t/tienda")
    assert "CATÁLOGO GRANDE" in section
    assert "NIVEL A" in section
    assert "NIVEL B" in section
    assert "turnia.test/t/tienda" in section


def test_hybrid_prompt_no_large_catalog():
    """Sin landing_url → prompt híbrido no contiene Nivel A/B."""
    prompt = _PROMPT_HYBRID("Asistente", "amable")
    assert "CATÁLOGO GRANDE" not in prompt
    # Strings existentes intactos
    assert "SIN query_text" in prompt
    assert "TODOS los productos activos" in prompt


def test_hybrid_prompt_with_large_catalog():
    """Con landing_url → sección Nivel A/B en prompt híbrido."""
    prompt = _PROMPT_HYBRID("Asistente", "amable", "https://turnia.test/t/taller")
    assert "CATÁLOGO GRANDE" in prompt
    assert "NIVEL A" in prompt
    assert "turnia.test/t/taller" in prompt


def test_build_system_prompt_large_catalog_retail():
    """_build_system_prompt agrega Nivel A/B cuando active_products_count > threshold."""
    config = _large_config()
    config["business_model"] = "retail"
    prompt = _build_system_prompt(config)
    assert "CATÁLOGO GRANDE" in prompt
    assert "turnia.test/t/repuestos-el-turbo" in prompt


def test_build_system_prompt_large_catalog_hybrid():
    """_build_system_prompt agrega Nivel A/B para hybrid con catálogo grande."""
    config = _large_config("https://turnia.test/t/taller-mecanico-rapido")
    config["business_model"] = "hybrid"
    prompt = _build_system_prompt(config)
    assert "CATÁLOGO GRANDE" in prompt
    assert "turnia.test/t/taller-mecanico-rapido" in prompt


def test_build_system_prompt_small_catalog_no_section():
    """Catálogo pequeño → sin sección Nivel A/B."""
    config = {
        "business_model": "retail",
        "active_products_count": 5,
        "catalog_large_threshold": 50,
        "catalog_landing_url": "https://turnia.test/t/tienda",
        "agent_name": "Vendedor",
        "tone": "amable",
    }
    prompt = _build_system_prompt(config)
    assert "CATÁLOGO GRANDE" not in prompt


def test_build_system_prompt_no_count_no_section():
    """Sin active_products_count (config vieja) → sin sección Nivel A/B."""
    config = {
        "business_model": "retail",
        "catalog_landing_url": "https://turnia.test/t/tienda",
        "agent_name": "Vendedor",
        "tone": "amable",
    }
    prompt = _build_system_prompt(config)
    assert "CATÁLOGO GRANDE" not in prompt


def test_build_system_prompt_services_no_section():
    """Services (no tiene catálogo de venta) → sin Nivel A/B."""
    config = {
        "business_model": "services",
        "active_products_count": 100,
        "catalog_large_threshold": 50,
        "catalog_landing_url": "https://turnia.test/t/clinica",
        "agent_name": "Asistente",
        "tone": "amable",
    }
    prompt = _build_system_prompt(config)
    assert "CATÁLOGO GRANDE" not in prompt
