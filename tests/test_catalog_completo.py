from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent import _PROMPT_RETAIL, _PROMPT_HYBRID, _build_system_prompt
from app.tools import TOOLS_SCHEMA, execute_tool, schemas_for_business_model


def _search_schema(tools=None):
    for group in tools or schemas_for_business_model("hybrid"):
        for fn in group["function_declarations"]:
            if fn["name"] == "search_catalog":
                return fn
    raise AssertionError("search_catalog no está en el schema")


def test_search_catalog_query_text_is_optional():
    """Causa raíz del bug: query_text era REQUERIDO y el LLM se veía obligado a
    inventar términos parciales ('aceite', 'productos') para listar el catálogo,
    devolviendo solo 2/5 productos. Ahora es opcional: sin query_text = catálogo
    completo."""
    fn = _search_schema()
    assert fn["parameters"]["required"] == []
    assert "query_text" in fn["parameters"]["properties"]


def test_search_catalog_schema_describes_full_catalog():
    fn = _search_schema()
    desc = fn["description"] + " " + fn["parameters"]["properties"]["query_text"]["description"]
    assert "TODOS los productos" in desc
    assert "OMITE query_text" in desc.lower() or "se omite o queda vacío" in desc


def test_retail_prompt_forbids_partial_queries():
    """El prompt se comprimió (refactor de ahorro de tokens): se verifica la
    REGLA, no el copy exacto."""
    prompt = _PROMPT_RETAIL("Vendedor", "amable")
    assert "TODOS los productos" in prompt
    assert "SIN query_text" in prompt


def test_hybrid_prompt_forbids_partial_queries():
    prompt = _PROMPT_HYBRID("Asistente", "amable")
    assert "SIN query_text" in prompt
    assert "TODOS los productos activos" in prompt
    assert "NUNCA inventes términos parciales" in prompt


def test_hybrid_routing_rule_forbids_partial_queries():
    prompt = _build_system_prompt(
        {"business_model": "hybrid", "agent_name": "Asistente", "tenant_timezone": "America/Caracas"},
        None,
    )
    assert "SIN query_text" in prompt
    assert "NUNCA inventes términos" in prompt


@pytest.mark.asyncio
async def test_search_catalog_empty_query_lists_all():
    """Sin query_text la tool NO envía 'q' → Laravel devuelve todos los activos."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"products": [
        {"id": "p-1", "name": "Aceite de Motor 15W40 (4L)", "price": 22.0},
        {"id": "p-2", "name": "Filtro de Aceite GM Original", "price": 8.5},
        {"id": "p-3", "name": "Balatas Traseras Corsa", "price": 28.0},
        {"id": "p-4", "name": "Bujías NGK estándar (juego 4)", "price": 12.0},
        {"id": "p-5", "name": "Pastillas de Freno Corsa 1.6", "price": 45.0},
    ]}
    mock_client.get = AsyncMock(return_value=resp)

    result = await execute_tool("search_catalog", {}, "taller_01", mock_client)

    assert result["error"] is None
    assert result["result"]["total"] == 5
    _, kwargs = mock_client.get.call_args
    assert "q" not in kwargs["params"]
    assert result["result"]["products"][0]["price"] == 22.0