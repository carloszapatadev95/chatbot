from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_openapi_schema_accessible(client):
    """Verify the OpenAPI schema is accessible and valid."""
    resp = await client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert "openapi" in schema
    assert "paths" in schema
    assert "/chat" in schema["paths"]
    assert "/embed" in schema["paths"]
    assert "/health" in schema["paths"]
    assert "/config/{tenant_id}" in schema["paths"]


@pytest.mark.asyncio
async def test_openapi_identity_is_agent_kit(client):
    """El servicio se publica oficialmente como "Agent Kit"."""
    resp = await client.get("/openapi.json")
    schema = resp.json()
    assert "Agent Kit" in schema["info"]["title"]

    root = await client.get("/")
    assert root.status_code == 200
    assert "Agent Kit" in root.json()["message"]


@pytest.mark.asyncio
async def test_openapi_exposes_admin_llm_registry(client):
    """El registro de proveedores/models vive en el propio agente (Fase 4b)."""
    resp = await client.get("/openapi.json")
    paths = resp.json()["paths"]
    for path in ("/admin/llm/providers", "/admin/llm/models"):
        assert path in paths
    assert "post" in paths["/admin/llm/providers"]
    assert "put" in paths["/admin/llm/providers/{provider_id}"]


@pytest.mark.asyncio
async def test_swagger_ui_accessible(client):
    """Verify Swagger UI is accessible."""
    resp = await client.get("/docs")
    assert resp.status_code == 200
