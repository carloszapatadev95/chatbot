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
async def test_swagger_ui_accessible(client):
    """Verify Swagger UI is accessible."""
    resp = await client.get("/docs")
    assert resp.status_code == 200
