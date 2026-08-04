from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_root(client):
    resp = await client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "docs" in data


@pytest.mark.asyncio
async def test_health_returns_structure(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "components" in data
    assert data["status"] in ("ok", "degraded", "down")
    assert "postgres" in data["components"]
    assert "pgvector" in data["components"]
    assert "gemini" in data["components"]
    assert "agent_token" in data["components"]


@pytest.mark.asyncio
async def test_health_unauthenticated(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
