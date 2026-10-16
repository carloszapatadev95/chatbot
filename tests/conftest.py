from __future__ import annotations

import base64

import pytest
from unittest.mock import patch, MagicMock
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
def auth_headers():
    return {"Authorization": "Bearer test-token-abc123"}


@pytest.fixture
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://testserver")


@pytest.fixture(autouse=True)
def _override_settings():
    """Override settings for all tests."""
    from app.config import Settings

    test_settings = Settings(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://agentkit:agentkit@localhost:5432/agentkit_test",
        tool_base_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
        # Clave de cifrado en reposo (Fase 4b) para poder persistir API keys
        # de proveedor en los tests.
        agent_encryption_key=base64.urlsafe_b64encode(b"t" * 32).decode(),
    )

    import app.deps as deps_mod
    original = deps_mod._settings
    deps_mod._settings = test_settings
    yield
    deps_mod._settings = original
