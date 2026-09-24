from __future__ import annotations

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
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        laravel_api_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )

    import app.deps as deps_mod
    original = deps_mod._settings
    deps_mod._settings = test_settings
    yield
    deps_mod._settings = original
