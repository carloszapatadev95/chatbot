"""Fase 4b — cifrado y resolución de API keys en el repositorio PROPIO."""

from __future__ import annotations

import base64

import pytest

from app.config import Settings
from app.provider_keys import (
    AGENT_CIPHER_PREFIX,
    encrypt_secret,
    decrypt_secret,
    mask_secret,
)


def _settings(key: str | None = None) -> Settings:
    if key is None:
        key = base64.urlsafe_b64encode(b"k" * 32).decode()
    return Settings(
        agent_api_token="test-token",
        db_dsn="postgresql://agentkit:agentkit@localhost:5432/agentkit",
        tool_base_url="http://localhost:8080/api/v1",
        agent_encryption_key=key,
    )


def test_roundtrip_with_agent_key():
    s = _settings()
    encrypted = encrypt_secret("sk-mi-secreto-1234", s)

    assert encrypted.startswith(AGENT_CIPHER_PREFIX)
    # El secreto jamás queda en claro en reposo.
    assert "sk-mi-secreto-1234" not in encrypted
    assert decrypt_secret(encrypted, s) == "sk-mi-secreto-1234"


def test_decrypt_fails_loud_without_key_material():
    encrypted = encrypt_secret("sk-secreto", _settings())
    orphan = _settings(key="")

    # Sin AGENT_ENCRYPTION_KEY no se puede descifrar → None (fail-open, nunca
    # lanza una excepción que rompa un turno).
    assert decrypt_secret(encrypted, orphan) is None


def test_decrypt_wrong_key_returns_none():
    encrypted = encrypt_secret("sk-secreto", _settings(base64.urlsafe_b64encode(b"a" * 32).decode()))
    other = _settings(base64.urlsafe_b64encode(b"b" * 32).decode())

    assert decrypt_secret(encrypted, other) is None


def test_legacy_laravel_value_passthrough():
    """Valores legados (cifrados por el anfitrión o en claro) se aceptan."""
    s = _settings()
    assert decrypt_secret("plain-key-for-tests", s) == "plain-key-for-tests"
    assert decrypt_secret("", s) is None
    assert decrypt_secret(None, s) is None


def test_mask_never_exposes_full_secret():
    assert mask_secret(None) == ""
    assert mask_secret("abc") == "••••"
    masked = mask_secret("sk-abcdefgh1234")
    assert masked.endswith("1234")
    assert "sk-abcdefgh1234" not in masked


def test_encrypt_requires_configured_key():
    s = _settings(key="")
    with pytest.raises(RuntimeError):
        encrypt_secret("sk-secreto", s)
