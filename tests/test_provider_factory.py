"""Tests for the multi-provider LLM factory and crypto helpers."""

from __future__ import annotations

import json

import pytest

from app.providers import (
    AnthropicProvider,
    CohereProvider,
    GeminiProvider,
    NotImplementedProviderException,
    OllamaProvider,
    OpenAIProvider,
    provider_factory,
)
from app.providers.base import ProviderResponse


class TestProviderFactory:
    def test_factory_returns_correct_class_for_each_provider(self):
        for name, expected_cls in [
            ("gemini", GeminiProvider),
            ("anthropic", AnthropicProvider),
            ("openai", OpenAIProvider),
            ("cohere", CohereProvider),
            ("ollama", OllamaProvider),
        ]:
            p = provider_factory(name, api_key="x", model_name="m")
            assert isinstance(p, expected_cls)
            assert p.model_name == "m"

    def test_factory_uses_ollama_base_url(self):
        p = provider_factory("ollama", api_key=None, model_name="llama3", config={"base_url": "http://x:11434"})
        assert p.base_url == "http://x:11434"

    def test_factory_unknown_provider_raises(self):
        with pytest.raises(NotImplementedProviderException):
            provider_factory("foobar", api_key="x", model_name="m")

    def test_gemini_provider_name(self):
        p = provider_factory("gemini", "k", "gemini-2.0-flash-exp")
        assert p.name == "gemini"


class TestProviderResponse:
    def test_default_empty(self):
        r = ProviderResponse()
        assert r.text == ""
        assert r.tool_calls == []

    def test_to_dict_shape(self):
        r = ProviderResponse(text="hi", tool_calls=[{"name": "x", "arguments": {}}])
        d = r.to_dict()
        assert d["text"] == "hi"
        assert len(d["tool_calls"]) == 1


class TestLLMCrypto:
    """Validates that we can decrypt Laravel-encrypted values."""

    def test_decrypt_laravel_value_roundtrip(self, monkeypatch):
        """Roundtrip: encrypt with Laravel Crypt::encryptString-compatible code,
        then decrypt with our Python helper."""
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives import padding, hashes
        from cryptography.hazmat.primitives.hmac import HMAC

        key = b"0123456789abcdef0123456789abcdef"  # 32 bytes

        plaintext = "sk-test-XXXXXXXXXX"
        iv = b"\x00" * 16

        padder = padding.PKCS7(128).padder()
        padded = padder.update(plaintext.encode("utf-8")) + padder.finalize()

        cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
        encryptor = cipher.encryptor()
        ct = encryptor.update(padded) + encryptor.finalize()

        # Laravel HMAC is HMAC-SHA256 over iv||value using the key directly
        mac_key = key
        mac_obj = HMAC(mac_key, hashes.SHA256())
        mac_obj.update(iv + ct)
        mac = mac_obj.finalize()

        payload = {
            "iv": __import__("base64").b64encode(iv).decode(),
            "value": __import__("base64").b64encode(ct).decode(),
            "mac": __import__("base64").b64encode(mac).decode(),
            "tag": "LaravelEncryptedValue",
        }
        serialized = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ciphertext_b64 = __import__("base64").b64encode(serialized).decode()

        # Patch app_key env
        import base64 as _b64
        app_key = "base64:" + _b64.b64encode(key).decode()

        from app.llm_crypto import decrypt_laravel_value

        monkeypatch.setenv("LARAVEL_APP_KEY", app_key)
        result = decrypt_laravel_value(ciphertext_b64)
        assert result == plaintext

    def test_decrypt_returns_none_for_invalid_ciphertext(self):
        from app.llm_crypto import decrypt_laravel_value
        assert decrypt_laravel_value("not-encrypted") is None
        assert decrypt_laravel_value("") is None
        assert decrypt_laravel_value(None) is None
