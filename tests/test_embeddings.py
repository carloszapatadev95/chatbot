"""Tests del refactor de embeddings REST puro (23-sep-2026).

Cubren:
  - _fit_dim: nunca rompe VECTOR(768) (pad/trunc).
  - _resolve_model: mapea modelos legacy text-embedding-0xx retirados al vigente.
  - generate_embedding vía REST (MockTransport): payload/headers correctos,
    extracción de valores, interfaz intacta (firma positional histórica).
  - Fallback idempotente: si el provider configurado falla, cae a Gemini REST.
  - Provider no soportado → fallback Gemini.
"""

from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.embeddings import (
    EXPECTED_DIM,
    _fit_dim,
    _resolve_model,
    generate_embedding,
)


def _settings(**kwargs) -> Settings:
    base = dict(
        gemini_api_key="test-key",
        agent_api_token="test-token-abc123",
        db_dsn="postgresql://chatbot:secret@localhost:5432/chatbot_test",
        laravel_api_url="http://localhost:8080/api/v1",
        gemini_model="gemini-2.0-flash-exp",
        gemini_embedding_model="gemini-embedding-2",
    )
    base.update(kwargs)
    return Settings(**base)


# ---------------------------------------------------------------------------
# _fit_dim — guarda de dimensión VECTOR(768)
# ---------------------------------------------------------------------------

class TestFitDim:
    def test_768_se_pasa_igual(self):
        values = [0.0] * 768
        assert _fit_dim(values) == values

    def test_mas_de_768_trunca(self):
        out = _fit_dim([0.1] * 900)
        assert len(out) == EXPECTED_DIM

    def test_menos_de_768_hace_padding(self):
        out = _fit_dim([0.2] * 4)
        assert len(out) == EXPECTED_DIM
        assert out[:4] == [0.2] * 4
        assert out[4:] == [0.0] * (EXPECTED_DIM - 4)

    def test_tamaño_cero_rellena(self):
        assert _fit_dim([]) == [0.0] * EXPECTED_DIM


# ---------------------------------------------------------------------------
# _resolve_model — legacy mapping
# ---------------------------------------------------------------------------

class TestResolveModel:
    def test_legacy_text_embedding_004_se_mapea_a_vigente(self):
        assert _resolve_model("text-embedding-004", _settings()) == "gemini-embedding-2"

    def test_legacy_text_embedding_005_se_mapea(self):
        assert _resolve_model("text-embedding-005", _settings()) == "gemini-embedding-2"

    def test_modelo_vigente_se_respeta(self):
        assert _resolve_model("gemini-embedding-2", _settings()) == "gemini-embedding-2"

    def test_modelo_custom_se_respeta(self):
        assert _resolve_model("nomic-embed-text", _settings()) == "nomic-embed-text"

    def test_none_usa_default_de_settings(self):
        assert _resolve_model(None, _settings()) == "gemini-embedding-2"

    def test_vacio_usa_default(self):
        assert _resolve_model("  ", _settings()) == "gemini-embedding-2"


# ---------------------------------------------------------------------------
# generate_embedding vía REST (MockTransport)
# ---------------------------------------------------------------------------

def _make_transport(handler):
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


@pytest.mark.asyncio
class TestGenerateEmbeddingRest:
    async def test_gemini_estado_200_devuelve_values_de_igual_dim(self):
        async def handler(request):
            assert request.url.host == "generativelanguage.googleapis.com"
            assert str(request.url).endswith(":embedContent")
            assert request.headers["x-goog-api-key"] == "test-key"
            body = request.read().decode()
            assert '"model"' in body and "hola" in body
            # El cliente pide la dimensión exacta al modelo (3072 default en
            # gemini-embedding-2): la reducción la hace la API, no un truncado
            # local que degradaría la similitud RAG del HNSW 768.
            assert '"outputDimensionality":768' in body.replace(" ", "")
            return httpx.Response(200, json={"embedding": {"values": [0.1] * 768}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding("hola", _settings(), http_client=client)
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM
        assert out[:3] == [0.1, 0.1, 0.1]

    async def test_gemini_rechaza_output_dimensionality_y_reenvia_plano(self):
        """Modelo sin soporte de outputDimensionality (400) → retry plano OK."""
        calls = []

        async def handler(request):
            body = request.read().decode()
            calls.append(body)
            if "outputDimensionality" in body:
                return httpx.Response(400, json={"error": "unsupported param"})
            return httpx.Response(200, json={"embedding": {"values": [0.2] * 768}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding("hola", _settings(), http_client=client)
        finally:
            await client.aclose()
        assert len(calls) == 2, "400 → reenvío plano"
        assert "outputDimensionality" not in calls[1]
        assert len(out) == EXPECTED_DIM

    async def test_respuesta_3072_trunca_a_768_sin_romper(self):
        """Si el proveedor ignora outputDimensionality y devuelve 3072, _fit_dim resuelve."""
        async def handler(request):
            return httpx.Response(200, json={"embedding": {"values": [0.4] * 3072}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding("hola", _settings(), http_client=client)
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM
        assert out[0] == 0.4

    async def test_gemini_sin_valores_lanza(self):
        async def handler(request):
            return httpx.Response(200, json={})

        client = _make_transport(handler)
        try:
            with pytest.raises(Exception):
                await generate_embedding("hola", _settings(), http_client=client)
        finally:
            await client.aclose()

    async def test_firma_histórica_positional_sigue_funcionando(self):
        """Interfaz intacta: (text, settings, task_type) sin kwargs nuevos."""
        async def handler(request):
            return httpx.Response(200, json={"embedding": {"values": [0.5] * 768}})

        client = _make_transport(handler)
        try:
            # Llamada exactamente como la hacían main.py/agent.py antes del refactor.
            out = await generate_embedding(
                "mensaje", _settings(), "RETRIEVAL_QUERY", http_client=client
            )
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM
        assert out[0] == 0.5

    async def test_embedding_model_dinamico_del_tenant_se_usa_en_payload(self):
        """El modelo de ai_agent_configs se respeta en el request REST."""
        async def handler(request):
            body = request.read().decode()
            assert '"gemini-embedding-2"' in body or "gemini-embedding-2" in body
            return httpx.Response(200, json={"embedding": {"values": [0.3] * 768}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding(
                "hola",
                _settings(),
                embedding_model="gemini-embedding-2",
                http_client=client,
            )
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM

    async def test_embedding_model_legacy_del_tenant_se_mapea_y_no_revienta(self):
        """ai_agent_configs.embedding_model='text-embedding-004' (roto) → vigente."""
        async def handler(request):
            body = request.read().decode()
            assert "gemini-embedding-2" in body
            assert "text-embedding-004" not in body
            return httpx.Response(200, json={"embedding": {"values": [0.11] * 768}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding(
                "hola",
                _settings(),
                embedding_model="text-embedding-004",
                http_client=client,
            )
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM


@pytest.mark.asyncio
class TestFallback:
    async def test_provider_no_soportado_cae_a_gemini(self):
        call_log = []

        async def handler(request):
            assert "generativelanguage.googleapis.com" in str(request.url)
            call_log.append(str(request.url))
            return httpx.Response(200, json={"embedding": {"values": [0.25] * 768}})

        client = _make_transport(handler)
        try:
            out = await generate_embedding(
                "hola", _settings(), provider_name="klingon", http_client=client
            )
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM
        assert call_log, "el fallback debe haber hecho al menos una llamada"

    async def test_provider_que_falla_cae_a_fallback_idempotente_gemini(self):
        """Si el provider configurado (no-gemini) falla, se reintenta con Gemini."""
        gemini_called = []

        async def handler(request):
            if "generativelanguage.googleapis.com" in str(request.url):
                gemini_called.append(str(request.url))
                return httpx.Response(200, json={"embedding": {"values": [0.7] * 768}})
            return httpx.Response(500, json={"error": "boom"})

        client = _make_transport(handler)
        try:
            out = await generate_embedding(
                "hola",
                _settings(),
                provider_name="openai",
                api_key="openai-key",
                base_url="https://api.openai.com/v1",
                http_client=client,
            )
        finally:
            await client.aclose()
        assert len(out) == EXPECTED_DIM
        assert gemini_called, "fallback idempotente debe llamar a Gemini"

    async def test_gemini_no_responde_para_tenant_por_defecto_lanza(self):
        """Tenant sin override (gemini por defecto): error → raise (fail-open arriba)."""

        async def handler(request):
            return httpx.Response(429, json={"error": "rate limited"})

        client = _make_transport(handler)
        try:
            with pytest.raises(Exception):
                await generate_embedding("hola", _settings(), http_client=client)
        finally:
            await client.aclose()