"""Generación de embeddings — REST puro, agnóstica del proveedor LLM del tenant.

Refactor 23-sep-2026: el SDK legacy `google.generativeai==0.7.0` que usaba este
módulo quedó roto contra la API Gemini 3.x (401 ACCESS_TOKEN_TYPE_UNSUPPORTED
con las API keys nuevas formato `AQ.`), lo que rompía TODA la memoria del
agente: RAG (`Failed to retrieve memory context`), persistencia de embeddings
de user/assistant (`Failed to persist ... embedding`) y, en consecuencia, el
historial reciente que Laravel sirve a partir de `message_embeddings`
(`recentHistory()` → [] → el LLM no veía contexto entre turnos = amnesia).

Solución: hablar el REST `v1beta/models/{model}:embedContent` directamente con
httpx (mismo patrón que `app/providers/gemini.py` para generateContent). Los
modelos `gemini-embedding-2` / `gemini-embedding-001` devuelven 3072 dims por
defecto, así que el request pide `outputDimensionality=768` (parámetro que la
API de embeddings soporta) para que la reducción la haga el MODELO y no un
truncado local que degradaría la similitud RAG. Si un modelo futuro rechaza el
parámetro (400), se reenvía el request plano y `_fit_dim` resuelve la dimensión
(fail-open). `text-embedding-004` da 404 en v1beta (retirado).

Decisiones de arquitectura (condiciones del refactor):

1) Interfaz intacta — `generate_embedding(text, settings, task_type)` conserva
   su firma pública (la usan main.py en RAG/persistencia y agent.py para el
   assistant embedding; los tests la mockean). Los parámetros nuevos
   (provider_name / api_key / embedding_model / base_url / http_client) son
   keyword-only con defaults → cero breakage en call-sites existentes.

2) Embeds AGNÓSTICOS del proveedor LLM del tenant — el vector se genera SIEMPRE
   con un backend de embeddings dedicado (Gemini REST) y NO se re-liga a
   `llm_model_id` (p.ej. si el tenant cambia de openrouter a gemini, la
   dimensión/memoria no se altera). El modelo SÍ se respeta dinámicamente vía
   `ai_agent_configs.embedding_model` (columna editable desde el panel) o el
   env `GEMINI_EMBEDDING_MODEL`. Los parámetros provider_name/api_key/base_url
   existen para un futuro override explícito por llamada, con validación.

3) Nunca corruptir `message_embeddings` — la columna es `VECTOR(768)` (índice
   HNSW). `_fit_dim` garantiza dimensión exacta 768 (pad/trunc) y si el
   proveedor configurado falla o devuelve dimensión inválida, se reintenta con
   el fallback idempotente Gemini REST puro antes de propagar el error. Los
   call-sites degradan a warning (fail-open) como hasta ahora.

4) Sana deuda heredada — los modelos `text-embedding-0xx` retirados de la API
   v1beta se mapean al vigente `gemini-embedding-2` para que un
   `ai_agent_configs.embedding_model` viejo no rompa la persistencia.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

# message_embeddings.embedding es VECTOR(768): dimensión fija del índice HNSW.
EXPECTED_DIM = 768

_GEMINI_EMBED_BASE = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_DEFAULT_MODEL = "gemini-embedding-2"

# Modelos del grupo legacy text-embedding-* que ya no existen en v1beta
# (Google 3.x): devuelven 404 en embedContent. Se mapean al vigente para no
# romper la persistencia si quedaron configurados en BD/panel/seeder.
_LEGACY_BROKEN_MODELS = {
    "text-embedding-001",
    "text-embedding-002",
    "text-embedding-003",
    "text-embedding-004",
    "text-embedding-005",
}

_RETRY_STATUSES = {429, 500, 502, 503}
_MAX_RETRIES = 3
_CALL_TIMEOUT_S = 30.0


def _fit_dim(values: list[float], expected: int = EXPECTED_DIM) -> list[float]:
    """Garantiza dimensión `expected` (pad/trunc) para no romper VECTOR(768).

    Nunca debe llegar al INSERT un vector de otra dimensión: pgvector rechaza
    la fila entera y la memoria se perdería silenciosamente.
    """
    n = len(values)
    if n == expected:
        return values
    if n > expected:
        logger.warning(
            "Embedding dim %d > %d: truncando a %d (memoria conservada, calidad degradada)",
            n, expected, expected,
        )
        return values[:expected]
    logger.warning(
        "Embedding dim %d < %d: padding con ceros a %d",
        n, expected, expected,
    )
    return values + [0.0] * (expected - n)


def _resolve_model(model: str | None, settings: Settings) -> str:
    """Resuelve el modelo de embeddings efectivo (tenant config → default → legacy map)."""
    raw = (model or settings.gemini_embedding_model or _GEMINI_DEFAULT_MODEL).strip()
    if not raw:
        raw = _GEMINI_DEFAULT_MODEL
    if raw in _LEGACY_BROKEN_MODELS:
        logger.warning(
            "Embedding model '%s' retirado de la API v1beta: usando '%s'",
            raw, _GEMINI_DEFAULT_MODEL,
        )
        return _GEMINI_DEFAULT_MODEL
    return raw


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    headers: dict[str, str],
) -> dict:
    last: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code in _RETRY_STATUSES and attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(0.5 * (2 ** attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            last = exc
            status = exc.response.status_code if exc.response is not None else None
            if status not in _RETRY_STATUSES or attempt >= _MAX_RETRIES - 1:
                break
            await asyncio.sleep(0.5 * (2 ** attempt))
        except (httpx.TransportError, httpx.TimeoutException) as exc:  # pragma: no cover - red
            last = exc
            if attempt >= _MAX_RETRIES - 1:
                break
            await asyncio.sleep(0.5 * (2 ** attempt))
    raise last or RuntimeError("Embedding request failed")


def _ensure_open_client(
    http_client: httpx.AsyncClient | None,
) -> tuple[httpx.AsyncClient, bool]:
    """Devuelve (client, owned). Si no se pasó cliente, crea uno propio (timeout embed)."""
    if http_client is not None:
        return http_client, False
    return httpx.AsyncClient(timeout=_CALL_TIMEOUT_S), True


async def _extract_values(data: dict, path: tuple[str, ...]) -> list[float]:
    """Extrae la lista de floats del JSON de respuesta, con errores claros."""
    node: Any = data
    for key in path:
        if not isinstance(node, dict):
            node = {}
        node = node.get(key)
    if not node or not isinstance(node, list) or not node:
        raise RuntimeError(f"Embedding response sin valores en {'/'.join(path)}")
    return [float(v) for v in node]


# ---------------------------------------------------------------------------
# Routers por proveedor (REST puro)
# ---------------------------------------------------------------------------

async def _gemini_embed_rest(
    text: str,
    model: str,
    api_key: str,
    http_client: httpx.AsyncClient | None = None,
    expected_dim: int = EXPECTED_DIM,
) -> list[float]:
    if not api_key:
        raise RuntimeError("Gemini embedding requires api_key (settings.gemini_api_key)")
    url = f"{_GEMINI_EMBED_BASE}/models/{model}:embedContent"
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": text}]},
        # Los modelos gemini-embedding-* devuelven 3072 dims por defecto; pedir
        # la dimensión exacta (768) al modelo evita el truncado local 3072→768
        # que degradaría la similitud RAG del índice HNSW.
        "outputDimensionality": expected_dim,
    }
    headers = {"x-goog-api-key": api_key}
    client, owned = _ensure_open_client(http_client)
    try:
        try:
            data = await _post_with_retry(client, url, payload, headers)
        except httpx.HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 400:
                # Modelo que no acepta outputDimensionality (p.ej. alias
                # legacy): reenvío plano; _fit_dim resuelve la dimensión.
                logger.warning(
                    "Gemini %s rechazó outputDimensionality (400): reintento plano",
                    model,
                )
                payload = {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                }
                data = await _post_with_retry(client, url, payload, headers)
            else:
                raise
    finally:
        if owned:
            await client.aclose()
    return await _extract_values(data, ("embedding", "values"))


async def _openai_compat_embed(
    text: str,
    model: str,
    api_key: str,
    base_url: str | None,
    http_client: httpx.AsyncClient | None = None,
) -> list[float]:
    base = (base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/embeddings"
    payload = {"model": model, "input": text}
    headers = {"Authorization": f"Bearer {api_key}"}
    client, owned = _ensure_open_client(http_client)
    try:
        data = await _post_with_retry(client, url, payload, headers)
    finally:
        if owned:
            await client.aclose()
    items = data.get("data") or []
    if not items:
        raise RuntimeError("OpenAI-compatible embeddings sin 'data'")
    return [float(v) for v in (items[0].get("embedding") or [])]


async def _ollama_embed(
    text: str,
    model: str,
    base_url: str | None,
    http_client: httpx.AsyncClient | None = None,
) -> list[float]:
    base = (base_url or "http://host.docker.internal:11434").rstrip("/")
    url = f"{base}/api/embeddings"
    payload = {"model": model, "prompt": text}
    client, owned = _ensure_open_client(http_client)
    try:
        data = await _post_with_retry(client, url, payload, {})
    finally:
        if owned:
            await client.aclose()
    return await _extract_values(data, ("embedding",))


async def _cohere_embed(
    text: str,
    model: str,
    api_key: str,
    http_client: httpx.AsyncClient | None = None,
) -> list[float]:
    if not api_key:
        raise RuntimeError("Cohere embedding requires api_key")
    url = "https://api.cohere.com/v2/embed"
    payload = {
        "model": model,
        "texts": [text],
        "input_type": "search_document",
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    client, owned = _ensure_open_client(http_client)
    try:
        data = await _post_with_retry(client, url, payload, headers)
    finally:
        if owned:
            await client.aclose()
    items = data.get("embeddings") or []
    if not items:
        raise RuntimeError("Cohere embed sin 'embeddings'")
    return [float(v) for v in items[0]]


# ---------------------------------------------------------------------------
# API pública (interfaz intacta)
# ---------------------------------------------------------------------------

async def generate_embedding(
    text: str,
    settings: Settings,
    task_type: str = "RETRIEVAL_DOCUMENT",
    *,
    provider_name: str | None = None,
    api_key: str | None = None,
    embedding_model: str | None = None,
    base_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> list[float]:
    """Genera el embedding de `text` (siempre 768 dims) vía REST puro.

    Agnóstica del LLM del tenant por defecto (proveedor `gemini`, key
    `settings.gemini_api_key`, modelo `settings.gemini_embedding_model` o el
    `embedding_model` que el caller pase desde `ai_agent_configs`). Admite
    override explícito por llamada (provider_name/api_key/embedding_model/
    base_url) para futuros usos; ante cualquier fallo del proveedor
    configurado, reintenta con el fallback Gemini REST puro (fail-open, nunca
    corrompe la dimensión VECTOR(768)).
    """
    provider = (provider_name or "gemini").strip().lower() or "gemini"
    model = _resolve_model(embedding_model, settings)
    key = api_key or settings.gemini_api_key

    try:
        if provider in ("gemini", "google"):
            return _fit_dim(
                await _gemini_embed_rest(text, model, key, http_client)
            )
        if provider in ("openai", "openrouter", "groq"):
            return _fit_dim(
                await _openai_compat_embed(text, model, key, base_url, http_client)
            )
        if provider == "ollama":
            return _fit_dim(
                await _ollama_embed(text, model, base_url, http_client)
            )
        if provider == "cohere":
            return _fit_dim(
                await _cohere_embed(text, model, key, http_client)
            )
        logger.warning("Embedding provider '%s' no soportado; fallback a gemini", provider)
        return _fit_dim(
            await _gemini_embed_rest(text, _GEMINI_DEFAULT_MODEL, key, http_client)
        )
    except Exception as exc:
        if provider not in ("gemini", "google"):
            logger.warning(
                "Embedding via %s falló (%s); fallback idempotente a gemini %s",
                provider, exc, _GEMINI_DEFAULT_MODEL,
            )
            return _fit_dim(
                await _gemini_embed_rest(text, _GEMINI_DEFAULT_MODEL, key, http_client)
            )
        raise