"""Google Gemini provider — REST puro vía httpx.

Los modelos gemini-3.x exigen el protocolo nuevo de Function Calling con
thought_signature en los functionCall (ver
ai.google.dev/gemini-api/docs/thought-signatures). El SDK oficial
google-genai descarta ese campo (modelos pydantic estrictos, issue
googleapis/python-genai#2406), así que este provider habla directamente con el
REST v1beta (generateContent) y conserva las firmas RAW que devuelve el modelo:

  - Al continuar un turno se ecoñ cada functionCall EXACTO (con su
    thought_signature). Si la firma no viniera (modelo que no pensó o historial
    transferido), se inyecta el sentinel documentado
    `skip_thought_signature_validator`.
  - La respuesta de cada tool se envía en rol "user" (los modelos 3.x rechazan
    el rol "tool" con 400).
  - Retries suaves ante 429/500/503.

Las embeddings se delegan a `app/embeddings.py` (REST puro): el SDK legacy
google-generativeai 0.7.0 quedó roto contra la API 3.x (401 con keys `AQ.`),
así que `embed()` reutiliza el mismo proveedor REST `embedContent`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any

import httpx

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)

_SKIP_SIGNATURE = "skip_thought_signature_validator"
_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_RETRY_STATUSES = {429, 500, 503}
_MAX_RETRIES = 3

# --- Adaptador de caché de prompt (piloto Gemini, Opción B) ---
# La caché vive en la API de Google (cachedContent). En este proceso solo
# llevamos un registro efímero (key derivada → resource name + expiración) para
# no recrear el recurso en cada request. La key se DERIVA (tenant|provider|
# modelo|hash del core), jamás se persiste ni se liga al hilo de conversación:
# cambiar de proveedor = frío en el nuevo, sin romper nada.
_CACHED_CONTENT_REGISTRY: dict[str, dict] = {}
_MIN_CACHEABLE_CHARS = 1000
_DEFAULT_CACHE_TTL_S = 3600


class GeminiProvider(LLMProvider):
    name = "gemini"
    # Piloto del adaptador de caché: Gemini requiere recursos explícitos
    # (cachedContent). Se activa SOLO con env WHASHAT_PROMPT_CACHE=1 (por defecto
    # OFF para no cambiar el comportamiento en producción): cuando está ON, el
    # núcleo estable se cachea y la cola volátil viaja en systemInstruction.
    supports_prompt_cache = True
    prompt_cache_strategy = "explicit"

    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        config: dict | None = None,
    ) -> None:
        super().__init__(api_key, model_name, config)
        self._timeout_s = int(self.config.get("timeout", 120))

    # ------------------------------------------------------------------
    # Construcción del payload REST
    # ------------------------------------------------------------------
    def _tools_block(self, tools: list[dict]) -> list[dict]:
        blocks: list[dict] = []
        for group in tools or []:
            decls = []
            for fn in group.get("function_declarations", []):
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                decls.append({
                    "name": name,
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or {"type": "OBJECT"},
                })
            if decls:
                blocks.append({"functionDeclarations": decls})
        return blocks

    @staticmethod
    def _echo_function_call(tc: dict) -> dict:
        """Eco del functionCall del modelo, preservando el thought_signature
        original o inyectando el sentinel si no vino (requisito gemini-3).

        El campo va a nivel del Part (hermano de functionCall), que es como lo
        devuelve la API y como el schema v1beta lo valida."""
        raw = tc.get("_gemini_fc") or {}
        fc: dict[str, Any] = {
            "name": tc.get("name") or raw.get("name") or "",
            "args": dict(tc.get("arguments") or raw.get("args") or {}),
        }
        if raw.get("id"):
            fc["id"] = raw["id"]
        sig = raw.get("thought_signature") or _SKIP_SIGNATURE
        return {"functionCall": fc, "thought_signature": sig}

    def _build_contents(
        self,
        history: list[dict],
        user_message: str,
    ) -> list[dict]:
        contents: list[dict] = []
        pending_fc: list[dict] = []  # (id, name) de fcs pendientes de respuesta

        for item in history or []:
            role = item.get("role", "user")

            if role == "tool":
                try:
                    data = json.loads(item.get("content", "{}")) if isinstance(item.get("content"), str) else (item.get("content") or {})
                except Exception:
                    data = {"result": item.get("content", "")}
                if pending_fc:
                    name = pending_fc[0]["name"]
                    fc_id = pending_fc[0]["id"]
                else:
                    name = data.get("tool") or "tool"
                    fc_id = None
                result = data.get("result")
                error = data.get("error")
                response: dict[str, Any] = {"result": result}
                if error:
                    response["error"] = error
                part: dict[str, Any] = {
                    "functionResponse": {
                        "name": name,
                        "response": response,
                    }
                }
                if fc_id:
                    part["functionResponse"]["id"] = fc_id
                contents.append({"role": "user", "parts": [part]})
                if pending_fc:
                    pending_fc.pop(0)
                continue

            if role not in ("model", "assistant"):
                contents.append({
                    "role": "user",
                    "parts": [{"text": str(item.get("content") or "")}],
                })
                continue

            parts: list[dict] = []
            if item.get("content"):
                parts.append({"text": str(item["content"])})
            for tc in item.get("tool_calls") or []:
                parts.append(self._echo_function_call(tc))
                raw = tc.get("_gemini_fc") or {}
                pending_fc.append({
                    "id": raw.get("id"),
                    "name": tc.get("name") or raw.get("name") or "tool",
                })
            if parts:
                contents.append({"role": "model", "parts": parts})

        if user_message:
            contents.append({"role": "user", "parts": [{"text": user_message}]})

        return contents

    # ------------------------------------------------------------------
    # Llamada HTTP + parseo
    # ------------------------------------------------------------------
    async def _post_with_retry(self, client: httpx.AsyncClient, body: dict, url: str | None = None) -> dict:
        url = url or f"{_API_BASE}/models/{self.model_name}:generateContent"
        headers = {"x-goog-api-key": self.api_key or ""}
        for attempt in range(_MAX_RETRIES + 1):
            resp = await client.post(url, json=body, headers=headers)
            if resp.status_code in _RETRY_STATUSES and attempt < _MAX_RETRIES:
                logger.warning("Gemini HTTP %s (intento %s). Reintentando...", resp.status_code, attempt + 1)
                await asyncio.sleep(2 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                err = {}
                try:
                    data = resp.json()
                    err = data.get("error", {}) or {}
                except Exception:
                    pass
                category = err.get("status") or ""
                message = err.get("message") or resp.text or ""
                raise RuntimeError(
                    f"{category or 'HTTP'} {resp.status_code}: {str(message)[:400]}"
                )
            return resp.json() or {}
        raise RuntimeError(f"HTTP {resp.status_code}: Gemini retries agotadas")

    @staticmethod
    def _parse(data: dict) -> ProviderResponse:
        text = ""
        tool_calls: list[dict] = []
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError):
            parts = []
        for part in parts or []:
            fc = part.get("functionCall")
            if isinstance(fc, dict):
                calls = fc.get("args") or {}
                tool_calls.append({
                    "name": fc.get("name", ""),
                    "arguments": dict(calls) if isinstance(calls, dict) else {},
                    "_gemini_fc": {
                        "id": fc.get("id"),
                        "name": fc.get("name", ""),
                        "args": calls,
                        "thought_signature": fc.get("thought_signature"),
                    },
                })
            elif not text and part.get("text"):
                text = str(part["text"])
        return ProviderResponse(text=text, tool_calls=tool_calls, raw=data)

    # ------------------------------------------------------------------
    # Interfaz LLMProvider
    # ------------------------------------------------------------------
    @staticmethod
    def _cache_enabled(config: dict | None) -> bool:
        """Puerta del piloto de caché: config['prompt_cache'] si lo pasa el
        orquestador, o el env WHASHAT_PROMPT_CACHE. Default OFF — para activar:
        `WHASHAT_PROMPT_CACHE=1` en el contenedor agent (o el orquestador puede
        inyectar `prompt_cache` por tenant/plan)."""
        val = (config or {}).get("prompt_cache")
        if val is None:
            val = os.environ.get("WHASHAT_PROMPT_CACHE", "0")
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "on", "yes")
        return bool(val)

    async def _ensure_cached_content(
        self, client: httpx.AsyncClient, cache_key: str, core: str
    ) -> str | None:
        """Devuelve el `name` del cachedContent para esta key derivada. Si el
        registro en proceso está fresco, reutiliza; si no, crea el recurso en
        Google (POST /cachedContents) con el núcleo estable como
        systemInstruction cacheable. Cualquier fallo propaga (el llamador hace
        fail-open a request plano)."""
        now = time.time()
        entry = _CACHED_CONTENT_REGISTRY.get(cache_key)
        if (
            entry
            and entry.get("model") == self.model_name
            and entry.get("expires_at", 0) > now
        ):
            return entry["name"]

        ttl = int(
            self.config.get("cache_ttl_seconds")
            or os.environ.get("WHASHAT_CACHE_TTL", _DEFAULT_CACHE_TTL_S)
        )
        body = {
            "model": f"models/{self.model_name}",
            "contents": [{"role": "user", "parts": [{"text": core}]}],
            "ttl": f"{int(ttl)}s",
        }
        data = await self._post_with_retry(
            client, body, url=f"{_API_BASE}/cachedContents"
        )
        name = data.get("name")
        if not name:
            logger.warning("PROMPT_CACHE action=write provider=gemini responded without name")
            return None
        # TTL del cliente = TTL del servidor: los recursos expiran solos en
        # Google; si el proceso se reinicia se recrea (una sola escritura por
        # ventana, coste acotado y nunca bloqueante del hilo).
        _CACHED_CONTENT_REGISTRY[cache_key] = {
            "name": name,
            "model": self.model_name,
            "expires_at": time.time() + ttl,
        }
        logger.info("PROMPT_CACHE action=write provider=gemini key=%s", cache_key)
        return name

    async def generate(
        self,
        system_prompt: str,
        tools: list[dict],
        history: list[dict],
        user_message: str,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
        top_p: float = 0.95,
        cache: dict | None = None,
    ) -> ProviderResponse:
        if not self.api_key:
            raise RuntimeError("GeminiProvider requires api_key")

        # Request plano (comportamiento actual, 100% preservado cuando la caché
        # está OFF o falla).
        tool_blocks = self._tools_block(tools)
        body: dict[str, Any] = {
            "contents": self._build_contents(history, user_message),
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "topP": top_p,
            },
        }
        if tool_blocks:
            body["tools"] = tool_blocks

        timeout = httpx.Timeout(self._timeout_s, connect=15)

        # Adaptador de caché (piloto): el núcleo estable va DENTRO del
        # cachedContent (systemInstruction) y la cola volátil viaja en el
        # systemInstruction del request. Si algo falla, reintento plano.
        cache_key: str | None = None
        cache_core: str | None = None
        if self._cache_enabled(self.config):
            hint = cache or {}
            core = str(hint.get("core") or "")
            if len(core) >= _MIN_CACHEABLE_CHARS and system_prompt.startswith(core):
                cache_core = core
                cache_key = hint.get("key")

        data: dict | None = None
        if cache_key and cache_core:
            cached_body = dict(body)
            tail = system_prompt[len(cache_core):]
            if tail:
                cached_body["systemInstruction"] = {"parts": [{"text": tail}]}
            else:
                cached_body.pop("systemInstruction", None)
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    name = await self._ensure_cached_content(client, cache_key, cache_core)
                    if not name:
                        raise RuntimeError("cachedContent missing name")
                    cached_body["cachedContent"] = {"name": name}
                    logger.info("PROMPT_CACHE action=read provider=gemini key=%s", cache_key)
                    data = await self._post_with_retry(client, cached_body)
                    um = data.get("usageMetadata") or {}
                    logger.info(
                        "PROMPT_CACHE action=usage provider=gemini key=%s prompt_tokens=%s cached_tokens=%s",
                        cache_key,
                        um.get("promptTokenCount"),
                        um.get("cachedContentTokenCount"),
                    )
            except Exception:
                logger.warning(
                    "PROMPT_CACHE fail-open provider=gemini key=%s — request plano",
                    cache_key,
                    exc_info=True,
                )
                data = None

        if data is None:
            async with httpx.AsyncClient(timeout=timeout) as client:
                data = await self._post_with_retry(client, body)

        return self._parse(data)

    # ------------------------------------------------------------------
    # Embeddings (REST puro — delegado a app/embeddings.py)
    # ------------------------------------------------------------------
    async def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        if not self.api_key:
            return []
        try:
            from ..embeddings import generate_embedding
            from ..config import Settings

            settings = Settings()
            return await generate_embedding(
                text,
                settings,
                task_type=task_type,
                provider_name="gemini",
                api_key=self.api_key,
            )
        except Exception as exc:  # pragma: no cover - red
            logger.warning("Gemini embed failed: %s", exc)
            return []