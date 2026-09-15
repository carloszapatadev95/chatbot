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

Las embeddings se mantienen con google-generativeai legacy (text-embedding-004).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

from .base import LLMProvider, ProviderResponse

try:
    import google.generativeai as _legacy_genai  # type: ignore [import-not-found]
except Exception:  # pragma: no cover - entorno sin embeddings legacy
    _legacy_genai = None

logger = logging.getLogger(__name__)

_SKIP_SIGNATURE = "skip_thought_signature_validator"
_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_RETRY_STATUSES = {429, 500, 503}
_MAX_RETRIES = 3


class GeminiProvider(LLMProvider):
    name = "gemini"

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
    async def _post_with_retry(self, client: httpx.AsyncClient, body: dict) -> dict:
        url = f"{_API_BASE}/models/{self.model_name}:generateContent"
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
    async def generate(
        self,
        system_prompt: str,
        tools: list[dict],
        history: list[dict],
        user_message: str,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
        top_p: float = 0.95,
    ) -> ProviderResponse:
        if not self.api_key:
            raise RuntimeError("GeminiProvider requires api_key")

        body: dict[str, Any] = {
            "contents": self._build_contents(history, user_message),
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "topP": top_p,
            },
        }
        tool_blocks = self._tools_block(tools)
        if tool_blocks:
            body["tools"] = tool_blocks

        timeout = httpx.Timeout(self._timeout_s, connect=15)
        async with httpx.AsyncClient(timeout=timeout) as client:
            data = await self._post_with_retry(client, body)
        return self._parse(data)

    # ------------------------------------------------------------------
    # Embeddings (legacy google-generativeai)
    # ------------------------------------------------------------------
    async def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        if not self.api_key or _legacy_genai is None:
            return []
        try:
            _legacy_genai.configure(api_key=self.api_key)
            result = _legacy_genai.embed_content(
                model="text-embedding-004",
                content=text,
                task_type=task_type,
            )
            emb = result.get("embedding", {})
            if isinstance(emb, dict):
                return list(emb.get("values", []))
            values = getattr(emb, "values", None)
            return list(values) if values else []
        except Exception as exc:  # pragma: no cover - red
            logger.warning("Gemini embed failed: %s", exc)
            return []