"""Cohere provider (placeholder).

Cohere expone un SDK Python pero su API de Function Calling es distinta
(tools_required + force_single_doc, formato propio). Implementamos la
conversión básica y devolvemos un ProviderResponse normalizado.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)


class CohereProvider(LLMProvider):
    name = "cohere"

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
        try:
            from cohere import AsyncClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "cohere SDK not installed; pip install cohere>=4"
            ) from exc

        if not self.api_key:
            raise RuntimeError("CohereProvider requires api_key")

        client = AsyncClient(api_key=self.api_key)

        chat_history = []
        for item in history or []:
            role = "USER" if item.get("role") == "user" else "CHATBOT"
            chat_history.append({"role": role, "message": item.get("content", "")})
        chat_history.append({"role": "USER", "message": user_message})

        # Cohere tools format differs slightly; we adapt the schema.
        cohere_tools = []
        for t in tools or []:
            fn = t.get("function") or t
            cohere_tools.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameter_definitions": fn.get("parameters", {}).get("properties", {}),
            })

        response = await client.chat(
            model=self.model_name,
            message=user_message,
            preamble=system_prompt,
            chat_history=chat_history[:-1] if chat_history else None,
            tools=cohere_tools or None,
            temperature=temperature,
            max_tokens=max_output_tokens,
            p=top_p,
        )

        text = getattr(response, "text", "") or ""
        tool_calls = []
        for call in getattr(response, "tool_calls", []) or []:
            tool_calls.append({
                "name": getattr(call, "name", ""),
                "arguments": getattr(call, "parameters", {}) or {},
            })

        return ProviderResponse(text=text, tool_calls=tool_calls, raw=response)
