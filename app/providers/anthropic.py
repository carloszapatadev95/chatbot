"""Anthropic Claude provider.

Usa la SDK oficial `anthropic` (>=0.18) que provee cliente async.
Function Calling se llama "tool use" en Anthropic y usa bloques `tool_use`.
"""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    # Anthropic soporta prompt caching explícito con breakpoints cache_control
    # en system/tools (estrategia "inline"). El adaptador aún no inyecta
    # cache_control: el hint `cache` llega sin uso por ahora (piloto = Gemini).
    supports_prompt_cache = True
    prompt_cache_strategy = "inline"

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
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "anthropic SDK not installed; pip install anthropic>=0.18"
            ) from exc

        if not self.api_key:
            raise RuntimeError("AnthropicProvider requires api_key")

        client = AsyncAnthropic(api_key=self.api_key)

        # Anthropic "tool use": convertimos nuestro schema (OpenAI-compatible)
        # a su formato.
        anthropic_tools = []
        for t in tools or []:
            fn = t.get("function") or t
            if "function_declarations" in t:
                for decl in t["function_declarations"]:
                    anthropic_tools.append({
                        "name": decl.get("name"),
                        "description": decl.get("description", ""),
                        "input_schema": decl.get("parameters", {"type": "object", "properties": {}}),
                    })
            else:
                anthropic_tools.append({
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                })

        # Pre-escaneo: asignar IDs estables a los tool_use que van a salir.
        tool_ids_by_index: dict[int, str] = {}
        tool_seq = 0
        for idx, item in enumerate(history or []):
            if item.get("role") == "model" and item.get("tool_calls"):
                for tc in item["tool_calls"]:
                    tool_ids_by_index[tool_seq] = f"toolu_{tool_seq:04d}"
                    tool_seq += 1

        messages: list[dict] = []
        consumed_tool_results = 0
        tool_seq = 0

        for item in history or []:
            role = item.get("role", "user")
            content = item.get("content", "")

            if role == "tool":
                try:
                    parsed = json.loads(content) if isinstance(content, str) else (content or {})
                except Exception:
                    parsed = {"result": content}
                result_text = parsed.get("result", "")
                error = parsed.get("error")
                if error:
                    result_text = f"ERROR: {error} | result: {result_text}"
                if not messages or messages[-1]["role"] != "user" or not isinstance(messages[-1].get("content"), list):
                    messages.append({"role": "user", "content": []})
                messages[-1]["content"].append({
                    "type": "tool_result",
                    "tool_use_id": tool_ids_by_index.get(consumed_tool_results, f"toolu_{consumed_tool_results:04d}"),
                    "content": str(result_text)[:5000],
                })
                consumed_tool_results += 1
                continue

            if role == "model":
                blocks = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in item.get("tool_calls") or []:
                    blocks.append({
                        "type": "tool_use",
                        "id": tool_ids_by_index.get(tool_seq, f"toolu_{tool_seq:04d}"),
                        "name": tc.get("name", ""),
                        "input": tc.get("arguments") or {},
                    })
                    tool_seq += 1
                if blocks:
                    messages.append({"role": "assistant", "content": blocks})
                continue

            # user
            messages.append({"role": "user", "content": content})

        if user_message:
            messages.append({"role": "user", "content": user_message})

        create_kwargs: dict[str, Any] = dict(
            model=self.model_name,
            system=system_prompt,
            messages=messages,
        )
        if anthropic_tools:
            create_kwargs["tools"] = anthropic_tools
        if max_output_tokens:
            create_kwargs["max_tokens"] = max_output_tokens

        # Adaptación a versiones del SDK: `temperature`/`top_p` existen en las
        # versiones antiguas (<=0.18-era) pero se retiraron de la firma de
        # messages.create en SDK recientes (>=1.x). Solo se envían si la firma
        # los acepta, para no romper con ninguna versión.
        accepted = set(inspect.signature(client.messages.create).parameters)
        if "temperature" in accepted:
            create_kwargs["temperature"] = temperature
        if "top_p" in accepted:
            create_kwargs["top_p"] = top_p

        response = await client.messages.create(**create_kwargs)

        text = ""
        tool_calls = []
        for block in response.content or []:
            if block.type == "text":
                text = block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "name": block.name,
                    "arguments": block.input or {},
                })

        return ProviderResponse(text=text, tool_calls=tool_calls, raw=response)
