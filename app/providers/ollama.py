"""Ollama local provider.

Usa la SDK `ollama` (>=0.1) con cliente async. Ollama es compatible con
Function Calling desde la versión 0.3+; el endpoint configurable vive en
`config['base_url']` (por defecto http://host.docker.internal:11434).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, api_key: str | None, model_name: str, config: dict | None = None) -> None:
        super().__init__(api_key=None, model_name=model_name, config=config)
        self.base_url = (config or {}).get("base_url", "http://localhost:11434")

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
            from ollama import AsyncClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "ollama SDK not installed; pip install ollama>=0.1"
            ) from exc

        client = AsyncClient(host=self.base_url)

        messages = [{"role": "system", "content": system_prompt}]
        for item in history or []:
            role = item.get("role", "user")
            if role == "model":
                role = "assistant"
            content = item.get("content", "")
            if role == "assistant" and item.get("tool_calls"):
                ollama_tool_calls = []
                for tc in item.get("tool_calls"):
                    ollama_tool_calls.append({
                        "function": {
                            "name": tc.get("name"),
                            "arguments": tc.get("arguments", {}),
                        }
                    })
                messages.append({"role": role, "content": content, "tool_calls": ollama_tool_calls})
            elif role == "tool":
                tool_info = json.loads(content) if content else {}
                messages.append({"role": "tool", "content": json.dumps(tool_info.get("result", "")), "tool_name": tool_info.get("tool", "")})
            else:
                messages.append({"role": role, "content": content})
        if user_message:
            messages.append({"role": "user", "content": user_message})

        ollama_tools = None
        if tools:
            ollama_tools = []
            for t in tools:
                # TOOLS_SCHEMA wraps tools in {function_declarations: [...]}
                if "function_declarations" in t:
                    fn_list = t["function_declarations"]
                elif "function" in t:
                    fn_list = [t["function"]]
                else:
                    fn_list = [t]
                for fn in fn_list:
                    ollama_tools.append({
                        "type": "function",
                        "function": {
                            "name": fn.get("name"),
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                        },
                    })

        try:
            response = await client.chat(
                model=self.model_name,
                messages=messages,
                tools=ollama_tools,
                options={
                    "temperature": temperature,
                    "num_predict": max_output_tokens,
                    "top_p": top_p,
                },
            )
        except Exception as exc:
            logger.warning("Ollama chat failed: %s", exc)
            return ProviderResponse(text="(Ollama no responde)", tool_calls=[])

        message = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
        if not message:
            return ProviderResponse(text="", tool_calls=[])

        text = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
        tool_calls = []
        raw_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
        for tc in raw_calls or []:
            if isinstance(tc, dict):
                fn = tc.get("function", {})
                tool_calls.append({
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", {}) or {},
                })
            else:
                fn = getattr(tc, "function", None)
                tool_calls.append({
                    "name": getattr(fn, "name", "") if fn else "",
                    "arguments": getattr(fn, "arguments", {}) if fn else {},
                })

        return ProviderResponse(text=text, tool_calls=tool_calls, raw=response)
