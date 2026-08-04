"""OpenAI provider.

Usa la SDK oficial `openai` con cliente async.
Function Calling sigue el formato OpenAI (tool_calls en la respuesta).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider):
    name = "openai"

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
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "openai SDK not installed; pip install openai>=1.0"
            ) from exc

        if not self.api_key:
            raise RuntimeError("OpenAIProvider requires api_key")

        client = AsyncOpenAI(api_key=self.api_key, base_url=self.config.get("base_url"))

        # IDs estables para tool calls del historial (OpenAI exige tool_call_id
        # en los mensajes tool y tool_calls.id en los assistant).
        tool_ids_by_index: dict[int, str] = {}
        tool_seq = 0
        for item in history or []:
            if item.get("role") == "model" and item.get("tool_calls"):
                for _ in item["tool_calls"]:
                    tool_ids_by_index[tool_seq] = f"call_{tool_seq:04d}"
                    tool_seq += 1

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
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
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_ids_by_index.get(consumed_tool_results, f"call_{consumed_tool_results:04d}"),
                    "content": str(result_text)[:5000],
                })
                consumed_tool_results += 1
                continue

            if role == "model":
                msg: dict = {"role": "assistant", "content": content or None}
                # Zen/DeepSeek "thinking mode": si la vuelta anterior produjo
                # reasoning_content, hay que pasarlo de vuelta en el assistant.
                reasoning = item.get("reasoning_content")
                if reasoning:
                    msg["reasoning_content"] = reasoning
                tool_calls = item.get("tool_calls") or []
                if tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tool_ids_by_index.get(i, f"call_{i:04d}"),
                            "type": "function",
                            "function": {
                                "name": tc.get("name", ""),
                                "arguments": json.dumps(tc.get("arguments") or {}),
                            },
                        }
                        for i, tc in enumerate(tool_calls, start=tool_seq)
                    ]
                    tool_seq += len(tool_calls)
                messages.append(msg)
                continue

            messages.append({"role": role, "content": content})

        if user_message:
            messages.append({"role": "user", "content": user_message})

        openai_tools = None
        if tools:
            openai_tools = []
            for t in tools:
                # Nuestro schema base usa function_declarations (formato Gemini).
                # Convertirlo a formato OpenAI como hace AnthropicProvider.
                if "function_declarations" in t:
                    decls = t["function_declarations"]
                elif t.get("function"):
                    decls = [t["function"]]
                else:
                    decls = [t]
                for fn in decls:
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": fn.get("name"),
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                        },
                    })

        response = await client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=openai_tools,
            temperature=temperature,
            max_tokens=max_output_tokens,
            top_p=top_p,
        )

        text = ""
        tool_calls = []
        reasoning_content = None
        choice = response.choices[0] if response.choices else None
        if choice:
            if choice.message.content:
                text = choice.message.content
            reasoning_content = getattr(choice.message, "reasoning_content", None) or None
            for tc in (choice.message.tool_calls or []):
                import json as _json
                try:
                    args = _json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                tool_calls.append({"name": tc.function.name, "arguments": args})

        return ProviderResponse(text=text, tool_calls=tool_calls, raw=response, reasoning_content=reasoning_content)

    async def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        try:
            from openai import AsyncOpenAI
        except ImportError:
            return []
        if not self.api_key:
            return []
        try:
            client = AsyncOpenAI(api_key=self.api_key)
            response = await client.embeddings.create(
                model="text-embedding-3-small",
                input=text,
            )
            return list(response.data[0].embedding) if response.data else []
        except Exception as exc:  # pragma: no cover - network
            logger.warning("OpenAI embed failed: %s", exc)
            return []
