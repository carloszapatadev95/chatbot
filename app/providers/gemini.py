"""Google Gemini provider.

Mantiene el flujo de Function Calling original del proyecto:
chat.send_message_async() con historial + herramientas, esperando
tool_calls cuando el modelo quiere invocar una tool.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import google.generativeai as genai

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    name = "gemini"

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

        genai.configure(api_key=self.api_key)

        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=system_prompt,
            tools=tools,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                top_p=top_p,
            ),
        )

        gemini_history = []
        for item in history or []:
            role = item.get("role", "user")
            g_role = "user" if role == "user" else "model"

            if role == "tool":
                try:
                    parsed = json.loads(item.get("content", "{}")) if isinstance(item.get("content"), str) else (item.get("content") or {})
                except Exception:
                    parsed = {"result": item.get("content", "")}
                result_text = parsed.get("result", "")
                error = parsed.get("error")
                if error:
                    result_text = f"ERROR: {error} | result: {result_text}"
                fr = {
                    "function_response": {
                        "name": parsed.get("tool", "tool"),
                        "response": {"result": str(result_text)[:5000]},
                    }
                }
                gemini_history.append({"role": "user", "parts": [fr]})
                continue

            tc = item.get("tool_calls") or []
            parts = []
            if item.get("content"):
                parts.append(item["content"])
            for call in tc:
                parts.append({
                    "function_call": {
                        "name": call.get("name", ""),
                        "args": dict(call.get("arguments") or {}),
                    }
                })
            if not parts:
                parts.append("")
            gemini_history.append({"role": g_role, "parts": parts})

        # Si no hay user_message (segunda iteración tras tool call), usamos
        # generate_content con el historial que ya contiene el function_response.
        if user_message:
            chat = model.start_chat(history=gemini_history)
            response = await chat.send_message_async(user_message)
        else:
            contents = [{"role": h["role"], "parts": h["parts"]} for h in gemini_history]
            response = await model.generate_content_async(contents)

        text = ""
        tool_calls = []
        if response.candidates and response.candidates[0].content.parts:
            parts = response.candidates[0].content.parts
            for part in parts:
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append({
                        "name": fc.name,
                        "arguments": dict(fc.args) if fc.args else {},
                    })
                if getattr(part, "text", None) and not text:
                    text = part.text

        return ProviderResponse(text=text, tool_calls=tool_calls, raw=response)

    async def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        if not self.api_key:
            return []
        try:
            genai.configure(api_key=self.api_key)
            result = genai.embed_content(
                model="text-embedding-004",
                content=text,
                task_type=task_type,
            )
            return list(result.get("embedding", {}).get("values", []))
        except Exception as exc:  # pragma: no cover - network
            logger.warning("Gemini embed failed: %s", exc)
            return []
