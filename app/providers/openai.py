"""OpenAI provider.

Usa la SDK oficial `openai` con cliente async.
Function Calling sigue el formato OpenAI (tool_calls en la respuesta).
"""

from __future__ import annotations

import json
import logging

# Preferencia IPv6 para api.groq.com (su egress IPv4 está bloqueado; ver
# caveat Groq en AGENTS.md). Aplica a la SDK openai (httpx) que usa este
# provider. Debe importarse antes de cualquier conexión.
from app import net_ipv6  # noqa: F401
import re
from typing import Any

from .base import LLMProvider, ProviderResponse

logger = logging.getLogger(__name__)

# Longitud máxima del fallback reasoning_content. WhatsApp rechaza textos
# > 4096 chars; además el razonamiento de un modelo thinking es ruido para el
# cliente. Limitamos a un fragmento hablado corto.
_MAX_REASONING_FALLBACK_CHARS = 500

# Marcas de ruido interno que no deben filtrarse al cliente (notación de
# tool_call, bloques JSON, instrucciones de sistema). Incluye los backticks
# de bloques de código markdown: el modelo a veces envuelve el tool_call en
# ```...```, y sin ````  `` `  ```` como marca de ruido la línea "tool_call"
# del interior pasaría al cliente.
_NOISE_PATTERNS = (
    "tool_call",
    "function(",
    "function_call",
    "```",
    "arguments:",
    "\"name\"",
    "\"arguments\"",
    "\"tool_calls\"",
)


def _extract_client_text_from_reasoning(reasoning: str) -> str:
    """Convierte `reasoning_content` en texto apto para el cliente.

    El razonamiento crudo de big-pickle/DeepSeek no es una respuesta: mezcla
    planificación interna, fragmentos de tool_call y JSON. Extraemos la última
    porción que parezca lenguaje natural hablado y la truncamos.

    Devuelve "" si no encuentra texto limpio (el caller reintentará).
    """
    if not reasoning or not reasoning.strip():
        return ""
    # Tomamos la última parte, que suele contener el texto dirigido al usuario.
    lines = [ln.strip() for ln in reasoning.splitlines() if ln.strip()]
    if not lines:
        return ""
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].lower()
        if any(p in line for p in _NOISE_PATTERNS):
            continue
        candidate = lines[i]
        break
    else:
        return ""
    # Quitar prefijos tipo "respuesta:", "asistente:", "cita:" para no
    # mostrar etiquetas de estructura al cliente.
    cleaned = re.sub(r"^\s*(?:respuesta|asistente|agent|assistant|bot|modelo|cita|turno|slot|usuario|cliente)\s*[:\-]\s*", "", candidate, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    if not cleaned:
        return ""
    if len(cleaned) > _MAX_REASONING_FALLBACK_CHARS:
        cleaned = cleaned[: _MAX_REASONING_FALLBACK_CHARS - 3].rsplit(" ", 1)[0] + "..."
    return cleaned


class OpenAIProvider(LLMProvider):
    name = "openai"
    # OpenAI y compatibles (OpenRouter, Groq) cachean el prefijo automáticamente:
    # no hay que crear recursos; el adaptador solo mide (y OpenRouter/Groq no
    # descuentan la caché, así que el ahorro real es solo con la API directa).
    supports_prompt_cache = True
    prompt_cache_strategy = "automatic"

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
            # Modelos de razonamiento (big-pickle/OpenCode Zen/DeepSeek) gastan
            # los tokens en `reasoning_content` y a veces dejan `content` vacío.
            # El razonamiento NO es apto para el cliente (es thinking interno,
            # puede incluir notación tool_call/JSON y superar 4096 chars, lo que
            # WhatsApp rechaza con HTTP 400). Solo usamos la parte final que
            # parezca una respuesta hablada, truncada a un límite corto.
            if not text.strip() and reasoning_content:
                text = _extract_client_text_from_reasoning(reasoning_content)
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
