"""LLM Provider Strategy interface (ADR-09).

Cada provider implementa esta interfaz. La fábrica selecciona la instancia
correcta en función del `llm_providers.name` configurado por el super-admin.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Interface for all LLM providers."""

    name: str = "abstract"

    # Registro de capacidades del adaptador de caché de prompt (Opción B).
    #  - supports_prompt_cache: el provider puede cachear el prefijo estable.
    #  - prompt_cache_strategy: cómo se inyecta la caché:
    #      * "none"      → sin caché de prefijo (Groq, Cohere, Ollama, ...)
    #      * "automatic" → el proveedor cachea solo (OpenAI) — el adaptador no
    #                      hace nada más que medir.
    #      * "explicit"  → requiere recursos de caché gestionados explícitamente
    #                      (Gemini cachedContent, Anthropic cache_control).
    supports_prompt_cache: bool = False
    prompt_cache_strategy: str = "none"

    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        config: dict | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.config = config or {}

    @abstractmethod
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
    ) -> "ProviderResponse":
        """Run a single LLM turn. Implementations should call the underlying SDK
        asynchronously and return either a `text` answer or `tool_calls` to be
        dispatched by the agent orchestrator.

        `cache` (opcional, hint no autoritativo) trae la key derivada y el
        núcleo estable del prompt para que los providers con
        supports_prompt_cache usen su caché nativa; los demás lo ignoran y
        envían el request plano. La caché NUNCA es obligatoria: cualquier fallo
        debe degradar a request plano sin romper la ejecución.
        """
        raise NotImplementedError

    async def embed(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        """Default embed implementation returns []; providers that support
        embeddings override this method (Gemini, OpenAI, Cohere)."""
        return []


class ProviderResponse:
    """Normalized response returned by every provider."""

    def __init__(
        self,
        text: str = "",
        tool_calls: list[dict] | None = None,
        raw: Any | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        self.text = text
        self.tool_calls = tool_calls or []
        self.raw = raw
        self.reasoning_content = reasoning_content

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tool_calls": self.tool_calls,
        }
