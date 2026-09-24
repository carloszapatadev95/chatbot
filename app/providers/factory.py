"""Factory: dado el nombre del provider, retorna la instancia correcta."""

from __future__ import annotations

from .base import LLMProvider
from .gemini import GeminiProvider
from .anthropic import AnthropicProvider
from .openai import OpenAIProvider
from .cohere import CohereProvider
from .ollama import OllamaProvider


_REGISTRY: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openrouter": OpenAIProvider,
    "cohere": CohereProvider,
    "ollama": OllamaProvider,
}


def provider_factory(
    provider_name: str,
    api_key: str | None,
    model_name: str,
    config: dict | None = None,
) -> LLMProvider:
    cls = _REGISTRY.get(provider_name)
    if cls is None:
        raise NotImplementedProviderException(
            f"Provider '{provider_name}' no soportado. "
            f"Disponibles: {sorted(_REGISTRY.keys())}"
        )
    return cls(api_key=api_key, model_name=model_name, config=config)


class NotImplementedProviderException(Exception):
    """Raised when an LLM provider name is not in the strategy registry."""


__all__ = [
    "LLMProvider",
    "ProviderResponse",
    "provider_factory",
    "NotImplementedProviderException",
    "GeminiProvider",
    "AnthropicProvider",
    "OpenAIProvider",
    "CohereProvider",
    "OllamaProvider",
]
