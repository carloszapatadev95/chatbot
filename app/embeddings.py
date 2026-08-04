from __future__ import annotations

import logging

import google.generativeai as genai

from .config import Settings

logger = logging.getLogger(__name__)


async def generate_embedding(
    text: str,
    settings: Settings,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[float]:
    genai.configure(api_key=settings.gemini_api_key)

    result = await genai.embed_content_async(
        model=f"models/{settings.gemini_embedding_model}",
        content=text,
        task_type=task_type,
        output_dimensionality=768,
    )

    return result["embedding"]
