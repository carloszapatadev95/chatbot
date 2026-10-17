"""Normalización de texto para el matching de FAQs (KB del Agent Kit).

CASO-10 / D5: en WhatsApp casi nadie escribe con tildes ni signos de apertura
(«¿cuál es el horario de atención?» llega como "cual es tu horario de
atencion"). Sin normalizar, esas variantes caían por debajo del umbral
semántico (evidencia real 2026-10-17: sim=0.786 < 0.85) y terminaban pagando
LLM por una respuesta que la KB tiene literal.

Esta normalización se aplica en LOS DOS LADOS del matching:

- **Documentos** (importador): `scripts/faq_import_worker.py` embedea la
  pregunta NORMALIZADA, así el espacio vectorial es consistente con las
  queries.
- **Queries** (`app/agent.py::_try_faq_rag`): el mensaje del cliente se
  normaliza tanto para el pre-check difuso de texto (gratis, sin embedding)
  como para el embedding semántico.

Reglas: casefold → quitar diacríticos (NFD, tildes) → puntuación fuera →
espacios colapsados. Determinista y sin dependencias.
"""

from __future__ import annotations

import re
import unicodedata

# Todo lo que no sea letra/dígito (incluido _ y emojis) se vuelve espacio.
_PUNCT_RE = re.compile(r"[^\w\s]|_")
_WS_RE = re.compile(r"\s+")


def normalize_faq_text(text: str | None) -> str:
    """Normaliza un texto para comparación de FAQs.

    >>> normalize_faq_text("¿Cuál es el horario de atención?")
    'cual es el horario de atencion'
    >>> normalize_faq_text("  HACEN   envíos a domicilio??  ")
    'hacen envios a domicilio'
    """
    if not text:
        return ""
    # 1) minúsculas robustas (casefold maneja ß, ﬁ, etc.)
    lowered = text.casefold()
    # 2) descomponer y eliminar marcas diacríticas (tildes, diéresis)
    decomposed = unicodedata.normalize("NFD", lowered)
    no_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    # 3) puntuación (¿?¡!,.;:()"'…) fuera — el «¿» inicial es clave en español
    no_punct = _PUNCT_RE.sub(" ", no_accents)
    # 4) espacios colapsados
    return _WS_RE.sub(" ", no_punct).strip()


__all__ = ["normalize_faq_text"]
