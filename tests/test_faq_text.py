"""D5 — Normalización de texto para matching de FAQs (app/faq_text.py).

El caso dominante de WhatsApp: casi nadie tilda ni pone «¿». La normalización
debe volver equivalentes "¿Cuál es el horario de atención?" y
"cual es tu horario de atencion" en los DOS lados del matching (documentos
del importador y queries del agente).
"""

from __future__ import annotations

from app.faq_text import normalize_faq_text


def test_quita_tildes_signos_y_puntuacion():
    assert (
        normalize_faq_text("¿Cuál es el horario de atención?")
        == "cual es el horario de atencion"
    )


def test_casefold_y_espacios_colapsados():
    assert (
        normalize_faq_text("  HACEN   envíos a domicilio??  ")
        == "hacen envios a domicilio"
    )


def test_signos_de_apertura_espanoles():
    assert normalize_faq_text("¡¿Dónde están?!") == "donde estan"


def test_vacio_y_none():
    assert normalize_faq_text("") == ""
    assert normalize_faq_text(None) == ""


def test_numeros_se_conservan_colon_fuera():
    # "9:00" → "9 00": la puntuación se elimina en AMBOS lados, así que la
    # comparación sigue siendo consistente.
    assert normalize_faq_text("¿Atienden de 9:00 am a 6:00 pm?") == "atienden de 9 00 am a 6 00 pm"


def test_equivalencia_sin_tildes_caso_real():
    """El caso real de WhatsApp: mismas palabras, distinta escritura."""
    a = normalize_faq_text("¿Cuál es el horario de atención?")
    b = normalize_faq_text("cual es tu horario de atencion")
    # No son idénticas ("el" vs "tu"), pero el difflib del pre-check las
    # captura con ratio ~0.93 ≥ 0.85 (ver tests/test_faq_rag.py).
    from difflib import SequenceMatcher

    assert SequenceMatcher(None, a, b).ratio() >= 0.85
