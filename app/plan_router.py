"""Router determinista de planes de venta para tenants de servicios.

Contexto (cz-studio, 23-dic-2026): los tenants ``services`` con un catálogo de
planes dentro de ``system_prompt_override`` (p.ej. CZ Studio: Starter $50 / 25
productos, Negocio $85 / 50, Pro $130 / 100) negociaban el plan SOLO con el
LLM. Sin un estado estructurado, cada turno volvía a interpretar el mensaje
aislado: el T2 recomendaba Starter y el T3 (rubro + "coordinar demo") volvía a
listar la tabla completa y recomendaba Negocio, contradiciendo lo ya acordado.

Este módulo aporta UNA fuente de verdad para el catálogo (parseado del propio
override del tenant, sin hardcodear precios) y un estado ``selected_plan`` por
(tenant_id, conversación) persistido en la BD propia del agente, de modo que:
  - menciones de rubro o palabras como "demo" NO pisan el plan ya acordado;
  - el precio/capacidad/inclusiones se formatean SIEMPRE igual (sin variantes
    contradictorias entre turnos);
  - el aislamiento es por ``tenant_id`` + ``business_model=services`` (el
    router no se activa sin catálogo de planes en el override del tenant).

Fail-open total: si la BD no responde, la RAM de proceso sigue funcionando y el
turno nunca se rompe.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

import psycopg

from .config import Settings

logger = logging.getLogger(__name__)

# ``- Starter (starter_25): $50.00 pago único — hasta 25 productos (notas).``
_PLAN_LINE_RE = re.compile(
    r"^\s*[-•*]\s*(?P<name>[A-Za-zÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ ]{1,24}?)\s*"
    r"(?:\((?P<code>[A-Za-z0-9_]+)\))?\s*:\s*\$\s*(?P<price>[\d.,]+)\s*(?:USD\s*)?"
    r"(?:pago\s+[uú]nico\s*)?[—–-]\s*hasta\s+(?P<capacity>\d+)\s+productos?"
    r"(?:\s*\((?P<notes>[^)]*)\))?",
    re.IGNORECASE | re.MULTILINE,
)

_COUNT_RE = re.compile(
    r"(?<![\d.,])(?P<count>\d{1,5})\s*(?:"
    r"productos?|art[ií]culos?|[ií]tems?|items?|referencias?|piezas?|modelos?"
    r")\b",
    re.IGNORECASE,
)

_DEMO_RE = re.compile(
    r"\b(?:demo|demos|demostraci[oó]n|demostraciones)\b",
    re.IGNORECASE,
)

_PLAN_DECISION_RE = re.compile(
    r"\b(?:"
    r"quiero|quero|me\s+quedo|vamos\s+con|voy\s+con|avanza\w*|arranca\w*|"
    r"sigamos|empecemos|adquiri\w*|arquiri\w*|comprar|compro|contratar|"
    r"contrato|elijo|elegir|escojo|prefiero|tomo|pasamos|cambia\w*|cambiar|"
    r"mejor|decidido|decidimos|listo\s+con"
    r")\b",
    re.IGNORECASE,
)

# Decisión inequívoca (sin "mejor", que en una pregunta -"¿cuál es el mejor
# plan starter?"- es exploratoria, no una elección).
_PLAN_STRONG_DECISION_RE = re.compile(
    r"\b(?:"
    r"quiero|quero|me\s+quedo|vamos\s+con|voy\s+con|avanza\w*|arranca\w*|"
    r"sigamos|empecemos|adquiri\w*|arquiri\w*|comprar|compro|contratar|"
    r"contrato|elijo|elegir|escojo|prefiero|tomo|pasamos|cambia\w*|cambiar|"
    r"decidido|decidimos|listo\s+con"
    r")\b",
    re.IGNORECASE,
)

_PLAN_QUESTION_RE = re.compile(
    r"^\s*(?:¿|\?|"
    r"(?:qu[eé]|cu[aá]l|cu[aá]les|cu[aá]nto|cu[aá]nta|cu[aá]ntos|cu[aá]ntas|"
    r"c[oó]mo|d[oó]nde|cu[aá]ndo|mu[eé]strame|info|informaci[oó]n|detalles?|"
    r"diferencia|compar\w*|h[aá]blame|explica\w*|cu[eé]ntame)\b)",
    re.IGNORECASE,
)

_PLAN_INFO_QUERY_RE = re.compile(
    r"\b(?:ver|mu[eé]stra\w*|mostrar|conocer|saber|consultar|preguntar|"
    r"informaci[oó]n|info|detalles?|caracter[ií]sticas?|beneficios?|"
    r"interesa\w*|qu[eé]\s+incluye|qu[eé]\s+ofrece|c[oó]mo\s+funciona|"
    r"cu[aá]nto\s+(?:cuesta|vale|sale|cuestan|valen)|precio|costos?|"
    r"diferencia|compar\w*|otros?|otras?|tod[oa]s|lista\w*|opciones?|"
    r"disponibles?)\b",
    re.IGNORECASE,
)

# Verbos de cambio/compra/elección inequívocos: permiten distinguir "quiero
# ver el plan Negocio" (consulta, NO cambia) de "quiero cambiar al plan
# Negocio" (cambio explícito).
_PLAN_SWITCH_VERB_RE = re.compile(
    r"\b(?:cambia\w*|cambiar|cambio|pasa\w*|pasamos|me\s+quedo|elijo|"
    r"elegir|escojo|prefiero|contratar|contrato|adquiri\w*|comprar|compro|"
    r"llevar|llevo|tomo|vamos\s+con|voy\s+con|decidido|decidimos|"
    r"avanza\w*|arranca\w*|sigamos|empecemos|mejor)\b",
    re.IGNORECASE,
)

# Verbos que expresan CAMBIO de plan (no compra inmediata ni consulta):
# "quiero cambiar al plan Negocio" se confirma por el router (actualiza el
# plan acordado), NO dispara el handoff de compra.
_PLAN_CHANGE_VERB_RE = re.compile(
    r"\b(?:cambia\w*|cambiar|cambio|pasa\w*|pasamos)\b",
    re.IGNORECASE,
)

_PLAN_NEGATION_RE = re.compile(
    r"\b(?:no|nunca|tampoco|para\s+nada)\b[^.!?\n]{0,35}\b(?:"
    r"quiero|quero|elijo|prefiero|cambia\w*|cambiar|contratar|adquirir|"
    r"comprar|pasamos|vamos\s+con|tomar|tomo|plan)\b",
    re.IGNORECASE,
)

_PLAN_CATALOG_REQUEST_RE = re.compile(
    r"\b(?:qu[eé]|cu[aá]les|cu[aá]l|cu[aá]ntos|mu[eé]strame|muestrame|"
    r"mostrar|ver|lista\w*|listar|conocer|saber|info|informaci[oó]n|"
    r"detalles?|precios?|cu[aá]nto|cuestan|valen|otros?|otras?|tod[oa]s|"
    r"disponibles?|tienen|manejan|ofrecen|hay|dame|pasame)\b"
    r"[^.!?\n]{0,45}\b(?:plan(?:es)?|opcion(?:es)?)\b"
    r"|\b(?:plan(?:es)?|opcion(?:es)?)\b[^.!?\n]{0,45}\b(?:tienen|manejan|"
    r"ofrecen|hay|disponibles|otros?|otras?|tod[oa]s|precios?|cu[aá]nto|"
    r"cuestan|valen)\b"
    r"|\b(?:los|las)\s+(?:otros?|otras?|dem[aá]s)\s+(?:plan(?:es)?|opcion(?:es)?)\b"
    r"|^\s*(?:y\s+)?(?:los\s+|las\s+)?(?:plan(?:es)?|opcion(?:es)?)\s*(?:\?|$)"
    r"|^\s*(?:y\s+)?(?:los\s+|las\s+)?(?:otros?|otras?|dem[aá]s)"
    r"\s*(?:\?|$)"
    r"|^\s*(?:y\s+)?(?:m[aá]s\s+|otros?\s+|otras?\s+)"
    r"(?:plan(?:es)?|opcion(?:es)?)\s*(?:\?|$)",
    re.IGNORECASE,
)

_DEMO_INFO_RE = re.compile(
    r"^\s*(?:¿|\?)?\s*(?:qu[eé]\s+es|c[oó]mo\s+funciona|qu[eé]\s+incluye|"
    r"en\s+qu[eé]\s+consiste|para\s+qu[eé]\s+sirve|cu[eé]ntame\s+sobre)\b"
    r"[^\n]*\b(?:demo|demos|demostraci[oó]n|demostraciones)\b",
    re.IGNORECASE,
)

_DEMO_NEGATION_RE = re.compile(
    r"\b(?:no|sin|mejor\s+no|todav[ií]a\s+no|a[uú]n\s+no)\b"
    r"[^.!?\n]{0,24}\b(?:demo|demos|demostraci[oó]n|demostraciones)\b",
    re.IGNORECASE,
)

# Persistencia best-effort del estado (BD propia del Agent Kit).
_PLAN_STATE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_PLAN_CACHE_TTL = 30 * 24 * 60 * 60  # 30 días en RAM; la BD es la fuente durable


@dataclass(frozen=True)
class SalesPlan:
    """Plan comercial normalizado (precio/capacidad/inclusiones canónicos)."""

    key: str
    name: str
    code: str
    price_usd: float
    capacity: int
    photos_optimized: bool | None


def _strip_accent_lower(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "")
    no_marks = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return no_marks.lower()


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _strip_accent_lower(text)).strip("_")
    return slug


def _parse_price(raw: str) -> float | None:
    cleaned = (raw or "").replace(" ", "")
    # 1.250,50 (VE) o 1,250.50 (US): decide por el último separador decimal.
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        decimals = cleaned.rsplit(",", 1)[1]
        cleaned = (
            cleaned.replace(",", ".")
            if len(decimals) == 2
            else cleaned.replace(",", "")
        )
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_plan_catalog(system_prompt_override: str | None) -> list[SalesPlan]:
    """Parsea el catálogo de planes desde el prompt del tenant.

    Devuelve [] si el override no declara planes con el formato reconocible
    (``- Nombre (code): $precio pago único — hasta N productos (notas).``):
    en ese caso el router queda INACTIVO y el tenant sigue con su flujo normal.
    """
    if not system_prompt_override:
        return []

    plans: list[SalesPlan] = []
    seen: set[str] = set()
    for match in _PLAN_LINE_RE.finditer(system_prompt_override):
        name = (match.group("name") or "").strip()
        key = _slug(name)
        if not name or not key or key in seen:
            continue
        price = _parse_price(match.group("price") or "")
        try:
            capacity = int(match.group("capacity") or "0")
        except ValueError:
            capacity = 0
        if price is None or price <= 0 or capacity <= 0:
            continue
        notes = _strip_accent_lower(match.group("notes") or "")
        photos_optimized: bool | None = None
        if "optimizacion de fotos" in notes or "optimizacion de imagenes" in notes:
            if "no incluida" in notes or "sin optimizacion" in notes:
                photos_optimized = False
            elif "incluida" in notes:
                photos_optimized = True
        code = (match.group("code") or key).strip().lower()
        plans.append(
            SalesPlan(
                key=key,
                name=name,
                code=code,
                price_usd=price,
                capacity=capacity,
                photos_optimized=photos_optimized,
            )
        )
        seen.add(key)

    # Del plan más chico al más grande: el recomendador depende del orden.
    plans.sort(key=lambda p: (p.capacity, p.price_usd))
    return plans


def plan_by_key(catalog: list[SalesPlan], key: str | None) -> SalesPlan | None:
    if not key:
        return None
    target = _slug(key)
    for plan in catalog:
        if plan.key == target:
            return plan
    return None


def plan_canonical_line(plan: SalesPlan) -> str:
    """Formato ÚNICO de un plan (mismo en prompt, respuestas y transiciones)."""
    parts = [
        f"Plan {plan.name} — ${plan.price_usd:.2f} USD "
        "(pago único, sin mensualidades)",
        f"hasta {plan.capacity} productos",
    ]
    if plan.photos_optimized is True:
        parts.append("optimización de fotos incluida")
    elif plan.photos_optimized is False:
        parts.append("optimización de fotos no incluida")
    return " · ".join(parts)


def plan_reply_block(plan: SalesPlan, heading: str | None = None) -> str:
    """Ficha canónica en bullets para respuestas deterministas."""
    price = f"${plan.price_usd:.2f} USD (pago único, sin mensualidades)"
    if plan.photos_optimized is True:
        photos = "incluida"
    elif plan.photos_optimized is False:
        photos = "no incluida"
    else:
        photos = "según el plan contratado"
    lines: list[str] = []
    if heading:
        lines.append(heading)
    lines.extend(
        [
            f"• Precio: {price}",
            f"• Capacidad: hasta {plan.capacity} productos",
            f"• Optimización de fotos: {photos}",
        ]
    )
    return "\n".join(lines)


def recommend_plan_for_count(
    catalog: list[SalesPlan], count: int | None
) -> SalesPlan | None:
    """Plan más económico cuya capacidad cubra ``count`` productos.

    Si el conteo supera el plan más grande no se inventa upgrade: None (el LLM
    continúa con el caso especial/extra).
    """
    if not catalog or count is None or count <= 0:
        return None
    for plan in sorted(catalog, key=lambda p: (p.capacity, p.price_usd)):
        if plan.capacity >= count:
            return plan
    return None


def detect_product_count(message: str | None) -> int | None:
    """Extrae el conteo de productos que declara el cliente ('15 producto')."""
    if not message:
        return None
    m = _COUNT_RE.search(_strip_accent_lower(message))
    if not m:
        return None
    try:
        count = int(m.group("count"))
    except ValueError:
        return None
    if count <= 0 or count > 100000:
        return None
    return count


def _plan_named_patterns(plan: SalesPlan) -> list[re.Pattern]:
    name = re.escape(plan.name)
    patterns = [
        re.compile(rf"\bplan\s+{name}\b", re.IGNORECASE),
        re.compile(rf"\b{re.escape(plan.code)}\b", re.IGNORECASE),
    ]
    # Nombre suelto SOLO dentro de una frase de decisión ("quiero el starter",
    # "me quedo con Starter"): evita que "tengo un negocio" active Plan Negocio.
    patterns.append(
        re.compile(
            rf"\b(?:quiero|quero|me\s+quedo\s+con|vamos\s+con|voy\s+con|"
            rf"avanza\w*\s+con|arranca\w*\s+con|adquiri\w*|arquiri\w*|comprar|"
            rf"compro|contratar|contrato|elijo|escojo|prefiero|tomo|"
            rf"pasamos\s+al?|cambia\w*\s+al?|mejor)\b[^.!?]{{0,30}}\b{name}\b",
            re.IGNORECASE,
        )
    )
    # "cambiar de plan a Pro" / "pasar de plan a Negocio": exige verbo de
    # cambio + mención de 'plan' en la frase para no confundir con el rubro.
    patterns.append(
        re.compile(
            rf"\b(?:cambia\w*|cambiar|cambio|pasa\w*|pasamos)\b"
            rf"(?=[^.!?]*\bplan\b)[^.!?]{{0,35}}\b{name}\b",
            re.IGNORECASE,
        )
    )
    return patterns


_BARE_PLAN_FILLERS = {
    "plan", "el", "la", "por", "favor", "dale", "ok", "si", "de", "acuerdo",
}


def _plan_name_tokens(plan: SalesPlan) -> set[str]:
    raw = f"{plan.name} {plan.code}".replace("_", " ")
    return set(re.findall(r"[a-z0-9]+", _strip_accent_lower(raw)))


def _is_bare_plan_selection(text: str, plan: SalesPlan) -> bool:
    """'starter', 'plan Starter', 'el plan negocio' → elección directa.

    Un mensaje de seguimiento como 'y el plan negocio' NO es elección (el 'y'
    implica consulta): solo se acepta cuando quedan únicamente el nombre/código
    del plan y muletillas de confirmación.
    """
    tokens = re.findall(r"[a-z0-9]+", _strip_accent_lower(text))
    if not tokens:
        return False
    plan_tokens = _plan_name_tokens(plan)
    remaining = [
        tok for tok in tokens
        if tok not in _BARE_PLAN_FILLERS and tok not in plan_tokens
    ]
    return not remaining and any(tok in plan_tokens for tok in tokens)


def detect_explicit_plan_selection(
    message: str | None, catalog: list[SalesPlan]
) -> SalesPlan | None:
    """Detecta una ELECCIÓN/CAMBIO explícito de plan (no una consulta).

    - "quiero el plan negocio" / "quiero cambiar al plan negocio" / "me quedo
      con Starter" / "starter" → ese plan (SÍ actualiza el estado).
    - "quiero ver el plan negocio" / "¿cuánto cuesta el plan Negocio?" /
      "y el plan negocio" / "¿cuál es la diferencia entre plan starter y plan
      negocio?" → None (consulta informativa: NO debe pisar el plan acordado).
    - "no quiero el plan negocio" → None (negación).
    """
    if not message or not catalog:
        return None
    text = _strip_accent_lower(message.strip())
    if not text:
        return None
    matched: list[SalesPlan] = []
    for plan in catalog:
        if any(p.search(text) for p in _plan_named_patterns(plan)):
            matched.append(plan)
        elif _is_bare_plan_selection(text, plan):
            matched.append(plan)
    if len(matched) != 1:
        return None
    plan = matched[0]
    if _PLAN_NEGATION_RE.search(text):
        return None
    info_intent = bool(_PLAN_INFO_QUERY_RE.search(text))
    switch_verb = bool(_PLAN_SWITCH_VERB_RE.search(text))
    if info_intent and not switch_verb:
        return None
    is_question = bool(_PLAN_QUESTION_RE.search(text)) or "?" in text
    has_decision = bool(_PLAN_DECISION_RE.search(text))
    has_strong_decision = bool(_PLAN_STRONG_DECISION_RE.search(text))
    if is_question and not (has_decision and has_strong_decision):
        return None
    if has_decision:
        return plan
    # "pasar de plan a Negocio" / "pasarme al plan Pro": verbo de cambio +
    # frase explícita de plan, aunque no traiga "quiero".
    if switch_verb and re.search(
        r"\b(?:pasa\w*|cambia\w*|cambiar)\b[^.!?]{0,30}\b(?:de\s+plan|al?\s+plan)\b",
        text,
    ):
        return plan
    if _is_bare_plan_selection(text, plan):
        return plan
    return None


def is_plan_catalog_request(message: str | None) -> bool:
    """'muéstrame los otros planes', 'qué planes tienen', 'precios de planes'."""
    if not message:
        return False
    normalized = _strip_accent_lower(message).strip()
    clean = " ".join(re.sub(r"[¿?¡!.,;:]+", " ", normalized).split())
    if clean in {
        "y los otros", "los otros", "y las otras", "las otras",
        "y los demas", "los demas", "y las demas", "las demas",
    }:
        return True
    return bool(_PLAN_CATALOG_REQUEST_RE.search(normalized))


def is_plan_information_query(message: str | None) -> bool:
    """Consulta informativa sobre planes ('ver', 'precio', 'cuánto cuesta',
    'qué incluye', 'diferencia', 'muéstrame'...)."""
    if not message:
        return False
    return bool(_PLAN_INFO_QUERY_RE.search(_strip_accent_lower(message)))


def is_plan_change_request(message: str | None) -> bool:
    """Pide cambiar de plan ('cambiar', 'cámbiame', 'pasarme'...)."""
    if not message:
        return False
    return bool(_PLAN_CHANGE_VERB_RE.search(_strip_accent_lower(message)))


def _plan_key_tokens(catalog: list[SalesPlan]) -> set[str]:
    """Tokens de clave de todos los planes del catálogo (sin acentos)."""
    tokens: set[str] = set()
    for plan in catalog:
        # Código y key son tokens válidos
        tokens.add(plan.code)
        tokens.add(plan.key)
        # Nombre sin acentos también
        for part in re.findall(r"[a-z]+", _strip_accent_lower(plan.name)):
            tokens.add(part)
    return tokens


def detect_plan_mentions_in_user_text(
    message: str | None, catalog: list[SalesPlan]
) -> list[SalesPlan]:
    """Planes mencionados por el cliente en una consulta ('plan Negocio',
    'cuánto cuesta Pro', 'diferencia Starter y Negocio').

    - nombre con la palabra 'plan' o el código: siempre.
    - nombres distintivos sueltos: solo si el mensaje tiene intención informativa
      de decisión (evita falsos positivos con palabras comunes como 'pro').
    - seguimiento corto 'y Negocio?' / '¿y Pro?': sí (consulta directa).
    """
    if not message or not catalog:
        return []

    text = _strip_accent_lower(message)
    info_intent = bool(_PLAN_INFO_QUERY_RE.search(text))
    decision_intent = bool(_PLAN_DECISION_RE.search(text))
    clean = " ".join(re.sub(r"[¿?¡!.,;:]+", " ", text).split())

    # Seguimiento corto tipo "y Negocio?" / "¿y Pro?" - captura el token
    all_plan_keys = _plan_key_tokens(catalog)
    followup_match = re.fullmatch(
        r"(?:y|e|o)\s+(?:el\s+|la\s+)?(?:plan\s+)?(.+)",
        clean,
    )
    followup_key = followup_match.group(1) if followup_match else None

    matched: list[SalesPlan] = []
    for plan in catalog:
        name = plan.name
        escaped_name = re.escape(name)

        # Mención explícita con "plan"
        if re.search(rf"\bplan\s+{escaped_name}\b", message, re.IGNORECASE):
            matched.append(plan)
            continue
        if re.search(rf"\b{re.escape(plan.code)}\b", message, re.IGNORECASE):
            matched.append(plan)
            continue

        # Seguimiento corto que coincide con el key/código
        if followup_key and _slug(followup_key) == plan.key:
            matched.append(plan)
            continue

    # Para nombres sueltos, aplicar heurística general:
    # solo coincidencia directa con el nombre del plan, sin contextos comunes
    if info_intent or decision_intent:
        for plan in catalog:
            if plan in matched:
                continue
            name = plan.name
            escaped_name = re.escape(name)

            # Detectar si hay palabras comunes precediendo el nombre (falsos positivos)
            # Buscar el nombre como token independiente
            name_pattern = rf"\b{escaped_name}\b"

            # Evitar falsos positivos: no coincidir si viene precedido por sustantivos comunes
            # como "mi", "un", "una", "el", "la", "el/la + plan", etc.
            # Pero permitir si viene después de verbos de duda/consulta
            exclusion_patterns = [
                rf"\b(?:mi|un|una|el|la|nuestro|nuestra|tu|suyo)\s+{escaped_name}\b",
            ]

            excluded = any(
                re.search(p, message, re.IGNORECASE) for p in exclusion_patterns
            )

            if not excluded and re.search(name_pattern, message, re.IGNORECASE):
                matched.append(plan)

    return matched


def format_plan_catalog_reply(
    catalog: list[SalesPlan], selected: SalesPlan | None = None
) -> str:
    """Catálogo completo con el MISMO formato canónico de cada plan."""
    lines = ["Estos son nuestros planes disponibles:"]
    for plan in catalog:
        marker = (
            "  ← tu plan actual"
            if selected is not None and plan.key == selected.key
            else ""
        )
        lines.append(f"• {plan_canonical_line(plan)}{marker}")
    if selected is not None:
        lines.append(
            f"\nTu plan acordado sigue siendo *Plan {selected.name}*; "
            "no lo he cambiado."
        )
        # Sugerencia genérica usando dinámicamente otro plan del catálogo si existe
        other_plan = next((p for p in catalog if p.key != selected.key), None)
        if other_plan:
            lines.append(
                f"Si quieres cambiar de plan, dímelo explícitamente "
                f"(por ejemplo: «quiero cambiar al plan {other_plan.name}»)."
            )
        else:
            lines.append(
                "Si quieres cambiar de plan, dímelo explícitamente."
            )
    else:
        lines.append(
            "\nDime cuántos productos manejas y te recomiendo el plan ideal, "
            "o elige uno para avanzar."
        )
    return "\n".join(lines)


def format_plan_info_reply(
    plans: list[SalesPlan], selected: SalesPlan | None = None
) -> str:
    """Información canónica de uno o varios planes SIN modificar el estado."""
    unique: list[SalesPlan] = []
    seen: set[str] = set()
    for plan in plans:
        if plan.key not in seen:
            unique.append(plan)
            seen.add(plan.key)
    if not unique:
        return ""
    if len(unique) == 1:
        plan = unique[0]
        body = plan_reply_block(
            plan, heading=f"Información del *Plan {plan.name}*:"
        )
    else:
        body = "\n\n".join(
            plan_reply_block(plan, heading=f"*Plan {plan.name}*")
            for plan in unique
        )
    if selected is not None:
        if len(unique) == 1 and unique[0].key == selected.key:
            footer = (
                f"Este es tu plan acordado actual (*Plan {selected.name}*)."
            )
        else:
            footer = (
                f"Tu plan acordado sigue siendo *Plan {selected.name}*; "
                "no lo he cambiado. Si quieres cambiarlo, pídemelo explícitamente."
            )
    else:
        footer = (
            "Si quieres, dime cuántos productos manejas y te recomiendo el "
            "plan ideal, o elige uno para avanzar."
        )
    return f"{body}\n\n{footer}"


def detect_plans_mentioned_in_assistant_text(
    text: str | None, catalog: list[SalesPlan]
) -> list[SalesPlan]:
    """Planes mencionados formalmente por el asistente ('Plan Starter')."""
    if not text or not catalog:
        return []
    matched: list[SalesPlan] = []
    for plan in catalog:
        if re.search(rf"\bplan\s+{re.escape(plan.name)}\b", text, re.IGNORECASE):
            matched.append(plan)
            continue
        if re.search(rf"\b{re.escape(plan.code)}\b", text, re.IGNORECASE):
            matched.append(plan)
    return matched


def detect_assistant_selected_plan(
    text: str | None, catalog: list[SalesPlan]
) -> SalesPlan | None:
    """Plan recomendado por una respuesta del asistente.

    Solo cuando la respuesta menciona UN único plan (p.ej. T2: "el plan ideal
    es nuestro Plan Starter"): una tabla con varios planes no selecciona nada.
    """
    mentioned = detect_plans_mentioned_in_assistant_text(text, catalog)
    return mentioned[0] if len(mentioned) == 1 else None


def derive_plan_from_context(
    context: list[dict] | None, catalog: list[SalesPlan]
) -> SalesPlan | None:
    """Recupera el plan acordado desde el historial reciente (auto-sanación).

    Recorre las respuestas del asistente de la más reciente a la más vieja:
      - una respuesta con UN plan (recomendación/confirmación) → ese plan;
      - una respuesta con VARIOS planes (tabla reabierta) → corta en None;
      - respuestas sin planes (saludos, etc.) → sigue buscando.
    """
    if not context or not catalog:
        return None
    for item in reversed(context):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").lower()
        if role not in ("assistant", "model"):
            continue
        text = item.get("content")
        if not isinstance(text, str) or not text.strip():
            continue
        mentioned = detect_plans_mentioned_in_assistant_text(text, catalog)
        if len(mentioned) == 1:
            return mentioned[0]
        if len(mentioned) > 1:
            return None
    return None


def is_demo_request(message: str | None) -> bool:
    return bool(message and _DEMO_RE.search(message))


def is_demo_followup(message: str | None) -> bool:
    """Pedido de demo con un plan ya acordado ('coordinar demo', 'demo', ...).

    Cualquier mención de demo sirve salvo negación explícita ('no quiero demo')
    o pregunta informativa ('¿qué es la demo?'): esas no coordinan nada y
    siguen el flujo normal con el plan intacto.
    """
    if not is_demo_request(message):
        return False
    text = message or ""
    if _DEMO_NEGATION_RE.search(text) or _DEMO_INFO_RE.search(text):
        return False
    return True


def is_selected_plan_purchase(
    message: str | None, selected_plan: SalesPlan | None
) -> bool:
    """Aceptación/compra del plan ya seleccionado ('quiero adquirir el starter').

    Exige verbo de compra + referencia al plan (nombre/código/palabra 'plan')
    y excluye mensajes de demo para no robar el flujo de coordinación.
    """
    if not message or not selected_plan or is_demo_request(message):
        return False
    text = _strip_accent_lower(message.strip())
    if is_plan_rejection(text):
        return False
    if is_plan_information_query(text) or is_plan_change_request(text):
        return False
    if not _PLAN_DECISION_RE.search(text):
        return False
    if re.search(r"\bplan\b", text, re.IGNORECASE):
        return True
    return bool(re.search(rf"\b{re.escape(selected_plan.name)}\b", text, re.IGNORECASE))


def is_plan_rejection(message: str | None) -> bool:
    """'no quiero el plan Negocio', 'mejor no cambiar de plan'..."""
    if not message:
        return False
    return bool(_PLAN_NEGATION_RE.search(_strip_accent_lower(message)))


def build_plan_state_prompt_section(plan: SalesPlan) -> str:
    """Bloque VINCULANTE para la cola volátil del system prompt (no cacheado)."""
    return (
        "\n\nPLAN_STATE (ESTADO VINCULANTE — PRIORIDAD ABSOLUTA):\n"
        f"El cliente ya tiene acordado/recomendado este plan: {plan_canonical_line(plan)}.\n"
        "- MANTÉN este plan durante toda la conversación. PROHIBIDO volver a "
        "mostrar la tabla de planes por iniciativa propia, recomendar otro plan "
        "o subir de plan si el cliente menciona su rubro, productos o pide una demo.\n"
        "- Si el cliente menciona su rubro o pide coordinar una demo, confirma "
        "que se mantiene SU plan ya acordado y avanza a coordinar la demo o la "
        "implementación; no reabras la comparación de planes.\n"
        "- Si el cliente pide explícitamente VER otros planes o pregunta cuánto "
        "cuesta/incluye otro plan, responde esa consulta con información "
        "correcta SIN cambiar el plan acordado y aclara que su plan sigue "
        "siendo el ya acordado. Solo cámbialo si pide explícitamente cambiarlo, "
        "contratarlo o declarar más productos de los que cubre su plan actual.\n"
        "- Usa EXACTAMENTE estas cifras e inclusiones para ese plan; no las "
        "reformules con otros precios ni capacidades."
    )


# ---------------------------------------------------------------------------
# Persistencia por (tenant_id, conversation_key) en la BD propia del agente
# ---------------------------------------------------------------------------
async def _db_load_plan_key(
    dsn: str, tenant_id: str, conversation_key: str
) -> str | None:
    if not dsn or not tenant_id or not conversation_key:
        return None
    async with await psycopg.AsyncConnection.connect(
        dsn, connect_timeout=2
    ) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT plan_key FROM conversation_plan_states "
                "WHERE tenant_id = %s AND conversation_key = %s LIMIT 1",
                (tenant_id, conversation_key),
            )
            row = await cur.fetchone()
    if not row:
        return None
    value = row[0] if isinstance(row, (tuple, list)) else row.get("plan_key")
    return str(value) if value else None


async def _db_persist_plan_key(
    dsn: str, tenant_id: str, conversation_key: str, plan_key: str
) -> None:
    if not dsn or not tenant_id or not conversation_key or not plan_key:
        return
    async with await psycopg.AsyncConnection.connect(
        dsn, connect_timeout=2, autocommit=True
    ) as conn:
        await conn.execute(
            "INSERT INTO conversation_plan_states "
            "(tenant_id, conversation_key, plan_key, updated_at) "
            "VALUES (%s, %s, %s, now()) "
            "ON CONFLICT (tenant_id, conversation_key) DO UPDATE SET "
            "plan_key = EXCLUDED.plan_key, updated_at = now()",
            (tenant_id, conversation_key, plan_key),
        )


def clear_plan_state_cache(tenant_id: str | None = None, conversation_key: str | None = None) -> None:
    """Limpia la RAM de planes (tests / mantenimiento). Sin args limpia todo."""
    if tenant_id is None and conversation_key is None:
        _PLAN_STATE_CACHE.clear()
        return
    _PLAN_STATE_CACHE.pop((tenant_id or "", conversation_key or ""), None)


async def load_selected_plan_key(
    tenant_id: str,
    conversation_key: str | None,
    settings: Settings,
) -> str | None:
    if not tenant_id or not conversation_key:
        return None
    cache_key = (tenant_id, conversation_key)
    cached = _PLAN_STATE_CACHE.get(cache_key)
    now = time.time()
    if cached:
        if now - float(cached.get("ts") or 0) <= _PLAN_CACHE_TTL:
            return cached.get("plan_key")
        _PLAN_STATE_CACHE.pop(cache_key, None)
    try:
        plan_key = await _db_load_plan_key(
            getattr(settings, "db_dsn", ""), tenant_id, conversation_key
        )
    except Exception as exc:
        logger.debug(
            "plan_state load falló (fail-open) tenant=%s conv=%s: %s",
            tenant_id, conversation_key, exc,
        )
        return None
    if plan_key:
        _PLAN_STATE_CACHE[cache_key] = {"plan_key": plan_key, "ts": now}
    return plan_key


async def persist_selected_plan_key(
    tenant_id: str,
    conversation_key: str | None,
    plan_key: str,
    settings: Settings,
) -> None:
    """Guarda el plan elegido en RAM y en la BD propia (best-effort)."""
    if not tenant_id or not conversation_key or not plan_key:
        return
    _PLAN_STATE_CACHE[(tenant_id, conversation_key)] = {
        "plan_key": plan_key,
        "ts": time.time(),
    }
    try:
        await _db_persist_plan_key(
            getattr(settings, "db_dsn", ""), tenant_id, conversation_key, plan_key
        )
    except Exception as exc:
        logger.debug(
            "plan_state persist falló (fail-open) tenant=%s conv=%s: %s",
            tenant_id, conversation_key, exc,
        )


def plan_conversation_key(
    conversation_id: str | None, customer_phone: str | None
) -> str | None:
    """Clave estable de conversación (conversation_id manda; fallback teléfono)."""
    if conversation_id and str(conversation_id).strip():
        return str(conversation_id).strip()[:200]
    digits = re.sub(r"\D+", "", customer_phone or "")
    return f"phone:{digits}" if digits else None
