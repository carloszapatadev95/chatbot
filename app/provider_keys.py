"""Almacén y cifrado de API keys de proveedores LLM — propiedad del Agent Kit.

Fase 4b (autonomía): el Agent Kit deja de pedir las API keys al anfitrión
(``GET /internal/provider-key/{id}``) y las resuelve desde **su propia** base:

    llm_providers.api_key_encrypted

Formato en reposo (versionado para permitir rotación de esquema):

    agent:v1:<token Fernet>

- ``agent:v1:`` → cifrado con la clave propia del Agent Kit
  (``AGENT_ENCRYPTION_KEY``, Fernet = AES-128-CBC + HMAC-SHA256 autenticado).
- ``eyJ...`` (JSON base64 de Laravel) → valor legado cifrado por el anfitrión
  con ``Crypt::encryptString``; se descifra con ``LARAVEL_APP_KEY`` solo para
  permitir la migración. Se recomienda re-cifrar con ``agent:v1:``.
- Cualquier otro valor → se trata como texto plano (semillas de desarrollo).

Ningún secreto se registra en logs: solo se expone una máscara.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import psycopg

from .config import Settings
from .llm_crypto import decrypt_or_passthrough

logger = logging.getLogger(__name__)

AGENT_CIPHER_PREFIX = "agent:v1:"
CACHE_TTL_SECONDS = 300  # 5 minutos

# Cache en memoria: {provider_id: (timestamp, payload)}. Con más de una réplica
# es un cache por réplica (aceptable: solo evita lecturas repetidas de BD).
_key_cache: dict[int, tuple[float, dict[str, Any]]] = {}


# ---------------------------------------------------------------------------
# Cifrado en reposo (clave propia del Agent Kit)
# ---------------------------------------------------------------------------

def _fernet(settings: Settings):
    from cryptography.fernet import Fernet  # import perezoso

    key = (settings.agent_encryption_key or "").strip()
    if not key:
        raise RuntimeError(
            "AGENT_ENCRYPTION_KEY no configurada: no se pueden cifrar API keys. "
            "Genera una con: python -c \"from cryptography.fernet import Fernet; "
            "print(Fernet.generate_key().decode())\""
        )
    return Fernet(key.encode("utf-8"))


def encrypt_secret(plain: str, settings: Settings) -> str:
    """Cifra un secreto con la clave propia del Agent Kit (prefijo ``agent:v1:``)."""
    token = _fernet(settings).encrypt(plain.encode("utf-8")).decode("ascii")
    return f"{AGENT_CIPHER_PREFIX}{token}"


def decrypt_secret(value: str | None, settings: Settings) -> str | None:
    """Descifra un secreto almacenado, sea del Agent Kit o legado del anfitrión.

    Fail-open: ante cualquier error devuelve ``None`` (nunca rompe un turno).
    """
    if not value:
        return None
    raw = value.strip()

    if raw.startswith(AGENT_CIPHER_PREFIX):
        token = raw[len(AGENT_CIPHER_PREFIX):]
        if not settings.agent_encryption_key:
            logger.warning("API key agent:v1 presente pero AGENT_ENCRYPTION_KEY ausente")
            return None
        try:
            from cryptography.fernet import Fernet, InvalidToken

            return Fernet(settings.agent_encryption_key.encode("utf-8")).decrypt(
                token.encode("ascii")
            ).decode("utf-8")
        except Exception as exc:  # InvalidToken u otros
            logger.warning("No se pudo descifrar API key agent:v1: %s", exc)
            return None

    # Legado: cifrado por el anfitrión (Laravel Crypt) o texto plano.
    return decrypt_or_passthrough(raw)


def mask_secret(plain: str | None) -> str:
    """Máscara segura para exponer en API/logs (nunca el secreto completo)."""
    if not plain:
        return ""
    if len(plain) <= 4:
        return "••••"
    return f"••••{plain[-4:]}"


# ---------------------------------------------------------------------------
# Resolución de la key de un proveedor desde la BD del Agent Kit
# ---------------------------------------------------------------------------

def _payload_from_row(row: dict[str, Any], settings: Settings) -> dict[str, Any]:
    api_key = decrypt_secret(row.get("api_key_encrypted"), settings)
    return {
        "provider_id": row.get("id"),
        "provider": row.get("name"),
        "api_key": api_key,
        "config": row.get("config") or {},
        "is_active": bool(row.get("is_active", True)),
    }


async def resolve_provider_key(
    conn: psycopg.AsyncConnection,
    provider_id: int | None,
    settings: Settings,
    *,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Devuelve ``{provider_id, provider, api_key, config, is_active}`` o ``None``.

    Siempre desde la BD propia del Agent Kit; sin HTTP al anfitrión.
    """
    if provider_id is None:
        return None

    now = time.time()
    if use_cache:
        cached = _key_cache.get(provider_id)
        if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
            return cached[1]

    try:
        cur = await conn.execute(
            "SELECT id, name, api_key_encrypted, config, is_active "
            "FROM llm_providers WHERE id = %s",
            (provider_id,),
        )
        row = await cur.fetchone()
    except Exception as exc:
        logger.warning("resolve_provider_key falló para provider %s: %s", provider_id, exc)
        return None

    if not row:
        return None

    payload = _payload_from_row(dict(row), settings)
    if use_cache:
        _key_cache[provider_id] = (now, payload)
    return payload


def invalidate_key_cache(provider_id: int | None = None) -> None:
    if provider_id is None:
        _key_cache.clear()
    else:
        _key_cache.pop(provider_id, None)


async def set_provider_key(
    conn: psycopg.AsyncConnection,
    provider_id: int,
    api_key: str,
    settings: Settings,
) -> bool:
    """Cifra y persiste la API key de un proveedor. Devuelve False si no existe."""
    encrypted = encrypt_secret(api_key, settings)
    cur = await conn.execute(
        "UPDATE llm_providers SET api_key_encrypted = %s WHERE id = %s "
        "RETURNING id",
        (encrypted, provider_id),
    )
    ok = await cur.fetchone() is not None
    invalidate_key_cache(provider_id)
    return ok
