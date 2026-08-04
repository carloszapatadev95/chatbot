"""Decryption helper for Laravel-encrypted API keys.

Laravel's `Crypt::encryptString($plain)` returns base64-encoded JSON with:
- `iv` (base64)
- `value` (base64 ciphertext, AES-256-CBC + PKCS7)
- `mac` (HMAC-SHA256 over iv+value)
- `tag` (always "LaravelEncryptedValue")

We use the `cryptography` package to perform AES-256-CBC decryption using
the application key derived from `LARAVEL_APP_KEY` (env var, format
"base64:...") shared between Laravel and the agent container.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def _decode_laravel_app_key(app_key: str) -> bytes:
    """Decode the Laravel APP_KEY.

    Format: "base64:XXXXXXXX..." where XXXXX is the actual key bytes.
    Returns 32 bytes suitable for AES-256.
    """
    if app_key.startswith("base64:"):
        key_bytes = base64.b64decode(app_key[len("base64:"):])
    else:
        key_bytes = app_key.encode("utf-8")

    if len(key_bytes) == 0:
        raise ValueError("Empty Laravel APP_KEY")

    # Laravel derives keys using hash('sha256', secret) when not exactly 32/16 bytes.
    if len(key_bytes) not in (16, 32):
        key_bytes = hashlib.sha256(key_bytes).digest()

    return key_bytes


def decrypt_laravel_value(ciphertext_b64: str, app_key: str | None = None) -> Optional[str]:
    """Decrypt a value that was encrypted with Laravel's Crypt::encryptString.

    Returns None on any error (Bad padding, malformed payload, missing key).
    """
    if not ciphertext_b64:
        return None

    try:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives import padding
    except ImportError:  # pragma: no cover
        logger.error("cryptography package not installed; pip install cryptography")
        return None

    key = app_key or os.getenv("LARAVEL_APP_KEY", "")
    if not key:
        return None

    try:
        key_bytes = _decode_laravel_app_key(key)

        raw = base64.b64decode(ciphertext_b64)
        payload = json.loads(raw.decode("utf-8"))

        if payload.get("tag") != "LaravelEncryptedValue":
            return None

        iv = base64.b64decode(payload["iv"])
        ct = base64.b64decode(payload["value"])
        mac = base64.b64decode(payload["mac"])

        # Verify HMAC-SHA256 over iv + value using derived MAC key.
        mac_key = hmac.new(key_bytes, b"", hashlib.sha256).digest()
        # Laravel uses the app key as both cipher+mac key directly; the mac
        # here is HMAC(key, iv+value) with the raw key bytes. Most installs
        # use 32 bytes, then they hash once for mac subkey:
        expected = hmac.new(key_bytes, iv + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected):
            return None

        cipher = Cipher(algorithms.AES(key_bytes), modes.CBC(iv))
        decryptor = cipher.decryptor()
        padded = decryptor.update(ct) + decryptor.finalize()

        unpadder = padding.PKCS7(128).unpadder()
        plain = unpadder.update(padded) + unpadder.finalize()

        return plain.decode("utf-8")
    except Exception as exc:
        logger.warning("decrypt_laravel_value failed: %s", exc)
        return None


def decrypt_or_passthrough(value: str | None, app_key: str | None = None) -> str | None:
    """Try to decrypt as Laravel encrypted value; if it looks like plain text,
    return as-is (for tests and seeding of unencrypted values).
    """
    if not value:
        return None

    try:
        # JSON detect
        if not value.startswith("eyJ"):
            return value
        return decrypt_laravel_value(value, app_key)
    except Exception:
        return value
