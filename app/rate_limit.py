"""Rate limit en memoria para los endpoints del agente.

Por qué existe: el AGENT_API_TOKEN es la única barrera de /chat y con él se
consumen tokens de LLM (dinero). Sin límite, un token filtrado permite
consumo ilimitado. El tráfico REAL de WhatsApp está acotado por el throttle
del webhook de Laravel (60/min) — los límites de acá dan margen ≥2x sobre
ese tope para campañas (200 personas escribiendo en 10 min ≈ 20/min).

Diseño:
  - Ventana deslizante en memoria (timestamps por clave). El agente es un
    proceso único en Render; un restart reinicia contadores (aceptable: el
    objetivo es frenar abuso sostenido, no ser un contador contable).
  - Límites por clase de ruta (env-configurables): /chat, /embed, /config,
    y el resto de rutas protegidas comparten un tope general.
  - Tope de claves rastreadas (anti-DoS del propio limiter).
"""
from __future__ import annotations

import os
import time
from collections import deque

# Límites por minuto (env-configurables). El bucket es POR CLASE DE RUTA
# compartido entre todos los tenants (el /chat lleva el tenant en el body, no
# distinguible sin leerlo) — por eso los defaults son generosos: 3-10 tenants
# con tráfico real de WhatsApp + embeds + reintentos deben caber holgado.
# El webhook de WhatsApp en Laravel (throttle 60/min) acota el tráfico real.
# Calibración 21-dic: 120/min compartidos agotaban la ventana con 3 tenants
# activos y los /chat legítimos recibían 429 ("problemas técnicos").
_RATE_LIMITS = {
    "chat": int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "600")),
    "embed": int(os.getenv("RATE_LIMIT_EMBED_PER_MIN", "600")),
    "config": int(os.getenv("RATE_LIMIT_CONFIG_PER_MIN", "60")),
    "default": int(os.getenv("RATE_LIMIT_DEFAULT_PER_MIN", "600")),
}
_WINDOW_SECONDS = 60.0
# Anti-DoS del limiter: no rastrear más de 5.000 claves simultáneas.
_MAX_TRACKED_KEYS = 5_000

_hits: dict[str, deque[float]] = {}


def _classify(path: str) -> str:
    if path.startswith("/chat"):
        return "chat"
    if path.startswith("/embed"):
        return "embed"
    if path.startswith("/config"):
        return "config"
    return "default"


def limit_for(path: str) -> int:
    return _RATE_LIMITS.get(_classify(path), _RATE_LIMITS["default"])


def check(path: str) -> tuple[bool, int, int]:
    """Ventana deslizante por clase de ruta.

    Devuelve (allowed, remaining, retry_after_seconds). `remaining` cuenta los
    intentos que quedan en la ventana actual (0 cuando fue rechazado).
    """
    key = _classify(path)
    limit = _RATE_LIMITS.get(key, _RATE_LIMITS["default"])
    now = time.monotonic()

    if len(_hits) > _MAX_TRACKED_KEYS:
        # Anti-DoS del limiter: descartar claves sin hits frescos.
        stale = [k for k, q in _hits.items() if not q or now - q[-1] > _WINDOW_SECONDS]
        for k in stale:
            _hits.pop(k, None)
        if len(_hits) > _MAX_TRACKED_KEYS:
            _hits.clear()

    q = _hits.setdefault(key, deque())
    while q and now - q[0] > _WINDOW_SECONDS:
        q.popleft()

    if len(q) >= limit:
        retry_after = int(_WINDOW_SECONDS - (now - q[0])) + 1
        return False, 0, max(retry_after, 1)

    q.append(now)
    return True, limit - len(q), 0
