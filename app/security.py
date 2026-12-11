from __future__ import annotations

import hmac

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .deps import get_settings
from .rate_limit import check

_bearer = HTTPBearer(auto_error=False)


async def verify_agent_token(
    request: Request,
    response: Response,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> str:
    if not settings.agent_api_token:
        raise HTTPException(status_code=503, detail="AGENT_API_TOKEN not configured")
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer token missing")
    # Comparación en tiempo constante (anti timing-attack; hallazgo 1.2 del
    # plan correctivo) + rate limit por clase de ruta (hallazgo 1.1).
    if not hmac.compare_digest(credentials.credentials, settings.agent_api_token):
        raise HTTPException(status_code=401, detail="Invalid AGENT_API_TOKEN")

    allowed, remaining, retry_after = check(request.url.path)
    response.headers["X-RateLimit-Limit"] = str(limit_header_value(request.url.path))
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Retry later.",
            headers={"Retry-After": str(retry_after)},
        )
    return credentials.credentials


def limit_header_value(path: str) -> int:
    from .rate_limit import limit_for

    return limit_for(path)
