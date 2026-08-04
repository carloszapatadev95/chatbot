from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .deps import get_settings

_bearer = HTTPBearer(auto_error=False)


async def verify_agent_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> str:
    if not settings.agent_api_token:
        raise HTTPException(status_code=503, detail="AGENT_API_TOKEN not configured")
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer token missing")
    if credentials.credentials != settings.agent_api_token:
        raise HTTPException(status_code=401, detail="Invalid AGENT_API_TOKEN")
    return credentials.credentials
