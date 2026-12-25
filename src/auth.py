import secrets
from typing import Annotated, Optional

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader
from src.dependencies import SettingsDep

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(settings: SettingsDep, api_key: Annotated[Optional[str], Security(api_key_header)] = None) -> None:
    """Reject the request unless it carries the configured API key. Does nothing when no key is configured."""
    if not settings.api_key:
        return
    if not api_key or not secrets.compare_digest(api_key.encode(), settings.api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
