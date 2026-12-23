"""Request dependencies."""
from __future__ import annotations

import secrets
from typing import Annotated, Iterator

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from backend.errors import ApiError


def state(request: Request):
    return request.app.state


def session(request: Request) -> Iterator[Session]:
    with request.app.state.db.session() as s:
        yield s


def require_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    key = request.app.state.settings.api_key
    if key and not (x_api_key and secrets.compare_digest(key.encode(), x_api_key.encode())):
        raise ApiError(401, "UNAUTHORISED", "a valid X-API-Key header is required")


State = Annotated[object, Depends(state)]
DB = Annotated[Session, Depends(session)]
