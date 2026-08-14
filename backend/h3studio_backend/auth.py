from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Query, Request, WebSocket, status


def _matches(expected: str, supplied: str | None) -> bool:
    return bool(supplied) and hmac.compare_digest(expected, supplied)


def require_bearer(request: Request, authorization: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.token
    supplied = None
    if authorization:
        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() == "bearer":
            supplied = credential.strip()
    if not _matches(expected, supplied):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_query_token(request: Request, token: str | None = Query(default=None)) -> None:
    if not _matches(request.app.state.settings.token, token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid media token",
        )


async def authenticate_websocket(websocket: WebSocket) -> bool:
    expected = websocket.app.state.settings.token
    supplied = websocket.query_params.get("token")
    if not supplied:
        authorization = websocket.headers.get("authorization", "")
        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() == "bearer":
            supplied = credential.strip()
    if not _matches(expected, supplied):
        await websocket.close(code=4401, reason="missing or invalid bearer token")
        return False
    return True
