"""Token-protected entry point for exposing the CaféVision API on the Internet.

Run with ``uvicorn cafevision.secure_api:app``. Every ``/api/`` request must
carry ``Authorization: Bearer <CAFEVISION_API_TOKEN>``; the static web interface
is public and asks for the key. The process refuses to start without a token of
at least 32 characters.
"""
from __future__ import annotations

import hmac
import os

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .api import app as api_app

TOKEN_ENV = 'CAFEVISION_API_TOKEN'
MIN_TOKEN_LENGTH = 32


def load_token() -> str:
    token = os.environ.get(TOKEN_ENV, '').strip()
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(f'{TOKEN_ENV} doit contenir au moins {MIN_TOKEN_LENGTH} caractères.')
    return token


class RequireBearerToken:
    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self.expected = f'Bearer {token}'.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] in ('http', 'websocket') and scope['path'].startswith('/api'):
            supplied = Headers(scope=scope).get('authorization', '').encode()
            if not hmac.compare_digest(supplied, self.expected):
                response = JSONResponse(
                    {'detail': 'Accès refusé.'},
                    status_code=401,
                    headers={'WWW-Authenticate': 'Bearer'},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = RequireBearerToken(api_app, load_token())
