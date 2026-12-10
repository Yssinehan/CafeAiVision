"""HTTP routes of the « Caisse » section.

``/api/pos/*`` sits behind the same bearer token as the rest of the API in production.
``/hooks/pos/{token}`` is public by design — registers cannot send our bearer — and is
authenticated by its 256-bit secret path token instead.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from typing import Any, Callable

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field as PydanticField
from starlette.concurrency import run_in_threadpool

from .analytics import effective_container, reconciliation, sales_summary
from .base import PosAuthError, PosError
from .generic import MAX_CSV_BYTES, WEBHOOK_EXAMPLE
from .mapping import CONTAINERS
from .service import PosService, zone

MAX_WEBHOOK_BYTES = 1024 * 1024
PERIODS = {'today': None, '24h': 24 * 3600, '7d': 7 * 24 * 3600, '30d': 30 * 24 * 3600}


class ConnectBody(BaseModel):
    provider: str = PydanticField(max_length=40)
    label: str = PydanticField(default='', max_length=80)
    credentials: dict[str, str] = PydanticField(default_factory=dict)


class WebhookBody(BaseModel):
    label: str = PydanticField(default='', max_length=80)


class MappingBody(BaseModel):
    product_key: str = PydanticField(max_length=200)
    container: str | None = None


def _period(name: str, tz_name: str | None, now: float) -> tuple[float, float, int]:
    """(since, until, bucket seconds) for a named period in the café's time zone."""
    if name not in PERIODS:
        raise HTTPException(400, 'Période inconnue.')
    if name == 'today':
        local = datetime.fromtimestamp(now, zone(tz_name))
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight.timestamp(), (midnight + timedelta(days=1)).timestamp(), 3600
    span = PERIODS[name]
    bucket = 3600 if span <= 24 * 3600 else 24 * 3600
    until = (now // bucket + 1) * bucket
    return until - span, until, bucket


def _user_error(exc: PosError) -> HTTPException:
    return HTTPException(422 if isinstance(exc, PosAuthError) else 400, str(exc))


def build_routers(get_service: Callable[[], PosService]) -> tuple[APIRouter, APIRouter]:
    api = APIRouter(prefix='/api/pos')
    hooks = APIRouter(prefix='/hooks/pos')

    @api.get('/providers')
    def providers() -> dict[str, Any]:
        return {'providers': get_service().providers(), 'webhook_example': WEBHOOK_EXAMPLE}

    @api.get('/connections')
    def connections() -> dict[str, Any]:
        return {'connections': get_service().store.connections()}

    @api.post('/connections', status_code=201)
    def connect(body: ConnectBody) -> dict[str, Any]:
        try:
            return {'connection': get_service().connect(body.provider, body.label, body.credentials)}
        except PosError as exc:
            raise _user_error(exc) from exc

    @api.delete('/connections/{conn_id}', status_code=204)
    def disconnect(conn_id: str) -> None:
        if not get_service().delete(conn_id):
            raise HTTPException(404, 'Connexion inconnue.')

    @api.post('/connections/{conn_id}/sync')
    def sync(conn_id: str) -> dict[str, Any]:
        try:
            return get_service().sync(conn_id)
        except LookupError as exc:
            raise HTTPException(404, 'Connexion inconnue.') from exc
        except PosError as exc:
            raise _user_error(exc) from exc

    @api.post('/webhooks', status_code=201)
    def create_webhook(body: WebhookBody) -> dict[str, Any]:
        connection, token = get_service().create_webhook(body.label)
        return {'connection': connection, 'path': f'/hooks/pos/{token}'}

    @api.post('/import')
    def import_csv(
        file: UploadFile = File(...),
        tz: str = Form(default='UTC'),
        connection_id: str = Form(default=''),
        label: str = Form(default=''),
    ) -> dict[str, Any]:
        data = file.file.read(MAX_CSV_BYTES + 1)
        try:
            return get_service().import_csv(data, tz, connection_id or None, label)
        except PosError as exc:
            raise _user_error(exc) from exc

    @api.get('/summary')
    def summary(period: str = Query('today'), tz: str = Query('UTC')) -> dict[str, Any]:
        service = get_service()
        try:
            since, until, bucket = _period(period, tz, time.time())
        except PosError as exc:
            raise _user_error(exc) from exc
        result = sales_summary(service.store.sales(since, until), since=since, until=until,
                               bucket_s=bucket, overrides=service.store.product_map())
        return {'period': period, 'since': since, 'until': until, 'bucket_s': bucket, **result}

    @api.get('/reconciliation')
    def reconcile(period: str = Query('today'), tz: str = Query('UTC'),
                  window: int = Query(300, ge=30, le=3600)) -> dict[str, Any]:
        service = get_service()
        try:
            since, until, bucket = _period(period, tz, time.time())
        except PosError as exc:
            raise _user_error(exc) from exc
        result = reconciliation(
            service.store.sales(since, until),
            service.activity.observations(since, until),
            service.activity.live_minutes(since - window, until + window),
            since=since, until=until, bucket_s=bucket, window_s=window,
            overrides=service.store.product_map(),
        )
        return {'period': period, 'since': since, 'until': until, 'bucket_s': bucket, **result}

    @api.get('/mapping')
    def mapping() -> dict[str, Any]:
        service = get_service()
        overrides = service.store.product_map()
        products = []
        for product in service.store.known_products()[:300]:
            container, source = effective_container(product['product_key'], product['product'], overrides)
            products.append({**product, 'container': container, 'source': source})
        return {'products': products, 'containers': list(CONTAINERS)}

    @api.put('/mapping')
    def set_mapping(body: MappingBody) -> dict[str, Any]:
        if body.container is not None and body.container not in CONTAINERS:
            raise HTTPException(400, 'Contenant inconnu.')
        get_service().store.set_product_container(body.product_key, body.container)
        return {'product_key': body.product_key, 'container': body.container}

    @hooks.post('/{token}')
    async def receive(token: str, request: Request, tz: str | None = Query(None)) -> dict[str, Any]:
        if len(token) < 32 or len(token) > 64:
            raise HTTPException(404, 'Introuvable.')
        length = request.headers.get('content-length', '')
        if length.isdecimal() and int(length) > MAX_WEBHOOK_BYTES:
            raise HTTPException(413, 'Corps trop volumineux (1 Mo maximum).')
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_WEBHOOK_BYTES:
                raise HTTPException(413, 'Corps trop volumineux (1 Mo maximum).')
        try:
            payload = json.loads(bytes(body) or b'null')
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, 'JSON invalide.') from exc
        service = get_service()
        try:
            accepted = await run_in_threadpool(service.ingest_webhook, token, payload, tz)
        except LookupError as exc:
            raise HTTPException(404, 'Introuvable.') from exc
        except PosError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {'accepted': accepted}

    return api, hooks
