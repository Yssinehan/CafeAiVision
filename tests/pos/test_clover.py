from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters import clover as clover_module
from cafevision.pos.adapters.clover import CloverConnector
from cafevision.pos.base import HttpRequest, HttpResponse, PosAuthError, PosError

MID = '7R56PZ0Z0EAB1'


def ts(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def ms(text: str) -> int:
    return int(ts(text) * 1000)


class FakeHttp:
    """Serves queued responses and records every request."""

    def __init__(self, *responses: tuple[int, object]):
        self.responses = list(responses)
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        status, body = self.responses.pop(0)
        return HttpResponse(status, {}, json.dumps(body).encode())


def make(http, **extra) -> CloverConnector:
    return CloverConnector({'api_token': 'secret-token', 'merchant_id': MID, **extra}, http=http)


PAID_ORDER = {
    'id': 'ORDER1',
    'currency': 'EUR',
    'createdTime': ms('2026-12-09T09:00:00'),
    'clientCreatedTime': ms('2026-12-09T08:59:58'),
    'paymentState': 'PAID',
    'state': 'locked',
    'total': 650,
    'lineItems': {'elements': [
        {'id': 'L1', 'name': 'Espresso', 'price': 150},
        {'id': 'L2', 'name': 'Café', 'price': 200,
         'modifications': {'elements': [{'id': 'M1', 'name': 'Grand', 'amount': 50}]}},
        {'id': 'L3', 'name': 'Café en grains', 'price': 2000, 'unitQty': 250},
        {'id': 'L4', 'name': 'Muffin', 'price': '300', 'refunded': True},
    ]},
}
REFUNDED_ORDER = {
    'id': 'ORDER2', 'currency': 'EUR', 'createdTime': ms('2026-12-09T10:00:00'),
    'paymentState': 'REFUNDED',
    'lineItems': {'elements': [{'name': 'Coca', 'price': 250}]},
}
OPEN_ORDER = {
    'id': 'ORDER3', 'currency': 'EUR', 'createdTime': ms('2026-12-09T11:00:00'),
    'paymentState': 'OPEN', 'state': 'open',
    'lineItems': {'elements': [{'name': 'Thé', 'price': 180}]},
}
DELETED_ORDER = {
    'id': 'ORDER4', 'currency': 'EUR', 'createdTime': ms('2026-12-09T12:00:00'),
    'deletedTimestamp': ms('2026-12-09T12:05:00'), 'paymentState': 'OPEN',
    'lineItems': {'elements': [{'name': 'Bagel', 'price': 400}]},
}
OUT_OF_RANGE = {
    'id': 'ORDER5', 'currency': 'EUR', 'createdTime': ms('2026-12-10T00:00:00'),
    'paymentState': 'PAID', 'lineItems': {'elements': [{'name': 'Late', 'price': 100}]},
}


def test_fetch_sales_paginates_and_normalises_lines(monkeypatch):
    monkeypatch.setattr(clover_module, 'PAGE_SIZE', 2)
    http = FakeHttp(
        (200, {'elements': [PAID_ORDER, REFUNDED_ORDER], 'href': '...'}),
        (200, {'elements': [OPEN_ORDER, DELETED_ORDER]}),
        (200, {'elements': [OUT_OF_RANGE]}),
    )
    lines = list(make(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('ORDER1', 0, 'Espresso', 1.0, 1.5, 1.5, 'paid'),
        ('ORDER1', 1, 'Café Grand', 1.0, 2.5, 2.5, 'paid'),
        ('ORDER1', 2, 'Café en grains', 0.25, 20.0, 5.0, 'paid'),
        ('ORDER1', 3, 'Muffin', 1.0, 3.0, 3.0, 'refunded'),
        ('ORDER2', 0, 'Coca', 1.0, 2.5, 2.5, 'refunded'),
        ('ORDER3', 0, 'Thé', 1.0, 1.8, 1.8, 'open'),
        ('ORDER4', 0, 'Bagel', 1.0, 4.0, 4.0, 'cancelled'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    assert lines[0].currency == 'EUR'

    first, second, third = http.requests
    assert first.url == f'https://api.clover.com/v3/merchants/{MID}/orders'
    assert first.headers == {'Authorization': 'Bearer secret-token'}
    assert first.params['filter'] == [
        f'createdTime>={ms("2026-12-09T00:00:00")}',
        f'createdTime<{ms("2026-12-10T00:00:00")}',
    ]
    assert first.params['expand'] == 'lineItems,lineItems.modifications'
    assert (first.params['offset'], first.params['limit']) == (0, 2)
    assert second.params['offset'] == 2
    assert third.params['offset'] == 4
    query = first.full_url()
    assert 'filter=createdTime%3E%3D' in query and query.count('filter=') == 2
    assert 'expand=lineItems%2ClineItems.modifications' in query


def test_long_ranges_are_split_into_windows_under_90_days():
    http = FakeHttp((200, {'elements': []}), (200, {'elements': []}))
    since, until = ts('2026-01-01T00:00:00'), ts('2026-05-01T00:00:00')  # 120 days
    assert list(make(http).fetch_sales(since, until)) == []
    assert len(http.requests) == 2
    boundary = int((since + 89 * 86400) * 1000)
    assert http.requests[0].params['filter'] == [f'createdTime>={int(since * 1000)}', f'createdTime<{boundary}']
    assert http.requests[1].params['filter'] == [f'createdTime>={boundary}', f'createdTime<{int(until * 1000)}']


def test_sub_millisecond_bounds_keep_server_and_client_filters_consistent():
    since = ts('2026-12-09T00:00:00') + 0.0004  # 0.4 ms after midnight
    until = ts('2026-12-10T00:00:00') + 0.0004
    at_until_ms = {'id': 'EDGE', 'createdTime': ms('2026-12-10T00:00:00'), 'paymentState': 'PAID',
                   'lineItems': {'elements': [{'name': 'Edge', 'price': 100}]}}
    at_since_ms = dict(at_until_ms, id='EARLY', createdTime=ms('2026-12-09T00:00:00'))
    http = FakeHttp((200, {'elements': [at_since_ms, at_until_ms]}))
    lines = list(make(http).fetch_sales(since, until))
    # createdTime == midnight is before ``since`` (excluded); midnight next day is before ``until``.
    assert [l.external_id for l in lines] == ['EDGE']
    assert http.requests[0].params['filter'] == [
        f'createdTime>={ms("2026-12-09T00:00:00") + 1}',
        f'createdTime<{ms("2026-12-10T00:00:00") + 1}',
    ]


def test_deleted_order_wins_over_line_refund_flag():
    order = dict(DELETED_ORDER, lineItems={'elements': [{'name': 'Bagel', 'price': 400, 'refunded': True}]})
    lines = list(make(FakeHttp((200, {'elements': [order]}))).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert lines[0].status == 'cancelled'


def test_partially_refunded_order_marks_only_refunded_lines():
    order = {'id': 'P1', 'currency': 'USD', 'createdTime': ms('2026-12-09T09:00:00'),
             'paymentState': 'PARTIALLY_REFUNDED', 'state': 'locked',
             'lineItems': {'elements': [{'id': 'A', 'name': 'Latte', 'price': 450},
                                        {'id': 'B', 'name': 'Scone', 'price': 300, 'refunded': True}]}}
    lines = list(make(FakeHttp((200, {'elements': [order]}))).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert [(l.product, l.status, l.currency) for l in lines] == [('Latte', 'paid', 'USD'), ('Scone', 'refunded', 'USD')]


def test_zero_decimal_currency_is_not_divided():
    order = {'id': 'J1', 'currency': 'jpy', 'createdTime': ms('2026-12-09T09:00:00'), 'paymentState': 'PAID',
             'lineItems': {'elements': [{'name': 'Matcha', 'price': 500}]}}
    lines = list(make(FakeHttp((200, {'elements': [order]}))).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert (lines[0].unit_price, lines[0].currency) == (500.0, 'JPY')


def test_legacy_order_without_payment_state_uses_state():
    order = {'id': 'O', 'createdTime': ms('2026-12-09T09:00:00'), 'state': 'locked',
             'lineItems': [{'name': 'Latte', 'price': 350}]}
    lines = list(make(FakeHttp((200, {'elements': [order]}))).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert (lines[0].status, lines[0].currency, lines[0].unit_price) == ('paid', None, 3.5)


def test_pagination_is_bounded(monkeypatch):
    monkeypatch.setattr(clover_module, 'PAGE_SIZE', 1)
    monkeypatch.setattr(clover_module, 'MAX_PAGES', 3)
    http = FakeHttp(*[(200, {'elements': [PAID_ORDER]})] * 3)
    with pytest.raises(PosError, match='trop de pages'):
        list(make(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert len(http.requests) == 3


def test_rejected_token_raises_auth_error_without_leaking_it():
    connector = make(FakeHttp((401, {'message': '401 Unauthorized'})))
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert 'secret-token' not in str(error.value)


def test_test_returns_merchant_name_and_uses_region_host():
    http = FakeHttp((200, {'id': MID, 'name': 'Café du Port'}))
    assert make(http, region='eu').test() == 'Café du Port'
    assert http.requests[0].url == f'https://api.eu.clover.com/v3/merchants/{MID}'
    assert http.requests[0].headers['Authorization'] == 'Bearer secret-token'


@pytest.mark.parametrize('region, host', [
    ('', 'https://api.clover.com'),
    ('LA', 'https://api.la.clover.com'),
    ('sandbox', 'https://apisandbox.dev.clover.com'),
])
def test_region_selects_fixed_host(region, host):
    assert make(FakeHttp(), region=region).base_url == host


@pytest.mark.parametrize('region', ['evil.example.com', 'https://api.clover.com.evil.io', 'asia'])
def test_unknown_region_is_rejected(region):
    with pytest.raises(PosError, match='Région'):
        make(FakeHttp(), region=region)


@pytest.mark.parametrize('merchant_id', ['../../admin', 'ABC', '7R56PZ0Z0EAB1/orders', '7R56PZ0Z0EAB1?x=1', 'a' * 14])
def test_invalid_merchant_id_is_rejected(merchant_id):
    with pytest.raises(PosError, match='Identifiant marchand'):
        CloverConnector({'api_token': 't', 'merchant_id': merchant_id}, http=FakeHttp())


def test_lowercase_merchant_id_is_normalised():
    connector = CloverConnector({'api_token': 't', 'merchant_id': MID.lower()}, http=FakeHttp())
    assert connector.merchant_id == MID


def test_missing_token_is_reported():
    with pytest.raises(PosError, match='Jeton API'):
        CloverConnector({'merchant_id': MID}, http=FakeHttp())
