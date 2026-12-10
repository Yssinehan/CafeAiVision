from __future__ import annotations

import json
import urllib.parse
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters import shopify
from cafevision.pos.adapters.shopify import API_VERSION, ShopifyConnector, normalize_shop
from cafevision.pos.base import HttpRequest, HttpResponse, PosAuthError, PosError


def ts(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


class FakeHttp:
    """Serves queued responses and records every request."""

    def __init__(self, *responses: tuple[int, object]):
        self.responses = list(responses)
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        status, body = self.responses.pop(0)
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        return HttpResponse(status, {}, raw)


TOKEN_CREDS = {'shop': 'cafe-du-port.myshopify.com', 'access_token': 'shpat_secret'}
DAY = (ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00'))


def money(amount: str, currency: str = 'EUR') -> dict:
    return {'shopMoney': {'amount': amount, 'currencyCode': currency}}


def line(title, qty, unit, total, *, variant=None, current=None) -> dict:
    return {
        'title': title,
        'variantTitle': variant,
        'quantity': qty,
        'currentQuantity': qty if current is None else current,
        'originalUnitPriceSet': money(unit),
        'discountedTotalSet': money(total),
    }


def order(oid, processed, items, *, financial='PAID', cancelled=None, test=False, more_lines=None) -> dict:
    return {
        'id': f'gid://shopify/Order/{oid}',
        'name': f'#{oid}',
        'processedAt': processed,
        'createdAt': processed,
        'cancelledAt': cancelled,
        'test': test,
        'sourceName': 'pos',
        'displayFinancialStatus': financial,
        'currencyCode': 'EUR',
        'lineItems': {
            'pageInfo': {'hasNextPage': more_lines is not None, 'endCursor': more_lines},
            'nodes': items,
        },
    }


def orders_page(nodes, cursor=None) -> dict:
    return {'data': {'orders': {'pageInfo': {'hasNextPage': cursor is not None, 'endCursor': cursor}, 'nodes': nodes}}}


def test_fetch_sales_paginates_and_sends_token_header_and_date_filter():
    http = FakeHttp(
        (200, orders_page([order(1001, '2026-12-09T09:00:00Z', [line('Espresso', 2, '1.50', '3.00')])], 'c1')),
        (200, orders_page([order(1002, '2026-12-09T10:00:00Z', [line('Thé', 1, '2.80', '2.80')])])),
    )
    connector = ShopifyConnector(TOKEN_CREDS, http=http)

    lines = list(connector.fetch_sales(*DAY))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.status) for l in lines] == [
        ('1001', 0, 'Espresso', 2.0, 'paid'),
        ('1002', 0, 'Thé', 1.0, 'paid'),
    ]
    first, second = http.requests
    assert first.method == 'POST'
    assert first.url == f'https://cafe-du-port.myshopify.com/admin/api/{API_VERSION}/graphql.json'
    assert first.headers == {'X-Shopify-Access-Token': 'shpat_secret'}
    variables = first.json_body['variables']
    assert variables['query'] == (
        "processed_at:>='2026-12-09T00:00:00Z' AND processed_at:<'2026-12-10T00:00:00Z'"
    )
    assert variables['first'] == shopify.PAGE_SIZE and variables['after'] is None
    assert 'sortKey: PROCESSED_AT' in first.json_body['query']
    assert second.json_body['variables']['after'] == 'c1'


def test_normalises_money_variants_refunds_cancellations_and_open_orders():
    nodes = [
        order(
            2001,
            '2026-12-09T08:15:30Z',
            [
                line('Café', 2, '3.50', '6.30', variant='Grand'),
                line('Croissant', 1, '1.20', '1.20', variant='Default Title'),
                line('Jus', 1, '4.00', '4.00', current=0),
                line('Cookie', 4, '2.00', '8.00', current=3),
            ],
            financial='PARTIALLY_REFUNDED',
        ),
        order(2002, '2026-12-09T09:00:00Z', [line('Latte', 1, '4.50', '4.50')], financial='REFUNDED'),
        order(2003, '2026-12-09T09:30:00Z', [line('Mocha', 1, '5.00', '5.00', current=0)],
              cancelled='2026-12-09T09:31:00Z'),
        order(2004, '2026-12-09T10:00:00Z', [line('Cappuccino', 1, '4.00', '4.00')], financial='PENDING'),
        order(2005, '2026-12-09T10:30:00Z', [line('Test', 1, '1.00', '1.00')], test=True),
        order(2006, '2026-12-10T00:00:00Z', [line('Demain', 1, '1.00', '1.00')]),  # outside window
    ]
    connector = ShopifyConnector(TOKEN_CREDS, http=FakeHttp((200, orders_page(nodes))))

    lines = list(connector.fetch_sales(*DAY))

    summary = [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines]
    assert summary == [
        ('2001', 0, 'Café Grand', 2.0, 3.5, 6.3, 'paid'),
        ('2001', 1, 'Croissant', 1.0, 1.2, 1.2, 'paid'),
        ('2001', 2, 'Jus', 1.0, 4.0, 4.0, 'refunded'),
        ('2001', 3, 'Cookie', 3.0, 2.0, 6.0, 'paid'),
        ('2002', 0, 'Latte', 1.0, 4.5, 4.5, 'refunded'),
        ('2003', 0, 'Mocha', 1.0, 5.0, 5.0, 'cancelled'),
        ('2004', 0, 'Cappuccino', 1.0, 4.0, 4.0, 'open'),
    ]
    assert lines[0].ts == ts('2026-12-09T08:15:30')
    assert all(l.currency == 'EUR' for l in lines)
    assert all(isinstance(l.unit_price, float) for l in lines)


def test_fetches_remaining_line_items_of_a_long_order():
    first_lines = [line(f'Article {i}', 1, '1.00', '1.00') for i in range(2)]
    http = FakeHttp(
        (200, orders_page([order(3001, '2026-12-09T12:00:00Z', first_lines, more_lines='l1')])),
        (200, {'data': {'order': {'lineItems': {
            'pageInfo': {'hasNextPage': False, 'endCursor': 'l2'},
            'nodes': [line('Article 2', 1, '1.00', '1.00')],
        }}}}),
    )
    lines = list(ShopifyConnector(TOKEN_CREDS, http=http).fetch_sales(*DAY))

    assert [(l.line_no, l.product) for l in lines] == [(0, 'Article 0'), (1, 'Article 1'), (2, 'Article 2')]
    assert http.requests[1].json_body['variables'] == {
        'id': 'gid://shopify/Order/3001', 'first': shopify.EXTRA_LINE_PAGE_SIZE, 'after': 'l1',
    }


def test_source_filter_is_added_to_the_search_query():
    http = FakeHttp((200, orders_page([])))
    connector = ShopifyConnector({**TOKEN_CREDS, 'source': 'POS'}, http=http)
    assert list(connector.fetch_sales(*DAY)) == []
    assert http.requests[0].json_body['variables']['query'].endswith(' AND source_name:pos')


def test_invalid_source_is_rejected():
    with pytest.raises(PosError):
        ShopifyConnector({**TOKEN_CREDS, 'source': "pos' OR test:true"}, http=FakeHttp())


def test_client_credentials_grant_then_cached_token():
    http = FakeHttp(
        (200, {'access_token': 'temp-token', 'scope': 'read_orders', 'expires_in': 86399}),
        (200, {'data': {'shop': {'name': 'Café du Port', 'myshopifyDomain': 'cafe-du-port.myshopify.com'}}}),
        (200, orders_page([])),
    )
    connector = ShopifyConnector(
        {'shop': 'cafe-du-port', 'client_id': 'cid', 'client_secret': 'csecret'}, http=http
    )

    assert connector.test() == 'Café du Port'
    assert list(connector.fetch_sales(*DAY)) == []

    token_request, shop_request, orders_request = http.requests
    assert token_request.method == 'POST'
    assert token_request.url == 'https://cafe-du-port.myshopify.com/admin/oauth/access_token'
    assert token_request.form == {'grant_type': 'client_credentials', 'client_id': 'cid', 'client_secret': 'csecret'}
    assert shop_request.headers['X-Shopify-Access-Token'] == 'temp-token'
    assert orders_request.headers['X-Shopify-Access-Token'] == 'temp-token'  # no second token call


def test_rejected_token_raises_auth_error_without_leaking_it():
    connector = ShopifyConnector(TOKEN_CREDS, http=FakeHttp((401, {'errors': '[API] Invalid API key'})))
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert 'shpat_secret' not in str(error.value)


@pytest.mark.parametrize(
    'status, body, expected',
    [
        (400, {'error': 'shop_not_permitted'}, 'organisation'),
        (400, b'<html>application_cannot_be_found</html>', 'Client ID'),
        (400, {'error': 'app_not_installed'}, 'installée'),
        (401, {'error': 'invalid_client'}, 'refusé'),
    ],
)
def test_client_credentials_errors_are_french_and_do_not_leak_secret(status, body, expected):
    connector = ShopifyConnector(
        {'shop': 'cafe-du-port', 'client_id': 'cid', 'client_secret': 'csecret'}, http=FakeHttp((status, body))
    )
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert expected in str(error.value)
    assert 'csecret' not in str(error.value)


def test_missing_scope_is_reported_as_auth_error():
    body = {'errors': [{'message': 'Access denied for orders field.', 'extensions': {'code': 'ACCESS_DENIED'}}]}
    with pytest.raises(PosAuthError, match='read_orders'):
        list(ShopifyConnector(TOKEN_CREDS, http=FakeHttp((200, body))).fetch_sales(*DAY))


def test_throttled_query_is_retried(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(ShopifyConnector, '_sleep', staticmethod(waits.append))
    throttled = {'errors': [{'message': 'Throttled', 'extensions': {'code': 'THROTTLED'}}]}
    http = FakeHttp((200, throttled), (200, orders_page([order(4001, '2026-12-09T09:00:00Z', [line('Eau', 1, '1.00', '1.00')])])))

    lines = list(ShopifyConnector(TOKEN_CREDS, http=http).fetch_sales(*DAY))

    assert [l.product for l in lines] == ['Eau']
    assert waits == [shopify.THROTTLE_WAIT_S]


def test_pagination_is_bounded(monkeypatch):
    monkeypatch.setattr(shopify, 'MAX_PAGES', 2)
    http = FakeHttp((200, orders_page([], 'a')), (200, orders_page([], 'b')))
    with pytest.raises(PosError, match='trop de pages'):
        list(ShopifyConnector(TOKEN_CREDS, http=http).fetch_sales(*DAY))


@pytest.mark.parametrize(
    'value',
    ['cafe-du-port', 'Cafe-Du-Port.myshopify.com', 'https://cafe-du-port.myshopify.com/',
     'https://admin.shopify.com/store/cafe-du-port'],
)
def test_shop_domain_forms_are_normalised(value):
    assert normalize_shop(value) == 'cafe-du-port.myshopify.com'


@pytest.mark.parametrize(
    'value',
    ['http://cafe.myshopify.com', 'evil.com', 'cafe.myshopify.com.evil.com', 'a.b.myshopify.com',
     'user@cafe.myshopify.com', '169.254.169.254', 'cafe.myshopify.com:8443', 'cafe.myshopify.com/x',
     '-cafe.myshopify.com', 'localhost:8000', 'https://127.0.0.1/', 'café.myshopify.com', ''],
)
def test_invalid_shop_domains_are_rejected(value):
    with pytest.raises(PosError):
        ShopifyConnector({'shop': value or ' ', 'access_token': 't'}, http=FakeHttp())


def test_requires_token_or_client_credentials():
    with pytest.raises(PosError, match='Client ID'):
        ShopifyConnector({'shop': 'cafe', 'client_id': 'cid'}, http=FakeHttp())


def test_describe_marks_secrets():
    fields = {f['key']: f for f in ShopifyConnector.describe()['fields']}
    assert fields['client_secret']['secret'] and fields['access_token']['secret']
    assert not fields['shop']['secret'] and not fields['source']['secret']
    assert urllib.parse.urlsplit(ShopifyConnector.docs_url).scheme == 'https'


def test_bare_handle_always_stays_under_myshopify():
    assert normalize_shop('localhost') == 'localhost.myshopify.com'
