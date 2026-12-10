from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters.lightspeed_x import LightspeedXConnector, normalize_prefix
from cafevision.pos.base import MAX_PAGES, HttpRequest, HttpResponse, PosAuthError, PosError

BASE = 'https://moncafe.retail.lightspeed.app/api/2026-10'
RETAILER = {'data': {'name': 'Café du Port', 'domain_prefix': 'moncafe', 'currency': {'code': 'eur'}}}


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
        return HttpResponse(status, {}, json.dumps(body).encode())


def connector(http: FakeHttp, prefix: str = 'moncafe') -> LightspeedXConnector:
    return LightspeedXConnector({'domain_prefix': prefix, 'personal_token': 'secret-token'}, http=http)


SEARCH_PAGE_1 = {
    'data': [
        {
            'id': 'sale-1',
            'date': '2026-12-09T09:00:00Z',
            'state': 'closed',
            'line_items': [
                {
                    'quantity': 2,
                    'product': {'id': 'p-1', 'name': 'Espresso'},
                    'pricing': {'price': 1.25, 'total': 2.5},
                    'tax': {'amount': 0.25, 'total': 0.5},
                },
                {
                    'quantity': 1,
                    'product': {'id': 'p-2', 'name': 'Café', 'variant_name': 'Grand'},
                    'pricing': {'price': '3.0', 'total': '3.0'},
                    'tax': {'amount': '0', 'total': '0'},
                },
            ],
        },
        {
            'id': 'sale-2',
            'date': '2026-12-09T10:00:00Z',
            'state': 'parked',
            'line_items': [{'quantity': 1, 'product': {'name': 'Thé'}, 'pricing': {'price': 2, 'total': 2}}],
        },
    ],
    'total_count': 4,
    'page_info': {'has_next_page': True, 'end_cursor': None},
    'version': {'min': 1, 'max': 2},
}
SEARCH_PAGE_2 = {
    'data': [
        {
            'id': 'sale-3',
            'date': '2026-12-09T11:00:00Z',
            'state': 'closed',
            'return': {'is_return': True, 'original_sale_id': 'sale-1'},
            'line_items': [
                {
                    'quantity': -1,
                    'product': {'name': 'Espresso'},
                    'pricing': {'price': 1.25, 'total': -1.25},
                    'tax': {'amount': 0.25, 'total': -0.25},
                    'return': {'is_return': True, 'reason': None},
                }
            ],
        },
        {
            'id': 'sale-4',
            'date': '2026-12-09T12:00:00Z',
            'state': 'voided',
            'line_items': [{'quantity': 1, 'product': {'name': 'Croissant'}, 'pricing': {'price': 1.8, 'total': 1.8}}],
        },
        {  # Outside the requested window: dropped client-side.
            'id': 'sale-5',
            'date': '2026-12-10T00:00:00Z',
            'state': 'closed',
            'line_items': [{'quantity': 1, 'product': {'name': 'Muffin'}, 'pricing': {'price': 2, 'total': 2}}],
        },
    ],
    'total_count': 5,
    'page_info': {'has_next_page': False},
}


def test_fetch_sales_paginates_and_normalises_lines():
    http = FakeHttp((200, RETAILER), (200, SEARCH_PAGE_1), (200, SEARCH_PAGE_2))

    lines = list(connector(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('sale-1', 0, 'Espresso', 2.0, 1.5, 3.0, 'paid'),
        ('sale-1', 1, 'Café Grand', 1.0, 3.0, 3.0, 'paid'),
        ('sale-2', 0, 'Thé', 1.0, 2.0, 2.0, 'open'),
        ('sale-3', 0, 'Espresso', 1.0, 1.5, 1.5, 'refunded'),
        ('sale-4', 0, 'Croissant', 1.0, 1.8, 1.8, 'cancelled'),
    ]
    assert {l.currency for l in lines} == {'EUR'}
    assert lines[0].ts == ts('2026-12-09T09:00:00')

    retailer, first, second = http.requests
    assert retailer.url == f'{BASE}/retailer'
    assert first.url == f'{BASE}/search'
    assert first.headers['Authorization'] == 'Bearer secret-token'
    assert first.params == {
        'type': 'sales',
        'date_from': '2026-12-09T00:00:00Z',
        'date_to': '2026-12-10T00:00:00Z',
        'page_size': 500,
        'offset': 0,
    }
    assert second.params['offset'] == 2


def test_legacy_shape_and_product_lookup():
    legacy = {
        'data': [
            {
                'id': 'sale-9',
                'sale_date': '2026-12-09 08:30:00',
                'status': 'ONACCOUNT_CLOSED',
                'line_items': [
                    {'product_id': '0adfd74a-1234-11e9-abcd-0a1b2c3d4e5f', 'quantity': 3, 'price': 2.0,
                     'price_total': 6.0, 'tax': 0.4, 'tax_total': 1.2, 'is_return': False},
                    {'product_id': '0adfd74a-1234-11e9-abcd-0a1b2c3d4e5f', 'quantity': -1, 'price': 2.0,
                     'price_total': -2.0, 'tax': 0.4, 'tax_total': -0.4, 'is_return': True},
                ],
            }
        ],
        'page_info': {'has_next_page': False},
    }
    http = FakeHttp(
        (200, RETAILER),
        (200, legacy),
        (200, {'data': {'id': '0adfd74a-1234-11e9-abcd-0a1b2c3d4e5f', 'variant_name': 'Latte / Grand'}}),
    )

    lines = list(connector(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('Latte / Grand', 3.0, 2.4, 7.2, 'paid'),
        ('Latte / Grand', 1.0, 2.4, 2.4, 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T08:30:00')
    assert http.requests[2].url == f'{BASE}/products/0adfd74a-1234-11e9-abcd-0a1b2c3d4e5f'
    assert len(http.requests) == 3  # Product names are cached.


def test_long_periods_are_split_into_windows():
    empty = {'data': [], 'page_info': {'has_next_page': False}}
    http = FakeHttp((200, RETAILER), (200, empty), (200, empty))

    list(connector(http).fetch_sales(ts('2026-01-01T00:00:00'), ts('2026-02-15T00:00:00')))

    first, second = http.requests[1:]
    assert first.params['date_from'] == '2026-01-01T00:00:00Z'
    assert first.params['date_to'] == '2026-02-01T00:00:00Z'
    assert second.params['date_from'] == '2026-02-01T00:00:00Z'
    assert second.params['date_to'] == '2026-02-15T00:00:00Z'


def test_pagination_is_bounded():
    page = {'data': [{'id': 'x', 'date': '2026-12-09T09:00:00Z', 'state': 'closed', 'line_items': []}],
            'page_info': {'has_next_page': True}}
    http = FakeHttp((200, RETAILER), *[(200, page)] * MAX_PAGES)
    with pytest.raises(PosError, match='trop de pages'):
        list(connector(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))


def test_search_rejection_gives_french_error():
    http = FakeHttp((200, RETAILER), (400, {'error': 'window too large'}))
    with pytest.raises(PosError, match='refusé la recherche'):
        list(connector(http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))


def test_rejected_token_raises_auth_error_without_leaking_it():
    http = FakeHttp((401, {'error': 'unauthorized'}))
    with pytest.raises(PosAuthError) as error:
        connector(http).test()
    assert 'secret-token' not in str(error.value)


def test_test_returns_retailer_name():
    http = FakeHttp((200, RETAILER))
    assert connector(http).test() == 'Café du Port'
    assert http.requests[0].url == f'{BASE}/retailer'
    assert http.requests[0].headers == {'Authorization': 'Bearer secret-token'}


@pytest.mark.parametrize(
    'raw',
    ['moncafe', 'MonCafe', ' moncafe.retail.lightspeed.app ', 'https://moncafe.retail.lightspeed.app/setup',
     'moncafe.vendhq.com'],
)
def test_prefix_normalisation(raw):
    assert normalize_prefix(raw) == 'moncafe'


@pytest.mark.parametrize(
    'raw',
    ['http://moncafe.retail.lightspeed.app', 'evil.com', 'moncafe.retail.lightspeed.app.evil.com',
     '169.254.169.254', 'a@b', 'moncafe/../x', '-moncafe', 'mon_cafe', 'https://evil.com/moncafe.retail.lightspeed.app'],
)
def test_prefix_rejects_foreign_hosts(raw):
    with pytest.raises(PosError):
        normalize_prefix(raw)


def test_invalid_prefix_is_refused_before_any_call():
    http = FakeHttp()
    with pytest.raises(PosError):
        connector(http, prefix='evil.example.com')
    assert http.requests == []
