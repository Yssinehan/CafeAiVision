from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters.square import SquareConnector
from cafevision.pos.base import MAX_PAGES, HttpRequest, HttpResponse, PosAuthError, PosError

TOKEN = 'EAAAsecret-token-123'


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


def money(amount: int, currency: str = 'EUR') -> dict:
    return {'amount': amount, 'currency': currency}


LOCATIONS = {'locations': [{'id': 'L1', 'name': 'Comptoir'}, {'id': 'L2', 'name': 'Terrasse'}]}

ORDERS_PAGE_1 = {
    'orders': [
        {
            'id': 'ORD-1',
            'location_id': 'L1',
            'state': 'COMPLETED',
            'created_at': '2026-12-09T08:59:00Z',
            'closed_at': '2026-12-09T09:00:00.000Z',
            'total_money': money(560),
            'line_items': [
                {
                    'uid': 'a',
                    'name': 'Espresso',
                    'variation_name': 'Regular',
                    'quantity': '2',
                    'base_price_money': money(150),
                    'total_money': money(300),
                },
                {
                    'uid': 'b',
                    'name': 'Café',
                    'variation_name': 'Grand',
                    'quantity': '1',
                    'base_price_money': money(260),
                    'total_money': money(260),
                },
            ],
        },
        {
            'id': 'ORD-2',
            'state': 'CANCELED',
            'closed_at': '2026-12-09T09:10:00Z',
            'line_items': [{'name': 'Thé', 'quantity': '1', 'base_price_money': money(200), 'total_money': money(200)}],
        },
    ],
    'cursor': 'next-page',
}
ORDERS_PAGE_2 = {
    'orders': [
        {
            # Return order created by a refund: only `returns`, amounts positive.
            'id': 'RET-1',
            'state': 'COMPLETED',
            'closed_at': '2026-12-09T09:30:00Z',
            'returns': [
                {
                    'source_order_id': 'ORD-1',
                    'return_line_items': [
                        {
                            'name': 'Café',
                            'variation_name': 'Grand',
                            'quantity': '1',
                            'base_price_money': money(260),
                            'total_money': money(260),
                        }
                    ],
                }
            ],
        },
        {
            # Exchange: new sale line + returned line in the same order.
            'id': 'EXC-1',
            'state': 'COMPLETED',
            'closed_at': '2026-12-09T10:00:00Z',
            'line_items': [{'name': 'Croissant', 'quantity': '1', 'base_price_money': money(120), 'total_money': money(120)}],
            'returns': [
                {
                    'return_line_items': [
                        {'name': 'Muffin', 'quantity': '1.5', 'base_price_money': money(200), 'total_money': money(300)}
                    ]
                }
            ],
        },
    ],
}


def test_fetch_sales_paginates_and_normalises_lines():
    http = FakeHttp((200, LOCATIONS), (200, ORDERS_PAGE_1), (200, ORDERS_PAGE_2))
    connector = SquareConnector({'access_token': TOKEN}, http=http)

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.status) for l in lines] == [
        ('ORD-1', 0, 'Espresso', 2.0, 'paid'),
        ('ORD-1', 1, 'Café Grand', 1.0, 'paid'),
        ('ORD-2', 0, 'Thé', 1.0, 'cancelled'),
        ('RET-1', 0, 'Café Grand', 1.0, 'refunded'),
        ('EXC-1', 0, 'Croissant', 1.0, 'paid'),
        ('EXC-1', 1, 'Muffin', 1.5, 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    # Cents → euros.
    assert (lines[0].unit_price, lines[0].total, lines[0].currency) == (1.5, 3.0, 'EUR')
    assert (lines[1].unit_price, lines[1].total) == (2.6, 2.6)
    assert lines[5].total == 3.0


def test_requests_use_bearer_version_and_search_body():
    http = FakeHttp((200, LOCATIONS), (200, ORDERS_PAGE_1), (200, ORDERS_PAGE_2))
    connector = SquareConnector({'access_token': TOKEN}, http=http)
    list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    locations, first, second = http.requests
    assert (locations.method, locations.url) == ('GET', 'https://connect.squareup.com/v2/locations')
    for request in http.requests:
        assert request.headers['Authorization'] == f'Bearer {TOKEN}'
        assert request.headers['Square-Version']
    assert (first.method, first.url) == ('POST', 'https://connect.squareup.com/v2/orders/search')
    body = first.json_body
    assert body['location_ids'] == ['L1', 'L2']
    assert 'cursor' not in body
    assert body['query']['filter']['date_time_filter'] == {
        'closed_at': {'start_at': '2026-12-09T00:00:00.000Z', 'end_at': '2026-12-10T00:00:00.000Z'}
    }
    assert body['query']['filter']['state_filter'] == {'states': ['COMPLETED', 'CANCELED']}
    assert body['query']['sort'] == {'sort_field': 'CLOSED_AT', 'sort_order': 'ASC'}
    # Next page: same query, plus the cursor.
    assert second.json_body['cursor'] == 'next-page'
    assert second.json_body['query'] == body['query']
    assert second.json_body['location_ids'] == ['L1', 'L2']


def test_more_than_ten_locations_are_searched_in_batches():
    many = {'locations': [{'id': f'L{i}'} for i in range(12)]}
    http = FakeHttp((200, many), (200, {'orders': []}), (200, {}))
    connector = SquareConnector({'access_token': TOKEN}, http=http)
    assert list(connector.fetch_sales(0, 10)) == []
    assert http.requests[1].json_body['location_ids'] == [f'L{i}' for i in range(10)]
    assert http.requests[2].json_body['location_ids'] == ['L10', 'L11']


def test_end_bound_is_exclusive_and_out_of_window_orders_dropped():
    page = {
        'orders': [
            {'id': 'A', 'state': 'COMPLETED', 'closed_at': '2026-12-10T00:00:00Z',
             'line_items': [{'name': 'X', 'quantity': '1'}]},
            {'id': 'B', 'state': 'COMPLETED', 'closed_at': '2026-12-08T23:59:59Z',
             'line_items': [{'name': 'Y', 'quantity': '1'}]},
            {'id': 'C', 'state': 'COMPLETED', 'closed_at': '2026-12-09T00:00:00Z',
             'line_items': [{'name': 'Z', 'quantity': '1'}]},
        ]
    }
    http = FakeHttp((200, LOCATIONS), (200, page))
    connector = SquareConnector({'access_token': TOKEN}, http=http)
    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert [l.external_id for l in lines] == ['C']


def test_zero_and_three_decimal_currencies():
    page = {
        'orders': [
            {'id': 'JP', 'state': 'COMPLETED', 'closed_at': '2026-12-09T01:00:00Z',
             'line_items': [{'name': 'Matcha', 'quantity': '1', 'base_price_money': money(450, 'JPY'),
                             'total_money': money(450, 'JPY')}]},
            {'id': 'KW', 'state': 'COMPLETED', 'closed_at': '2026-12-09T02:00:00Z',
             'line_items': [{'name': 'Qahwa', 'quantity': '1', 'base_price_money': money(1250, 'KWD'),
                             'total_money': money(1250, 'KWD')}]},
        ]
    }
    http = FakeHttp((200, LOCATIONS), (200, page))
    lines = list(SquareConnector({'access_token': TOKEN}, http=http).fetch_sales(
        ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert [(l.total, l.currency) for l in lines] == [(450.0, 'JPY'), (1.25, 'KWD')]


def test_pagination_is_bounded():
    looping = {'orders': [], 'cursor': 'again'}
    http = FakeHttp((200, LOCATIONS), *[(200, looping)] * (MAX_PAGES + 1))
    connector = SquareConnector({'access_token': TOKEN}, http=http)
    with pytest.raises(PosError, match='trop de pages'):
        list(connector.fetch_sales(0, 10))
    assert len(http.requests) == MAX_PAGES + 1  # 1 locations call + MAX_PAGES searches.


def test_rejected_token_raises_auth_error_without_leaking_it():
    body = {'errors': [{'category': 'AUTHENTICATION_ERROR', 'code': 'UNAUTHORIZED', 'detail': 'bad'}]}
    connector = SquareConnector({'access_token': TOKEN}, http=FakeHttp((401, body)))
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert TOKEN not in str(error.value)


def test_errors_in_payload_raise_without_leaking_token():
    http = FakeHttp((200, LOCATIONS), (200, {'errors': [{'category': 'INVALID_REQUEST_ERROR', 'code': 'BAD_REQUEST'}]}))
    connector = SquareConnector({'access_token': TOKEN}, http=http)
    with pytest.raises(PosError) as error:
        list(connector.fetch_sales(0, 10))
    assert 'BAD_REQUEST' in str(error.value)
    assert TOKEN not in str(error.value)


def test_test_returns_business_name():
    http = FakeHttp((200, {'merchant': [{'id': 'M1', 'business_name': 'Café du Port', 'country': 'FR'}]}))
    assert SquareConnector({'access_token': TOKEN}, http=http).test() == 'Café du Port'
    request = http.requests[0]
    assert (request.method, request.url) == ('GET', 'https://connect.squareup.com/v2/merchants')
    assert request.headers['Authorization'] == f'Bearer {TOKEN}'


def test_no_location_is_reported_in_french():
    connector = SquareConnector({'access_token': TOKEN}, http=FakeHttp((200, {'locations': []})))
    with pytest.raises(PosError, match='Aucun point de vente'):
        list(connector.fetch_sales(0, 10))


@pytest.mark.parametrize('bad', ['abc', 'EAAA token with spaces', 'EAAAabcdef\r\nX-Evil: 1'])
def test_malformed_token_rejected_without_echo(bad):
    with pytest.raises(PosError) as error:
        SquareConnector({'access_token': bad}, http=FakeHttp())
    assert bad.strip() not in str(error.value)


def test_missing_token_rejected():
    with pytest.raises(PosError, match='Champ requis'):
        SquareConnector({'access_token': '  '}, http=FakeHttp())


def test_exchange_order_from_official_docs_example():
    # Shape copied from developer.squareup.com/docs/orders-api/order-returns-exchanges.
    page = {
        'orders': [
            {
                'id': '9MuB7WhEuxpuHtzbdrDqXIkeV',
                'state': 'COMPLETED',
                'closed_at': '2026-12-09T11:00:00.123Z',
                'line_items': [{
                    'uid': 'u1', 'name': 'Lavender candle', 'variation_name': 'Lavender candle (small)',
                    'quantity': '1', 'item_type': 'ITEM',
                    'base_price_money': money(1000, 'USD'), 'total_money': money(1250, 'USD'),
                }],
                'returns': [{
                    'source_order_id': '3V83oQoa3XDu90I5AW5wkUkeV',
                    'return_line_items': [{
                        'uid': 'u2', 'name': 'Lavender candle', 'variation_name': 'Lavender candle (Large)',
                        'quantity': '1', 'item_type': 'ITEM',
                        'base_price_money': money(1500, 'USD'), 'total_money': money(1875, 'USD'),
                    }],
                }],
                'return_amounts': {'total_money': money(1875, 'USD')},
                'net_amounts': {'total_money': money(-625, 'USD')},
                'refunds': [{'amount_money': money(625, 'USD'), 'status': 'APPROVED'}],
            }
        ]
    }
    http = FakeHttp((200, LOCATIONS), (200, page))
    lines = list(SquareConnector({'access_token': TOKEN}, http=http).fetch_sales(
        ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert [(l.line_no, l.product, l.unit_price, l.total, l.currency, l.status) for l in lines] == [
        (0, 'Lavender candle (small)', 10.0, 12.5, 'USD', 'paid'),
        (1, 'Lavender candle (Large)', 15.0, 18.75, 'USD', 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T11:00:00.123000')
