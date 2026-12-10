from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters.loyverse import LoyverseConnector
from cafevision.pos.base import HttpRequest, HttpResponse, PosAuthError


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


RECEIPT_PAGE_1 = {
    'receipts': [
        {
            'receipt_number': '1-1001',
            'receipt_type': 'SALE',
            'created_at': '2026-12-09T09:00:05.000Z',
            'receipt_date': '2026-12-09T09:00:00.000Z',
            'cancelled_at': None,
            'line_items': [
                {'item_name': 'Espresso', 'variant_name': None, 'quantity': 2, 'price': 1.5, 'total_money': 3.0},
                {'item_name': 'Jus', 'variant_name': 'Orange', 'quantity': 1, 'price': 3.0, 'total_money': 3.0},
            ],
        }
    ],
    'cursor': 'next-page',
}
RECEIPT_PAGE_2 = {
    'receipts': [
        {
            'receipt_number': '1-1002',
            'receipt_type': 'REFUND',
            'created_at': '2026-12-09T09:30:00.000Z',
            'line_items': [{'item_name': 'Coca', 'quantity': 1, 'price': 2.5, 'total_money': 2.5}],
        }
    ],
    'cursor': None,
}


def test_fetch_sales_paginates_and_normalises_lines():
    http = FakeHttp((200, RECEIPT_PAGE_1), (200, RECEIPT_PAGE_2))
    connector = LoyverseConnector({'access_token': 'secret-token'}, http=http)

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.status) for l in lines] == [
        ('1-1001', 0, 'Espresso', 2.0, 'paid'),
        ('1-1001', 1, 'Jus Orange', 1.0, 'paid'),
        ('1-1002', 0, 'Coca', 1.0, 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    first, second = http.requests
    assert first.headers['Authorization'] == 'Bearer secret-token'
    assert first.params['created_at_min'] == '2026-12-09T00:00:00.000Z'
    assert second.params == {'cursor': 'next-page', 'limit': 250}


def test_rejected_token_raises_auth_error_without_leaking_it():
    connector = LoyverseConnector({'access_token': 'secret-token'}, http=FakeHttp((401, {'errors': []})))
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert 'secret-token' not in str(error.value)


def test_test_returns_business_name():
    http = FakeHttp((200, {'business_name': 'Café du Port'}))
    assert LoyverseConnector({'access_token': 't'}, http=http).test() == 'Café du Port'
    assert http.requests[0].url.endswith('/merchant/')
