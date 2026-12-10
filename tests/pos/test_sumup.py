from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters.sumup import SumUpConnector
from cafevision.pos.base import MAX_PAGES, HttpRequest, HttpResponse, PosAuthError, PosError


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


def line(name, quantity, unit, total, *, variant=None, kind='CATALOG'):
    item = {
        'id': f'line-{name}',
        'type': kind,
        'name': name,
        'quantity': quantity,
        'unit_of_measure': {'group_id': 'quantity', 'unit_id': 'quantity.piece', 'unit_ratio': 1},
        'price': {
            'unit_amount': unit,
            'total_net_amount': total,
            'total_gross_amount': total,
            'taxes': [],
            'total_net_amount_final': total,
            'total_gross_amount_final': total,
            'taxes_final': [],
        },
    }
    if variant:
        item['features'] = [{'name': 'variant_name', 'value_type': 'TEXT', 'value': variant}]
    return item


def sale(sale_id, closed_at, items, *, gross, payment_type='purchase', scale=2, currency='EUR'):
    return {
        'id': sale_id,
        'currency': {'code': currency, 'scale': scale},
        'tax_mode': 'GROSS',
        'state': 'CLOSED',
        'price': {'net_amount': gross, 'gross_amount': gross, 'taxes': []},
        'created_at': closed_at,
        'closed_at': closed_at,
        'source': {'channel': 'POS'},
        'items': items,
        'payments': [{'method': 'card', 'reference': 'TX1', 'type': payment_type, 'amount': abs(gross),
                      'status': 'SUCCESSFUL', 'processed_at': closed_at}],
    }


def row(sale_id, closed_at, total=100, currency='EUR', scale=2):
    """SaleSearchItem summary row, as documented for POST /sales/search."""
    return {'id': sale_id, 'state': 'CLOSED', 'tax_mode': 'GROSS', 'currency': {'code': currency, 'scale': scale},
            'name': 'Order', 'total_amount': total, 'created_at': closed_at, 'closed_at': closed_at}


SINCE, UNTIL = ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')


def connector(http, **extra):
    return SumUpConnector({'api_key': 'sup_sk_secret', 'merchant_code': 'mk01a8c2', **extra}, http=http)


def test_fetch_sales_paginates_searches_and_normalises_lines():
    http = FakeHttp(
        (200, {'items': []}),  # CHARGED_BACK search
        (200, {'items': [row('s1', '2026-12-09T09:00:00Z')], 'pagination_token': 'tok-2'}),  # PAID page 1
        (200, {'items': [row('s2', '2026-12-09T10:00:00Z'), row('s3', '2026-12-09T11:00:00Z')]}),  # PAID page 2
        (200, sale('s1', '2026-12-09T09:00:00Z', [
            line('Café', 2, 250, 500, variant='Grand'),
            line('Service', 1, 100, 100, kind='FEE'),
            line('Croissant', 1, 120, 120),
        ], gross=720)),
        (200, sale('s2', '2026-12-09T10:00:00Z', [line('Café', 1, 250, -250, variant='Grand')],
                   gross=-250, payment_type='unreferenced_refund')),
        # Detail says the sale closed at ``until``: excluded by the client-side guard.
        (200, sale('s3', '2026-12-10T00:00:00Z', [line('Thé', 1, 200, 200)], gross=200)),
    )

    lines = list(connector(http).fetch_sales(SINCE, UNTIL))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('s1', 0, 'Café Grand', 2.0, 2.5, 5.0, 'paid'),
        ('s1', 2, 'Croissant', 1.0, 1.2, 1.2, 'paid'),
        ('s2', 0, 'Café Grand', 1.0, 2.5, 2.5, 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    assert lines[0].currency == 'EUR'

    charged, first, second = http.requests[:3]
    for request in (charged, first, second):
        assert request.method == 'POST'
        assert request.url == 'https://api.sumup.com/v1.0/merchants/MK01A8C2/sales/search'
        assert request.headers['Authorization'] == 'Bearer sup_sk_secret'
    assert charged.json_body['payment_statuses'] == ['CHARGED_BACK']
    assert first.json_body == {
        'start_date': '2026-12-09T00:00:00Z',
        'end_date': '2026-12-10T00:00:00Z',
        'sale_statuses': ['CLOSED'],
        'payment_statuses': ['PAID'],
        'pagination_limit': 25,
    }
    assert second.json_body == {**first.json_body, 'pagination_token': 'tok-2'}
    assert [r.url for r in http.requests[3:]] == [
        'https://api.sumup.com/v1.0/merchants/MK01A8C2/sales/s1',
        'https://api.sumup.com/v1.0/merchants/MK01A8C2/sales/s2',
        'https://api.sumup.com/v1.0/merchants/MK01A8C2/sales/s3',
    ]
    assert all(r.method == 'GET' for r in http.requests[3:])


def test_charged_back_sales_are_refunded_and_not_duplicated():
    http = FakeHttp(
        (200, {'items': [row('cb', '2026-12-09T07:00:00Z')]}),
        (200, {'items': [row('ok', '2026-12-09T08:00:00Z'), row('cb', '2026-12-09T07:00:00Z')]}),
        (200, sale('ok', '2026-12-09T08:00:00Z', [line('Latte', 1, 380, 380)], gross=380)),
        (200, sale('cb', '2026-12-09T07:00:00Z', [line('Latte', 1, 380, 380)], gross=380)),
    )
    lines = list(connector(http).fetch_sales(SINCE, UNTIL))
    assert [(l.external_id, l.status) for l in lines] == [('ok', 'paid'), ('cb', 'refunded')]
    assert not http.responses


def test_currency_scale_is_applied_and_missing_sale_is_skipped():
    http = FakeHttp(
        (200, {'items': []}),
        (200, {'items': [row('gone', '2026-12-09T12:30:00Z'), row('jpy', '2026-12-09T12:00:00Z', 1500, 'JPY', 0)]}),
        (404, {'title': 'Not Found'}),
        (200, sale('jpy', '2026-12-09T12:00:00Z', [line('Matcha', 3, 500, 1500)], gross=1500,
                   scale=0, currency='JPY')),
    )
    (only,) = connector(http).fetch_sales(SINCE, UNTIL)
    assert (only.unit_price, only.total, only.currency, only.quantity) == (500.0, 1500.0, 'JPY', 3.0)


def test_rows_outside_window_are_not_fetched():
    http = FakeHttp(
        (200, {'items': []}),
        (200, {'items': [row('late', '2026-12-10T00:00:00Z'), row('in', '2026-12-09T23:59:59Z'),
                         row('early', '2026-12-08T23:59:59Z')]}),
        (200, sale('in', '2026-12-09T23:59:59Z', [line('Café', 1, 250, 250)], gross=250)),
    )
    (only,) = connector(http).fetch_sales(SINCE, UNTIL)
    assert only.external_id == 'in'
    assert [r.url.rsplit('/', 1)[-1] for r in http.requests[2:]] == ['in']
    assert not http.responses


def test_positive_line_in_negative_sale_stays_paid():
    deposit = line('Consigne', 4, 100, -400)
    deposit['type'] = 'DEPOSIT'
    deposit['features'] = [{'name': 'operation_type', 'value_type': 'TEXT', 'value': 'RETURN'}]
    http = FakeHttp(
        (200, {'items': []}),
        (200, {'items': [row('mix', '2026-12-09T15:00:00Z', -150)]}),
        (200, sale('mix', '2026-12-09T15:00:00Z', [line('Espresso', 1, 250, 250), deposit],
                   gross=-150, payment_type='unreferenced_refund')),
    )
    lines = list(connector(http).fetch_sales(SINCE, UNTIL))
    assert [(l.product, l.total, l.status) for l in lines] == [
        ('Espresso', 2.5, 'paid'),
        ('Consigne', 4.0, 'refunded'),
    ]


def test_null_final_total_falls_back_to_gross_total():
    item = line('Cookie', 1, 300, 300)
    item['price']['total_gross_amount_final'] = None
    http = FakeHttp(
        (200, {'items': []}),
        (200, {'items': [row('c', '2026-12-09T15:00:00Z')]}),
        (200, sale('c', '2026-12-09T15:00:00Z', [item], gross=300)),
    )
    (only,) = connector(http).fetch_sales(SINCE, UNTIL)
    assert only.total == 3.0


def test_pagination_is_bounded():
    endless = [(200, {'items': [], 'pagination_token': 'again'})] * (MAX_PAGES + 1)
    with pytest.raises(PosError, match='trop de pages'):
        list(connector(FakeHttp(*endless)).fetch_sales(SINCE, UNTIL))


def test_rejected_key_raises_auth_error_without_leaking_it():
    with pytest.raises(PosAuthError) as error:
        connector(FakeHttp((401, {'title': 'Unauthorized'}))).test()
    assert 'sup_sk_secret' not in str(error.value)


def test_test_returns_business_name():
    http = FakeHttp((200, {'merchant_code': 'MK01A8C2', 'business_profile': {'name': 'Café du Port'},
                           'company': {'name': 'Port SARL'}}))
    assert connector(http).test() == 'Café du Port'
    assert http.requests[0].url == 'https://api.sumup.com/v1/merchants/MK01A8C2'
    assert http.requests[0].headers['Authorization'] == 'Bearer sup_sk_secret'


def test_merchant_code_is_discovered_from_memberships():
    http = FakeHttp(
        (200, {'total_count': 1, 'items': [{'resource_id': 'MCZM9TGQ', 'type': 'merchant',
                                            'resource': {'id': 'MCZM9TGQ', 'type': 'merchant', 'name': 'Café'}}]}),
        (200, {'merchant_code': 'MCZM9TGQ', 'alias': 'Mon café'}),
    )
    conn = SumUpConnector({'api_key': 'sup_sk_secret'}, http=http)
    assert conn.test() == 'Mon café'
    assert http.requests[0].url == 'https://api.sumup.com/v0.1/memberships'
    assert http.requests[0].params == {'kind': 'merchant', 'status': 'accepted', 'limit': 25}
    assert http.requests[1].url.endswith('/v1/merchants/MCZM9TGQ')


def test_several_merchants_require_an_explicit_code():
    http = FakeHttp((200, {'total_count': 2, 'items': [
        {'resource_id': 'MK01A8C2', 'type': 'merchant'},
        {'resource_id': 'MCZM9TGQ', 'type': 'merchant'},
    ]}))
    with pytest.raises(PosError, match='code marchand'):
        SumUpConnector({'api_key': 'sup_sk_secret'}, http=http).test()


@pytest.mark.parametrize('code', ['MK01/../x', 'mk 01', 'evil.com', 'A' * 31, 'ab?c=1'])
def test_invalid_merchant_code_is_rejected(code):
    with pytest.raises(PosError, match='Code marchand'):
        SumUpConnector({'api_key': 'sup_sk_secret', 'merchant_code': code}, http=FakeHttp())


def test_api_key_is_required():
    with pytest.raises(PosError, match='Clé API'):
        SumUpConnector({'api_key': ' '}, http=FakeHttp())
