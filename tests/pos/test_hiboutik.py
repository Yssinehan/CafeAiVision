from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from cafevision.pos.adapters.hiboutik import PAGE_SIZE, HiboutikConnector, account_subdomain
from cafevision.pos.base import HttpRequest, HttpResponse, PosAuthError, PosError

PARIS = ZoneInfo('Europe/Paris')
CREDS = {'account': 'moncafe', 'login': 'gerant@cafe.fr', 'api_key': 'secret-key', 'store_id': '1'}


def utc(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def paris(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=PARIS).timestamp()


class FakeHttp:
    """Serves responses by URL path (queued per path) and records every request."""

    def __init__(self, routes: dict[str, list[tuple[int, object] | tuple[int, object, dict]]]):
        self.routes = {path: list(responses) for path, responses in routes.items()}
        self.requests: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        path = request.url.split('.hiboutik.com/api', 1)[1]
        queue = self.routes.get(path)
        if not queue:
            return HttpResponse(200, {}, b'[]')
        status, body, *headers = queue.pop(0)
        return HttpResponse(status, headers[0] if headers else {}, json.dumps(body).encode())


def sale(sale_id, completed_at, lines, currency='EUR'):
    return [{'sale_id': sale_id, 'store_id': 1, 'created_at': completed_at, 'completed_at': completed_at,
             'currency': currency, 'total': '0.00', 'line_items': lines}]


SALE_10 = sale(10, '2026-12-09 08:15:00', [
    {'line_item_id': 1, 'product_id': 3, 'product_model': 'Café', 'product_size': 2, 'size_name': 'Grand',
     'quantity': '2', 'product_price': '2.80', 'item_unit_gross': '2.50'},
    {'line_item_id': 2, 'product_id': 4, 'product_model': 'Croissant', 'product_size': 0, 'size_name': '',
     'quantity': 1, 'product_price': '1.20'},
])
SALE_11 = sale(11, '2026-12-09 09:00:00', [
    {'line_item_id': 3, 'product_id': 3, 'product_model': 'Café', 'product_size': 0,
     'quantity': '-1', 'product_price': '1.50'},
])


def test_fetch_sales_lists_closed_sales_per_local_day_and_normalises_lines():
    http = FakeHttp({
        '/closed_sales/1/2026/12/09': [(200, [{'sale_id': 10}, {'sale_id': 11}])],
        '/sales/10': [(200, SALE_10)],
        '/sales/11': [(200, SALE_11)],
    })
    connector = HiboutikConnector(CREDS, http=http)

    # One Paris day, expressed in UTC: 2026-12-08T23:00Z → 2026-12-09T23:00Z.
    lines = list(connector.fetch_sales(paris('2026-12-09T00:00:00'), paris('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('10', 0, 'Café Grand', 2.0, 2.5, 5.0, 'paid'),
        ('10', 1, 'Croissant', 1.0, 1.2, 1.2, 'paid'),
        ('11', 0, 'Café', 1.0, 1.5, 1.5, 'refunded'),
    ]
    assert lines[0].ts == utc('2026-12-09T07:15:00')  # 08:15 Paris (UTC+1 in winter).
    assert all(l.currency == 'EUR' for l in lines)
    first = http.requests[0]
    assert first.method == 'GET'
    assert first.url == 'https://moncafe.hiboutik.com/api/closed_sales/1/2026/12/09'
    assert first.params == {'p': 1}
    expected = 'Basic ' + base64.b64encode(b'gerant@cafe.fr:secret-key').decode()
    assert all(r.headers['Authorization'] == expected for r in http.requests)
    assert [r.url.rsplit('/api', 1)[1] for r in http.requests[1:]] == ['/sales/10', '/sales/11']


def test_closed_sales_pagination_follows_p_until_short_page():
    full_page = [{'sale_id': n} for n in range(1000, 1000 + PAGE_SIZE)]
    http = FakeHttp({'/closed_sales/1/2026/12/09': [(200, full_page), (200, [{'sale_id': 5}])]})
    connector = HiboutikConnector(CREDS, http=http)
    connector._sale = lambda sale_id: None  # Lines are not under test here.

    list(connector.fetch_sales(paris('2026-12-09T00:00:00'), paris('2026-12-10T00:00:00')))

    listing = [r for r in http.requests if '/closed_sales/' in r.url]
    assert [r.params['p'] for r in listing] == [1, 2]


def test_content_range_marks_last_full_page():
    full_page = [{'sale_id': n, 'line_items': []} for n in range(1, PAGE_SIZE + 1)]
    http = FakeHttp({'/closed_sales/1/2026/12/09': [(200, full_page, {'Content-Range': '1-250/250'})]})
    connector = HiboutikConnector(CREDS, http=http)
    list(connector.fetch_sales(paris('2026-12-09T00:00:00'), paris('2026-12-10T00:00:00')))
    assert len(http.requests) == 1


def test_endless_pagination_is_bounded(monkeypatch):
    import cafevision.pos.adapters.hiboutik as module

    monkeypatch.setattr(module, 'MAX_PAGES', 3)
    full_page = [{'sale_id': 'x'}] * PAGE_SIZE
    http = FakeHttp({'/closed_sales/1/2026/12/09': [(200, full_page)] * 5})
    connector = HiboutikConnector(CREDS, http=http)
    with pytest.raises(PosError, match='trop de pages'):
        list(connector.fetch_sales(paris('2026-12-09T00:00:00'), paris('2026-12-10T00:00:00')))


def test_range_spanning_days_queries_each_local_day_and_filters_client_side():
    http = FakeHttp({
        '/closed_sales/1/2026/12/09': [(200, [{'sale_id': 10}])],
        '/closed_sales/1/2026/12/10': [(200, [{'sale_id': 11}])],
        '/sales/10': [(200, SALE_10)],
        '/sales/11': [(200, sale(11, '2026-12-10 12:00:00', [{'product_model': 'Thé', 'quantity': 1,
                                                               'product_price': '3'}]))],
    })
    connector = HiboutikConnector(CREDS, http=http)
    # 08:30 Paris on the 9th → 11:00 Paris on the 10th: sale 10 (08:15) is before the window,
    # sale 11 (12:00) is after it.
    lines = list(connector.fetch_sales(paris('2026-12-09T08:30:00'), paris('2026-12-10T11:00:00')))
    assert lines == []
    listing = [r.url.rsplit('/api', 1)[1] for r in http.requests if '/closed_sales/' in r.url]
    assert listing == ['/closed_sales/1/2026/12/09', '/closed_sales/1/2026/12/10']


def test_all_stores_are_synced_when_no_store_is_given():
    creds = {k: v for k, v in CREDS.items() if k != 'store_id'}
    http = FakeHttp({
        '/stores': [(200, [{'store_id': 1, 'store_name': 'Centre'}, {'store_id': 2, 'store_name': 'Gare'}])],
        '/closed_sales/2/2026/12/09': [(200, [{'sale_id': 10}])],
        '/sales/10': [(200, SALE_10)],
    })
    lines = list(HiboutikConnector(creds, http=http).fetch_sales(paris('2026-12-09T00:00:00'),
                                                                 paris('2026-12-10T00:00:00')))
    assert len(lines) == 2
    assert [r.url.rsplit('/api', 1)[1] for r in http.requests][:3] == [
        '/stores', '/closed_sales/1/2026/12/09', '/closed_sales/2/2026/12/09']


def test_list_with_embedded_line_items_skips_detail_call():
    http = FakeHttp({'/closed_sales/1/2026/12/09': [(200, SALE_10)]})
    lines = list(HiboutikConnector(CREDS, http=http).fetch_sales(paris('2026-12-09T00:00:00'),
                                                                 paris('2026-12-10T00:00:00')))
    assert len(lines) == 2
    assert len(http.requests) == 1


def test_rejected_key_raises_auth_error_without_leaking_it():
    http = FakeHttp({'/stores': [(401, {'error': 'unauthorized', 'code': 401})]})
    with pytest.raises(PosAuthError) as error:
        HiboutikConnector(CREDS, http=http).test()
    assert 'secret-key' not in str(error.value)
    assert base64.b64encode(b'gerant@cafe.fr:secret-key').decode() not in str(error.value)


def test_test_returns_store_name_and_checks_store():
    stores = [{'store_id': 1, 'store_name': 'Café du Port'}, {'store_id': 2, 'store_name': 'Gare'}]
    http = FakeHttp({'/stores': [(200, stores)]})
    assert HiboutikConnector(CREDS, http=http).test() == 'Café du Port'
    assert http.requests[0].url == 'https://moncafe.hiboutik.com/api/stores'

    http = FakeHttp({'/stores': [(200, stores)]})
    with pytest.raises(PosError, match='introuvable'):
        HiboutikConnector({**CREDS, 'store_id': '9'}, http=http).test()


@pytest.mark.parametrize('value, expected', [
    ('moncafe', 'moncafe'),
    ('MonCafe', 'moncafe'),
    ('mon-cafe-2', 'mon-cafe-2'),
    ('moncafe.hiboutik.com', 'moncafe'),
    ('https://moncafe.hiboutik.com/', 'moncafe'),
    ('https://moncafe.hiboutik.com/api/', 'moncafe'),
])
def test_account_accepts_name_or_hiboutik_url(value, expected):
    assert account_subdomain(value) == expected


@pytest.mark.parametrize('value', [
    'http://moncafe.hiboutik.com',
    'moncafe.evil.com',
    'evil.com/moncafe.hiboutik.com',
    'moncafe.hiboutik.com.evil.com',
    'moncafe.hiboutik.com@evil.com',
    'mon.cafe',
    '169.254.169.254',
    '-moncafe',
    'mon_cafe',
    'moncafe/../x',
    '',
])
def test_account_rejects_anything_else(value):
    with pytest.raises(PosError):
        HiboutikConnector({**CREDS, 'account': value or ' '}, http=FakeHttp({}))


@pytest.mark.parametrize('field, value', [('store_id', 'abc'), ('store_id', '1/../2'),
                                          ('timezone', '../../etc/passwd'), ('timezone', 'Mars/Olympus')])
def test_invalid_settings_are_rejected(field, value):
    with pytest.raises(PosError):
        HiboutikConnector({**CREDS, field: value}, http=FakeHttp({}))


def test_timezone_setting_changes_day_and_timestamp():
    http = FakeHttp({
        '/closed_sales/1/2026/12/09': [(200, [{'sale_id': 10}])],
        '/sales/10': [(200, SALE_10)],
    })
    connector = HiboutikConnector({**CREDS, 'timezone': 'America/Martinique'}, http=http)
    lines = list(connector.fetch_sales(utc('2026-12-09T04:00:00'), utc('2026-12-10T04:00:00')))
    assert lines[0].ts == utc('2026-12-09T12:15:00')  # 08:15 at UTC-4.
