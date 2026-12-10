from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters import odoo as odoo_module
from cafevision.pos.adapters.odoo import OdooConnector, normalise_instance_url
from cafevision.pos.base import HttpRequest, HttpResponse, PosAuthError, PosError

KEY = 'secret-odoo-key-123'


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


def creds(**extra: str) -> dict[str, str]:
    return {'url': 'https://moncafe.odoo.com', 'api_key': KEY, **extra}


def rpc(result: object) -> dict:
    return {'jsonrpc': '2.0', 'id': 1, 'result': result}


ORDERS = [
    {'id': 10, 'name': 'Shop/0001', 'date_order': '2026-12-09 09:00:00', 'state': 'paid', 'currency_id': [1, 'EUR']},
    {'id': 11, 'name': 'Shop/0002', 'date_order': '2026-12-09 09:30:00', 'state': 'done', 'currency_id': [1, 'EUR']},
    {'id': 12, 'name': 'Shop/0003', 'date_order': '2026-12-09 10:00:00', 'state': 'cancel', 'currency_id': [1, 'EUR']},
    {'id': 13, 'name': 'Shop/0004', 'date_order': '2026-12-09 10:15:00', 'state': 'draft', 'currency_id': [1, 'EUR']},
]
LINES = [
    {'id': 100, 'order_id': [10, 'Shop/0001'], 'product_id': [5, '[ESP] Espresso'], 'full_product_name': False,
     'qty': 2.0, 'price_unit': 1.5, 'price_subtotal_incl': 3.0},
    {'id': 101, 'order_id': [10, 'Shop/0001'], 'product_id': [6, 'Café (Grand)'], 'full_product_name': 'Café (Grand)',
     'qty': 1.0, 'price_unit': 3.2, 'price_subtotal_incl': 2.88},
    {'id': 102, 'order_id': [11, 'Shop/0002'], 'product_id': [7, 'Coca'], 'full_product_name': 'Coca',
     'qty': -1.0, 'price_unit': 2.5, 'price_subtotal_incl': -2.5},
    {'id': 103, 'order_id': [12, 'Shop/0003'], 'product_id': [7, 'Coca'], 'full_product_name': 'Coca',
     'qty': 1.0, 'price_unit': 2.5, 'price_subtotal_incl': 2.5},
    {'id': 104, 'order_id': [13, 'Shop/0004'], 'product_id': [8, 'Thé'], 'full_product_name': 'Thé',
     'qty': 1.0, 'price_unit': 2.0, 'price_subtotal_incl': 2.0},
]


def test_json2_fetch_sales_normalises_lines_and_sends_bearer():
    http = FakeHttp((200, {'uid': 2, 'lang': 'fr_FR'}), (200, ORDERS), (200, LINES))
    connector = OdooConnector(creds(), http=http)

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.total, l.status) for l in lines] == [
        ('10', 0, 'Espresso', 2.0, 3.0, 'paid'),
        ('10', 1, 'Café (Grand)', 1.0, 2.88, 'paid'),
        ('11', 0, 'Coca', 1.0, 2.5, 'refunded'),
        ('12', 0, 'Coca', 1.0, 2.5, 'cancelled'),
        ('13', 0, 'Thé', 1.0, 2.0, 'open'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    assert lines[0].unit_price == 1.5 and lines[0].currency == 'EUR'

    whoami, orders_req, lines_req = http.requests
    assert whoami.method == 'POST'
    assert whoami.url == 'https://moncafe.odoo.com/json/2/res.users/context_get'
    assert whoami.headers['Authorization'] == f'Bearer {KEY}'
    # A database guessed from the subdomain is not sent: Odoo Online selects it from the Host
    # header, and a rejected X-Odoo-Database makes Odoo 19 answer 404 (no database).
    assert 'X-Odoo-Database' not in whoami.headers
    assert connector.database == 'moncafe'  # Still used for legacy JSON-RPC calls.
    assert orders_req.url == 'https://moncafe.odoo.com/json/2/pos.order/search_read'
    assert orders_req.json_body['domain'] == [
        ['date_order', '>=', '2026-12-09 00:00:00'],
        ['date_order', '<', '2026-12-10 00:00:00'],
        ['id', '>', 0],
    ]
    assert orders_req.json_body['order'] == 'id asc'
    assert 'ids' not in orders_req.json_body
    assert lines_req.url.endswith('/json/2/pos.order.line/search_read')
    assert lines_req.json_body['domain'][0] == ['order_id', 'in', [10, 11, 12, 13]]


def test_json2_paginates_orders_and_lines_by_id(monkeypatch):
    monkeypatch.setattr(odoo_module, 'ORDER_PAGE_SIZE', 2)
    monkeypatch.setattr(odoo_module, 'LINE_PAGE_SIZE', 2)
    http = FakeHttp(
        (200, {'uid': 2}),
        (200, ORDERS[:2]),
        (200, LINES[:2]),
        (200, LINES[2:3]),
        (200, ORDERS[2:3]),
        (200, LINES[3:4]),
    )
    connector = OdooConnector(creds(), http=http)

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no) for l in lines] == [('10', 0), ('10', 1), ('11', 0), ('12', 0)]
    bodies = [r.json_body for r in http.requests[1:]]
    assert bodies[0]['domain'][-1] == ['id', '>', 0]
    assert bodies[1]['domain'][-1] == ['id', '>', 0]
    assert bodies[2]['domain'][-1] == ['id', '>', 101]  # Second page of lines.
    assert bodies[3]['domain'][-1] == ['id', '>', 11]  # Second page of orders.
    assert bodies[0]['limit'] == 2
    assert not http.responses


def test_fetch_sales_guards_dates_client_side():
    outside = dict(ORDERS[0], date_order='2026-12-10 00:00:00')
    http = FakeHttp((200, {'uid': 2}), (200, [outside]), (200, LINES[:1]))
    connector = OdooConnector(creds(), http=http)
    assert list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00'))) == []


def test_too_many_pages_raises(monkeypatch):
    monkeypatch.setattr(odoo_module, 'ORDER_PAGE_SIZE', 1)
    monkeypatch.setattr(odoo_module, 'MAX_PAGES', 2)
    http = FakeHttp(
        (200, {'uid': 2}),
        (200, ORDERS[0:1]), (200, []),
        (200, ORDERS[1:2]), (200, []),
    )
    connector = OdooConnector(creds(), http=http)
    with pytest.raises(PosError, match='trop de pages'):
        list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))


def test_json2_test_returns_company_name():
    http = FakeHttp((200, {'uid': 7}), (200, [{'id': 7, 'name': 'Alice', 'company_id': [1, 'Café du Port']}]))
    assert OdooConnector(creds(), http=http).test() == 'Café du Port'
    read = http.requests[1]
    assert read.url.endswith('/json/2/res.users/read')
    assert read.json_body == {'ids': [7], 'fields': ['name', 'company_id']}


def test_json2_rejected_key_raises_auth_error_without_leaking_it():
    body = {'name': 'werkzeug.exceptions.Unauthorized', 'message': f'Invalid apikey {KEY}'}
    connector = OdooConnector(creds(), http=FakeHttp((401, body)))
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert KEY not in str(error.value)


def test_json2_server_error_message_is_scrubbed():
    body = {'name': 'odoo.exceptions.ValidationError', 'message': f'boom {KEY}'}
    connector = OdooConnector(creds(), http=FakeHttp((200, {'uid': 2}), (422, body)))
    with pytest.raises(PosError) as error:
        list(connector.fetch_sales(0, 1))
    assert KEY not in str(error.value)
    assert '422' in str(error.value)


def test_legacy_jsonrpc_when_json2_is_missing():
    http = FakeHttp(
        (404, b'<html>Not Found</html>'),
        (200, rpc(2)),
        (200, rpc(ORDERS[:1])),
        (200, rpc(LINES[:2])),
    )
    connector = OdooConnector(
        creds(url='https://erp.moncafe.fr', login='gerant@moncafe.fr', database='prod'), http=http
    )

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [l.product for l in lines] == ['Espresso', 'Café (Grand)']
    probe, auth, orders_req, lines_req = http.requests
    assert probe.headers['X-Odoo-Database'] == 'prod'
    assert auth.url == 'https://erp.moncafe.fr/jsonrpc'
    assert 'Authorization' not in auth.headers
    assert auth.json_body['method'] == 'call'
    assert auth.json_body['params'] == {
        'service': 'common', 'method': 'authenticate', 'args': ['prod', 'gerant@moncafe.fr', KEY, {}],
    }
    params = orders_req.json_body['params']
    assert params['service'] == 'object' and params['method'] == 'execute_kw'
    db, uid, key, model, method, args, kwargs = params['args']
    assert (db, uid, key, model, method, args) == ('prod', 2, KEY, 'pos.order', 'search_read', [])
    assert kwargs['domain'][0] == ['date_order', '>=', '2026-12-09 00:00:00']
    assert kwargs['fields'] == odoo_module.ORDER_FIELDS
    assert lines_req.json_body['params']['args'][3] == 'pos.order.line'


def test_legacy_test_reads_user_with_ids_positional():
    http = FakeHttp(
        (404, b''),
        (200, rpc(3)),
        (200, rpc([{'id': 3, 'name': 'Bob', 'company_id': [1, 'Le Petit Café']}])),
    )
    connector = OdooConnector(creds(url='https://odoo.example.org', login='bob@x.fr', database='db1'), http=http)
    assert connector.test() == 'Le Petit Café'
    args = http.requests[2].json_body['params']['args']
    assert args[3:] == ['res.users', 'read', [[3]], {'fields': ['name', 'company_id']}]


def test_legacy_bad_credentials_raise_auth_error_without_leaking_key():
    http = FakeHttp((404, b''), (200, rpc(False)))
    connector = OdooConnector(creds(login='a@b.fr'), http=http)
    with pytest.raises(PosAuthError) as error:
        connector.test()
    assert KEY not in str(error.value)


def test_legacy_rpc_error_is_mapped_and_scrubbed():
    error_body = {'jsonrpc': '2.0', 'id': 2, 'error': {
        'code': 200, 'message': 'Odoo Server Error',
        'data': {'name': 'builtins.ValueError', 'message': f'Invalid field {KEY}'},
    }}
    http = FakeHttp((404, b''), (200, rpc(2)), (200, error_body))
    connector = OdooConnector(creds(login='a@b.fr'), http=http)
    with pytest.raises(PosError) as error:
        list(connector.fetch_sales(0, 1))
    assert KEY not in str(error.value)
    assert 'Invalid field' in str(error.value)

    denied = {'jsonrpc': '2.0', 'id': 2, 'error': {'code': 200, 'message': 'Odoo Server Error',
                                                  'data': {'name': 'odoo.exceptions.AccessError', 'message': 'x'}}}
    http = FakeHttp((404, b''), (200, rpc(2)), (200, denied))
    with pytest.raises(PosAuthError):
        list(OdooConnector(creds(login='a@b.fr'), http=http).fetch_sales(0, 1))


def test_legacy_requires_login():
    connector = OdooConnector(creds(), http=FakeHttp((404, b'')))
    with pytest.raises(PosError, match='identifiant'):
        connector.test()


@pytest.mark.parametrize('raw, expected', [
    ('https://moncafe.odoo.com', 'https://moncafe.odoo.com'),
    ('moncafe.odoo.com', 'https://moncafe.odoo.com'),
    ('https://MonCafe.odoo.com/odoo/point-of-sale?x=1', 'https://moncafe.odoo.com'),
    ('https://erp.example.fr:443/', 'https://erp.example.fr'),
])
def test_instance_url_normalisation(raw, expected):
    assert normalise_instance_url(raw) == expected


@pytest.mark.parametrize('raw', [
    'http://moncafe.odoo.com',
    'ftp://moncafe.odoo.com',
    'https://127.0.0.1',
    'https://169.254.169.254/latest',
    'https://[::1]/',
    'https://localhost',
    'https://user:pw@moncafe.odoo.com',
    'https://moncafe.odoo.com@evil.example.com',
    'https://moncafe.odoo.com:8069',
    'https://exa mple.com',
    'https://-bad.example.com',
    '',
])
def test_instance_url_rejects_unsafe_values(raw):
    with pytest.raises(PosError):
        OdooConnector({'url': raw or ' ', 'api_key': KEY}, http=FakeHttp())


def test_database_name_is_validated():
    with pytest.raises(PosError, match='base de données'):
        OdooConnector(creds(database='prod; DROP'), http=FakeHttp())
    connector = OdooConnector(creds(url='https://erp.example.fr'), http=FakeHttp())
    assert connector.database == ''  # No guess outside odoo.com.


def test_describe_marks_only_the_key_as_secret():
    fields = {f['key']: f['secret'] for f in OdooConnector.describe()['fields']}
    assert fields == {'url': False, 'api_key': True, 'login': False, 'database': False}


def test_json2_sends_explicit_database_header():
    http = FakeHttp((200, {'uid': 2, 'lang': 'fr_FR', 'tz': 'Europe/Paris'}),
                    (200, [{'id': 2, 'name': 'Alice', 'company_id': [1, 'Café']}]))
    OdooConnector(creds(database='moncafe-prod'), http=http).test()
    assert all(r.headers['X-Odoo-Database'] == 'moncafe-prod' for r in http.requests)


def test_legacy_on_odoo_online_uses_subdomain_as_database():
    http = FakeHttp((404, b''), (200, rpc(5)), (200, rpc([{'id': 5, 'name': 'Bob', 'company_id': [1, 'Café']}])))
    OdooConnector(creds(login='bob@x.fr'), http=http).test()
    assert http.requests[1].json_body['params']['args'][0] == 'moncafe'
    assert http.requests[2].json_body['params']['args'][:3] == ['moncafe', 5, KEY]
