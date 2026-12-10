from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from cafevision import api
from cafevision.activity import ActivityLog
from cafevision.pos import base
from cafevision.pos.analytics import reconciliation
from cafevision.pos.base import Connector, Field, HttpRequest, HttpResponse, PosAuthError, PosError, SaleLine
from cafevision.pos.generic import parse_csv, parse_moment, parse_webhook
from cafevision.pos.mapping import product_key, suggest_container
from cafevision.pos.service import PosService
from cafevision.pos.store import PosStore

PARIS = ZoneInfo('Europe/Paris')
SECRET = 'fake-test-credential-value-1234'


def utc(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


class DemoConnector(Connector):
    id = 'demo'
    name = 'Démo'
    fields = (Field('api_key', 'Clé API'), Field('shop', 'Boutique', secret=False, required=False))
    docs_url = 'https://example.com/docs'
    key_help = 'Paramètres → API.'

    def test(self) -> str:
        if self.credentials['api_key'] != SECRET:
            raise PosAuthError('Démo a refusé la clé API (HTTP 401).')
        return 'Café Démo'

    def fetch_sales(self, since, until):
        yield SaleLine('T1', 0, utc('2026-12-09T09:00:00'), 'Espresso', 2, 1.5, 3.0, 'EUR')
        yield SaleLine('T1', 1, utc('2026-12-09T09:00:00'), 'Croissant', 1, 1.2, 1.2, 'EUR')
        yield SaleLine('T2', 0, utc('2026-12-09T09:10:00'), 'Coca-Cola', 1, 2.5, 2.5, 'EUR', 'refunded')


def make_service(tmp_path=None, clock=lambda: utc('2026-12-09T10:00:00')) -> PosService:
    service = PosService(PosStore(tmp_path), ActivityLog(), connectors={'demo': DemoConnector}, clock=clock)
    service.background_sync = False
    return service


# ——— Generic parsing ———

def test_csv_french_export_with_semicolons_and_comma_decimals():
    data = (
        'N° ticket;Date;Heure;Désignation;Qté;Prix unitaire;Statut\n'
        'A1;09/12/2026;09:05;Café crème;2;2,20 €;Payé\n'
        'A1;09/12/2026;09:05;Croissant;1;1,30 €;Payé\n'
        'A2;09/12/2026;10:15;Coca;1;3,00 €;Annulé\n'
        ';;;;;;\n'
        'A3;pas une date;10:20;Thé;1;2;Payé\n'
    ).encode('cp1252')
    lines, report = parse_csv(data, PARIS)

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.total, l.status) for l in lines] == [
        ('A1', 0, 'Café crème', 2.0, 4.4, 'paid'),
        ('A1', 1, 'Croissant', 1.0, 1.3, 'paid'),
        ('A2', 0, 'Coca', 1.0, 3.0, 'cancelled'),
    ]
    assert lines[0].ts == utc('2026-12-09T08:05:00')  # Paris is UTC+1 in December.
    assert report['skipped'] == 1 and 'Ligne 6' in report['errors'][0]
    assert report['columns']['product'] == 'Désignation'


def test_csv_without_ticket_ids_is_idempotent_on_reimport():
    data = b'date,product,quantity\n2026-12-09 09:00,Espresso,1\n2026-12-09 09:00,Espresso,1\n'
    first, _ = parse_csv(data, timezone.utc)
    second, _ = parse_csv(data, timezone.utc)
    assert len({l.external_id for l in first}) == 2  # Two identical sales stay two sales…
    assert [l.external_id for l in first] == [l.external_id for l in second]  # …and re-import dedupes.


def test_csv_rejects_files_without_date_or_product():
    with pytest.raises(PosError, match='Colonnes introuvables'):
        parse_csv(b'foo,bar\n1,2\n', timezone.utc)


def test_webhook_accepts_ticket_list_and_flat_lines():
    lines = parse_webhook({'tickets': [
        {'id': 'W1', 'date': '2026-12-09T09:14:00+01:00', 'items': [{'name': 'Espresso', 'quantity': 2, 'price': 1.5}]},
        {'id': 'W2', 'date': 1_796_806_800_000, 'product': 'Jus', 'status': 'refunded'},
    ]})
    assert [(l.external_id, l.product, l.quantity, l.total, l.status) for l in lines] == [
        ('W1', 'Espresso', 2.0, 3.0, 'paid'),
        ('W2', 'Jus', 1.0, None, 'refunded'),
    ]
    assert lines[0].ts == utc('2026-12-09T08:14:00')
    assert lines[1].ts == 1_796_806_800.0


@pytest.mark.parametrize('payload, message', [
    ('nope', 'Corps JSON'),
    ({'date': '2026-12-09T09:00:00Z', 'items': []}, '"id"'),
    ({'id': 1, 'date': 'hier', 'items': []}, 'date illisible'),
    ({'id': 1, 'date': '2026-12-09T09:00:00Z', 'items': [{'quantity': 1}]}, 'sans nom'),
])
def test_webhook_errors_are_explicit(payload, message):
    with pytest.raises(PosError, match=message):
        parse_webhook(payload)


def test_parse_moment_handles_naive_local_and_epoch_ms():
    assert parse_moment('2026-12-09 10:00', PARIS) == utc('2026-12-09T09:00:00')
    assert parse_moment('1796806800000', PARIS) == 1_796_806_800.0


# ——— Mapping ———

@pytest.mark.parametrize('name, container', [
    ('Espresso', 'cup'), ('Café glacé', 'glass'), ('Eau minérale 50cl', 'bottle'), ('Coca-Cola', 'bottle'),
    ('Jus d’orange pressé', 'glass'), ('Pain au chocolat', 'ignore'), ('Thé vert', 'cup'), ('Mystère', None),
])
def test_container_suggestions(name, container):
    assert suggest_container(name) == container


def test_product_key_folds_accents_and_punctuation():
    assert product_key('  Café-Crème  GRAND ') == 'cafe_creme_grand'


# ——— Store & service ———

def test_credentials_stay_server_side_in_a_private_file(tmp_path):
    service = make_service(tmp_path)
    connection = service.connect('demo', '', {'api_key': SECRET, 'shop': 'centre', 'unexpected': 'x'})

    assert connection['account'] == 'Café Démo' and connection['label'] == 'Démo'
    assert connection['key_hint'] == '••••1234'
    assert SECRET not in json.dumps(service.store.connections())
    assert service.store.credentials(connection['id']) == {'api_key': SECRET, 'shop': 'centre'}
    secrets_file = tmp_path / 'pos_secrets.json'
    assert SECRET in secrets_file.read_text(encoding='utf-8')
    if os.name == 'posix':
        assert secrets_file.stat().st_mode & 0o077 == 0
    assert SECRET.encode() not in (tmp_path / 'pos.sqlite3').read_bytes()

    service.delete(connection['id'])
    assert SECRET not in secrets_file.read_text(encoding='utf-8')


def test_connect_refuses_a_rejected_key_and_stores_nothing():
    service = make_service()
    with pytest.raises(PosAuthError):
        service.connect('demo', 'Comptoir', {'api_key': 'wrong'})
    assert service.store.connections() == []


def test_sync_is_idempotent_and_records_status():
    service = make_service()
    connection = service.connect('demo', 'Comptoir', {'api_key': SECRET})
    assert service.sync(connection['id'])['lines'] == 3
    again = service.sync(connection['id'])
    assert again['connection']['sales_lines'] == 3
    assert again['connection']['last_status'] == 'ok'
    assert again['connection']['synced_until'] == utc('2026-12-09T10:00:00')


def test_sync_failure_is_recorded_on_the_connection():
    class Broken(DemoConnector):
        def fetch_sales(self, since, until):
            raise PosError('Démo a répondu HTTP 500.')

    service = make_service()
    service.connectors = {'demo': Broken}
    connection = service.connect('demo', '', {'api_key': SECRET})
    with pytest.raises(PosError):
        service.sync(connection['id'])
    assert service.store.connection(connection['id'])['last_error'] == 'Démo a répondu HTTP 500.'


def test_webhook_token_is_only_stored_hashed(tmp_path):
    service = make_service(tmp_path)
    connection, token = service.create_webhook('Caisse comptoir')
    assert token.encode() not in (tmp_path / 'pos.sqlite3').read_bytes()
    assert service.ingest_webhook(token, {'id': 'X', 'date': '2026-12-09T09:00:00Z', 'product': 'Espresso'}) == 1
    with pytest.raises(LookupError):
        service.ingest_webhook('x' * 43, {'id': 'X', 'date': '2026-12-09T09:00:00Z', 'product': 'Espresso'})


# ——— Reconciliation ———

def test_reconciliation_only_compares_sales_while_the_camera_was_on():
    sales = [
        {'status': 'paid', 'product_key': 'espresso', 'product': 'Espresso', 'quantity': 2, 'ts': utc('2026-12-09T09:00:00')},
        {'status': 'paid', 'product_key': 'coca', 'product': 'Coca', 'quantity': 1, 'ts': utc('2026-12-09T09:01:00')},
        {'status': 'paid', 'product_key': 'croissant', 'product': 'Croissant', 'quantity': 3, 'ts': utc('2026-12-09T09:01:00')},
        {'status': 'paid', 'product_key': 'mystere', 'product': 'Mystère', 'quantity': 1, 'ts': utc('2026-12-09T09:02:00')},
        {'status': 'refunded', 'product_key': 'espresso', 'product': 'Espresso', 'quantity': 1, 'ts': utc('2026-12-09T09:02:00')},
        {'status': 'paid', 'product_key': 'espresso', 'product': 'Espresso', 'quantity': 1, 'ts': utc('2026-12-09T15:00:00')},
    ]
    observations = [
        {'id': 1, 'ts': utc('2026-12-09T09:01:30'), 'class_name': 'cup'},
        {'id': 2, 'ts': utc('2026-12-09T09:03:00'), 'class_name': 'wine glass'},
    ]
    live = {int(utc('2026-12-09T09:00:00') // 60) + m for m in range(5)}

    report = reconciliation(sales, observations, live, since=utc('2026-12-09T00:00:00'),
                            until=utc('2026-12-10T00:00:00'), bucket_s=3600, window_s=300, overrides={})

    t = report['totals']
    assert t['sold_units'] == 4             # 2 espresso + 1 coca + 1 espresso at 15:00
    assert t['sold_units_covered'] == 3     # 15:00 sale happened with the camera off
    assert t['sales_outside_camera'] == 1
    assert t['seen'] == 2 and t['matched'] == 1
    assert t['seen_without_sale'] == 1      # The glass
    assert t['sales_without_seen'] == 2
    assert t['unmapped_units'] == 1 and report['unmapped'][0]['product'] == 'Mystère'
    cup = next(c for c in report['by_container'] if c['container'] == 'cup')
    assert (cup['sold'], cup['sold_covered'], cup['seen'], cup['matched']) == (3, 2, 1, 1)
    assert report['timeline'][9]['sold'] == 3 and report['timeline'][9]['seen'] == 2
    assert 'pas des preuves' in report['warning']


def test_manual_mapping_overrides_the_guess():
    sales = [{'status': 'paid', 'product_key': 'the_a_la_menthe', 'product': 'Thé à la menthe', 'quantity': 1,
              'ts': utc('2026-12-09T09:00:00')}]
    live = {int(utc('2026-12-09T09:00:00') // 60)}
    report = reconciliation(sales, [], live, since=utc('2026-12-09T00:00:00'), until=utc('2026-12-10T00:00:00'),
                            bucket_s=3600, window_s=300, overrides={'the_a_la_menthe': 'glass'})
    glass = next(c for c in report['by_container'] if c['container'] == 'glass')
    assert glass['sold'] == 1


# ——— HTTP transport safety ———

@pytest.mark.parametrize('url', ['http://example.com/x', 'https://127.0.0.1/x', 'https://169.254.169.254/latest',
                                 'https://user:pw@example.com/', 'https://10.0.0.5/'])
def test_transport_refuses_unsafe_urls(url):
    with pytest.raises(PosError):
        base.ensure_public_https_url(url)


def test_connector_request_maps_status_codes_without_leaking_secrets():
    def http(request: HttpRequest) -> HttpResponse:
        return HttpResponse(int(request.url.rsplit('/', 1)[1]), {}, b'{}')

    connector = DemoConnector({'api_key': SECRET}, http=http)
    with pytest.raises(PosAuthError) as auth:
        connector.request('GET', 'https://x.test/401')
    with pytest.raises(PosError, match='limite'):
        connector.request('GET', 'https://x.test/429')
    assert SECRET not in str(auth.value)
    assert connector.request('GET', 'https://x.test/201', ok=(201,)).status == 201


# ——— Routes ———

@pytest.fixture
def client(monkeypatch):
    service = make_service(clock=lambda: utc('2026-12-09T10:00:00'))
    monkeypatch.setattr(api, 'pos_service', service)
    monkeypatch.setattr(api, 'activity', service.activity)
    return TestClient(api.app), service


def test_routes_connect_list_and_never_return_secrets(client):
    http, service = client
    providers = http.get('/api/pos/providers').json()['providers']
    assert {p['id'] for p in providers} >= {'demo', 'webhook', 'csv'}

    bad = http.post('/api/pos/connections', json={'provider': 'demo', 'credentials': {'api_key': 'nope'}})
    assert bad.status_code == 422 and 'refusé' in bad.json()['detail']

    created = http.post('/api/pos/connections', json={'provider': 'demo', 'credentials': {'api_key': SECRET}})
    assert created.status_code == 201
    listing = http.get('/api/pos/connections')
    assert SECRET not in listing.text
    conn_id = created.json()['connection']['id']
    assert http.post(f'/api/pos/connections/{conn_id}/sync').json()['lines'] == 3
    assert http.delete(f'/api/pos/connections/{conn_id}').status_code == 204
    assert http.delete(f'/api/pos/connections/{conn_id}').status_code == 404


def test_public_webhook_route_ingests_with_its_secret_path(client):
    http, _ = client
    created = http.post('/api/pos/webhooks', json={'label': 'Comptoir'}).json()
    path = created['path']
    assert path.startswith('/hooks/pos/')
    ok = http.post(path, json={'id': 'H1', 'date': '2026-12-09T09:00:00Z', 'items': [{'name': 'Espresso'}]})
    assert ok.json() == {'accepted': 1}
    assert http.post('/hooks/pos/' + 'a' * 43, json={}).status_code == 404
    assert http.post(path, content=b'{not json').status_code == 400
    assert http.post(path, content=b'x' * (1024 * 1024 + 1)).status_code == 413


def test_import_mapping_summary_and_reconciliation_routes(client):
    http, service = client
    csv_data = 'Date;Produit;Quantité;Prix\n09/12/2026 10:00;Espresso;2;1,50\n09/12/2026 10:01;Mystère;1;4\n'
    imported = http.post('/api/pos/import', files={'file': ('ventes.csv', csv_data.encode(), 'text/csv')},
                         data={'tz': 'Europe/Paris'})
    assert imported.status_code == 200 and imported.json()['imported'] == 2

    products = {p['product_key']: p for p in http.get('/api/pos/mapping').json()['products']}
    assert products['espresso']['container'] == 'cup' and products['espresso']['source'] == 'auto'
    assert products['mystere']['container'] is None
    assert http.put('/api/pos/mapping', json={'product_key': 'mystere', 'container': 'glass'}).status_code == 200
    assert http.put('/api/pos/mapping', json={'product_key': 'mystere', 'container': 'tonneau'}).status_code == 400

    service.activity.record('live', 100.0, [], now=utc('2026-12-09T09:00:30'))
    assert http.post('/api/observations', json={'observations': [
        {'class_name': 'cup', 'confidence': 0.9, 'track': 'cup-1'}, {'class_name': 'person', 'confidence': 0.9}]}
    ).json() == {'accepted': 1}

    summary = http.get('/api/pos/summary', params={'period': '30d', 'tz': 'Europe/Paris'}).json()
    assert summary['totals']['tickets'] == 2 and summary['totals']['revenue'] == 7.0
    recon = http.get('/api/pos/reconciliation', params={'period': '30d', 'tz': 'Europe/Paris'}).json()
    assert recon['totals']['sold_units'] == 3
    assert http.get('/api/pos/summary', params={'period': 'forever'}).status_code == 400
    assert http.get('/api/pos/summary', params={'tz': 'Mars/Olympus'}).status_code == 400


def test_pos_routes_require_the_bearer_token_in_production(monkeypatch):
    monkeypatch.setenv('CAFEVISION_API_TOKEN', 't' * 40)
    from cafevision.secure_api import RequireBearerToken

    secured = TestClient(RequireBearerToken(api.app, 't' * 40))
    assert secured.get('/api/pos/connections').status_code == 401
    assert secured.get('/api/pos/connections', headers={'Authorization': 'Bearer ' + 't' * 40}).status_code == 200
    # The webhook is reachable without the bearer (registers cannot send it) but needs its secret path.
    assert secured.post('/hooks/pos/' + 'b' * 43, json={}).status_code == 404


# ——— Quota-aware scheduling ———

def test_scheduler_respects_provider_minimum_interval_and_passes_known_ids():
    seen_known = []

    class Quota(DemoConnector):
        min_sync_interval_s = 3600.0

        def fetch_sales(self, since, until):
            seen_known.append(self.known_ids)
            yield from DemoConnector.fetch_sales(self, since, until)

    clock = [utc('2026-12-09T10:00:00')]
    service = make_service(clock=lambda: clock[0])
    service.connectors = {'demo': Quota}
    connection = service.connect('demo', '', {'api_key': SECRET})
    service.sync_all()
    assert len(seen_known) == 1 and seen_known[0] == frozenset()
    clock[0] += 600          # 10 min later: skipped, the provider asked for 1 h.
    service.sync_all()
    assert len(seen_known) == 1
    service.store.mark_sync(connection['id'], ok=True)  # last_sync uses wall time; force it old.
    service.store._db.execute('UPDATE connections SET last_sync = ?, synced_until = ?',
                              (clock[0] - 4000, utc('2026-12-09T08:00:00')))
    service.sync_all()
    assert len(seen_known) == 2 and seen_known[1] == frozenset({'T1', 'T2'})
