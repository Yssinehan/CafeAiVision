from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from cafevision.pos.adapters.zettle import JWT_BEARER_GRANT, PURCHASES_URL, TOKEN_URL, ZettleConnector
from cafevision.pos.base import MAX_PAGES, HttpRequest, HttpResponse, PosAuthError, PosError

API_KEY = 'eyJraWQiOiIwIn0.eyJzZWNyZXQiOiJ5ZXMifQ.c2lnbmF0dXJl'
CLIENT_ID = 'c55de605-48b6-42ef-b69e-cd9d14ded15a'
CREDS = {'api_key': API_KEY, 'client_id': CLIENT_ID}
TOKEN = (200, {'access_token': 'access-123', 'expires_in': 7200})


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


SALE = {
    'source': 'POS',
    'purchaseUUID': 'an16nO_YSpOw_0XVXSEndA',
    'purchaseUUID1': '6a7d7a9c-efd8-4a93-b0ff-45d55d212774',
    'amount': 870,
    'currency': 'EUR',
    'timestamp': '2026-12-09T09:00:00.000+0000',
    'products': [
        {'quantity': '2', 'unitPrice': 250, 'name': 'Espresso', 'variantName': '', 'type': 'PRODUCT'},
        {'quantity': '1', 'unitPrice': 420, 'name': 'Café', 'variantName': 'Grand',
         'discount': {'percentage': 10, 'quantity': 1}, 'discountValue': 50, 'type': 'PRODUCT'},
        {'quantity': '1', 'unitPrice': 100, 'name': '', 'type': 'CUSTOM_AMOUNT'},
    ],
    'refund': False,
    'refunded': True,
}
REFUND = {
    'purchaseUUID': '1x6BTNcFQ-esnIMUSdX8mQ',
    'purchaseUUID1': 'd71e814c-d705-43e7-ac9c-831449d5fc99',
    'amount': -250,
    'currency': 'EUR',
    'timestamp': '2026-12-09T09:30:00.000+0000',
    'products': [{'quantity': '-1', 'unitPrice': 250, 'name': 'Espresso', 'type': 'PRODUCT'}],
    'refund': True,
    'refundsPurchaseUUID1': '6a7d7a9c-efd8-4a93-b0ff-45d55d212774',
}
OUT_OF_RANGE = {**SALE, 'purchaseUUID1': 'late', 'timestamp': '2026-12-10T00:00:00.000+0000'}


def test_fetch_sales_paginates_and_normalises_lines():
    http = FakeHttp(
        TOKEN,
        (200, {'purchases': [SALE], 'firstPurchaseHash': 'h0', 'lastPurchaseHash': 'h1'}),
        (200, {'purchases': [REFUND, OUT_OF_RANGE], 'lastPurchaseHash': 'h2'}),
        (200, {'purchases': [], 'lastPurchaseHash': None}),
    )
    connector = ZettleConnector(CREDS, http=http)

    lines = list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))

    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.status) for l in lines] == [
        ('6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 0, 'Espresso', 2.0, 2.5, 5.0, 'paid'),
        ('6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 1, 'Café Grand', 1.0, 4.2, 3.7, 'paid'),
        ('6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 2, 'Montant libre', 1.0, 1.0, 1.0, 'paid'),
        ('d71e814c-d705-43e7-ac9c-831449d5fc99', 0, 'Espresso', 1.0, 2.5, 2.5, 'refunded'),
    ]
    assert lines[0].ts == ts('2026-12-09T09:00:00')
    assert all(l.currency == 'EUR' for l in lines)

    token_req, first, second, third = http.requests
    assert token_req.method == 'POST' and token_req.url == TOKEN_URL
    assert token_req.form == {'grant_type': JWT_BEARER_GRANT, 'client_id': CLIENT_ID, 'assertion': API_KEY}
    assert first.url == PURCHASES_URL
    assert first.headers['Authorization'] == 'Bearer access-123'
    assert first.params == {
        'startDate': '2026-12-09T00:00:00.000Z',
        'endDate': '2026-12-10T00:00:00.000Z',
        'limit': 1000,
        'descending': 'false',
    }
    assert second.params['lastPurchaseHash'] == 'h1'
    assert second.params['startDate'] == '2026-12-09T00:00:00.000Z'
    assert third.params['lastPurchaseHash'] == 'h2'
    assert 'access-123' in third.headers['Authorization']  # token reused, not re-requested


def test_zero_decimal_currency_is_not_divided():
    purchase = {**REFUND, 'refund': False, 'currency': 'JPY',
                'products': [{'quantity': '3', 'unitPrice': 500, 'name': 'Matcha', 'variantName': 'L'}]}
    http = FakeHttp(TOKEN, (200, {'purchases': [purchase], 'lastPurchaseHash': 'x'}), (200, {'purchases': []}))
    (line,) = ZettleConnector(CREDS, http=http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00'))
    assert (line.product, line.unit_price, line.total, line.currency) == ('Matcha L', 500.0, 1500.0, 'JPY')


def test_pagination_is_bounded():
    pages = [(200, {'purchases': [REFUND], 'lastPurchaseHash': f'h{i}'}) for i in range(MAX_PAGES)]
    connector = ZettleConnector(CREDS, http=FakeHttp(TOKEN, *pages))
    with pytest.raises(PosError, match='trop de pages'):
        list(connector.fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))


def test_repeated_hash_stops_pagination():
    http = FakeHttp(TOKEN, (200, {'purchases': [REFUND], 'lastPurchaseHash': 'same'}),
                    (200, {'purchases': [REFUND], 'lastPurchaseHash': 'same'}))
    lines = list(ZettleConnector(CREDS, http=http).fetch_sales(ts('2026-12-09T00:00:00'), ts('2026-12-10T00:00:00')))
    assert len(lines) == 2 and len(http.requests) == 3


def test_revoked_key_raises_auth_error_without_leaking_it():
    http = FakeHttp((400, {'error': 'invalid_grant', 'error_description': 'revoked'}))
    with pytest.raises(PosAuthError) as error:
        ZettleConnector(CREDS, http=http).test()
    assert API_KEY not in str(error.value)
    assert 'Zettle' in str(error.value)


def test_missing_scope_raises_auth_error_without_leaking_token():
    http = FakeHttp(TOKEN, (403, {}))
    with pytest.raises(PosAuthError) as error:
        ZettleConnector(CREDS, http=http).test()
    assert API_KEY not in str(error.value) and 'access-123' not in str(error.value)


def test_other_token_error_is_generic_pos_error():
    http = FakeHttp((400, {'error': 'invalid_request'}))
    with pytest.raises(PosError) as error:
        ZettleConnector(CREDS, http=http).test()
    assert not isinstance(error.value, PosAuthError)


def test_test_calls_purchases_with_bearer_token():
    http = FakeHttp(TOKEN, (200, {'purchases': [], 'lastPurchaseHash': None}))
    assert ZettleConnector(CREDS, http=http).test() == 'Compte Zettle'
    assert http.requests[1].url == PURCHASES_URL
    assert http.requests[1].params == {'limit': 1, 'descending': 'true'}
    assert http.requests[1].headers == {'Authorization': 'Bearer access-123'}


def test_rejects_key_that_is_not_a_jwt_and_missing_fields():
    with pytest.raises(PosError, match='JWT'):
        ZettleConnector({'api_key': 'not a key', 'client_id': CLIENT_ID}, http=FakeHttp())
    with pytest.raises(PosError, match='Champ requis'):
        ZettleConnector({'api_key': API_KEY}, http=FakeHttp())


def test_describe_has_french_fields_and_secret_flags():
    info = ZettleConnector.describe()
    assert info['id'] == 'zettle'
    secrets = {f['key']: f['secret'] for f in info['fields']}
    assert secrets == {'api_key': True, 'client_id': False}


# Payloads below are trimmed copies of the examples in the official purchase.adoc
# ("Purchases with partial refund" and "Purchase with discounts").
DOC_REFUND = {
    'source': 'POS', 'purchaseUUID': '1x6BTNcFQ-esnIMUSdX8mQ', 'amount': -10000, 'vatAmount': -1071,
    'country': 'SE', 'currency': 'SEK', 'timestamp': '2021-01-13T21:34:22.069+0000',
    'purchaseNumber': 33, 'globalPurchaseNumber': 33, 'userDisplayName': 'John Eriksen',
    'products': [{'quantity': '-1', 'productUuid': 'c8037b10-5381-11eb-a35d-4df8c9434273',
                  'variantUuid': 'f29e9da0-5381-11eb-b308-d53bdad1e1da', 'vatPercentage': 12,
                  'unitPrice': 10000, 'rowTaxableAmount': -8929, 'name': 'T-shirt', 'description': '',
                  'variantName': 'Small', 'type': 'PRODUCT', 'libraryProduct': True}],
    'discounts': [], 'payments': [{'uuid': '5fdf1688-56ab-4686-857f-4ada4361a205', 'amount': -10000,
                                   'type': 'IZETTLE_CASH'}],
    'refundsPurchaseUUID': 'an16nO_YSpOw_0XVXSEndA', 'created': '2021-01-13T21:34:22.069+0000',
    'refunded': False, 'purchaseUUID1': 'd71e814c-d705-43e7-ac9c-831449d5fc99',
    'refundsPurchaseUUID1': '6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 'refund': True,
}
DOC_ORIGINAL = {
    'source': 'POS', 'purchaseUUID': 'an16nO_YSpOw_0XVXSEndA', 'amount': 20000, 'vatAmount': 2142,
    'country': 'SE', 'currency': 'SEK', 'timestamp': '2021-01-13T21:34:10.968+0000',
    'products': [
        {'quantity': '1', 'vatPercentage': 12, 'unitPrice': 10000, 'rowTaxableAmount': 8929,
         'name': 'T-shirt', 'description': '', 'variantName': 'Small', 'type': 'PRODUCT', 'libraryProduct': True},
        {'quantity': '1', 'vatPercentage': 12, 'unitPrice': 10000, 'rowTaxableAmount': 8929,
         'name': 'T-shirt', 'description': '', 'variantName': 'Medium', 'type': 'PRODUCT', 'libraryProduct': True},
    ],
    'discounts': [], 'refundedByPurchaseUUIDs': ['1x6BTNcFQ-esnIMUSdX8mQ'],
    'created': '2021-01-13T21:34:10.968+0000', 'refunded': True,
    'purchaseUUID1': '6a7d7a9c-efd8-4a93-b0ff-45d55d212774',
    'refundedByPurchaseUUIDs1': ['d71e814c-d705-43e7-ac9c-831449d5fc99'], 'refund': False,
}
DOC_DISCOUNTS = {
    'source': 'POS', 'purchaseUUID': '9u9p8liUSmu9ZrH9NkzeOA', 'amount': 15200, 'vatAmount': 1628,
    'country': 'SE', 'currency': 'SEK', 'timestamp': '2021-01-15T12:17:03.164+0000',
    'products': [
        {'quantity': '1', 'vatPercentage': 12, 'unitPrice': 10000, 'rowTaxableAmount': 6786,
         'name': 'T-shirt', 'description': 'Cool T-shirt', 'variantName': 'Small',
         'discount': {'percentage': 20, 'quantity': 1}, 'discountValue': 2000, 'comment': '20% off',
         'type': 'PRODUCT', 'libraryProduct': True},
        {'quantity': '1', 'vatPercentage': 12, 'unitPrice': 10000, 'rowTaxableAmount': 6786,
         'name': 'T-shirt', 'description': 'Cool T-shirt', 'variantName': 'Large',
         'discount': {'amount': 2000, 'quantity': 1}, 'discountValue': 2000, 'comment': 'Fixed amount discount',
         'type': 'PRODUCT', 'libraryProduct': True},
    ],
    'discounts': [{'percentage': 5, 'quantity': 1, 'value': 800}],
    'payments': [{'uuid': '624bbc18-93f9-4334-84c6-16c660bef366', 'amount': 15200}],
    'created': '2021-01-15T12:17:03.164+0000', 'refunded': False,
    'purchaseUUID1': 'f6ef69f2-5894-4a6b-bd66-b1fd364cde38', 'refund': False,
}
DOC_DAY = (ts('2021-01-13T00:00:00'), ts('2021-01-16T00:00:00'))


def test_documented_partial_refund_example():
    http = FakeHttp(
        TOKEN,
        (200, {'purchases': [DOC_ORIGINAL, DOC_REFUND], 'firstPurchaseHash': '1610573650968an16nO_YSpOw_0XVXSEndA',
               'lastPurchaseHash': '16105736620691x6BTNcFQ-esnIMUSdX8mQ', 'linkUrls': []}),
        (200, {'purchases': []}),
    )
    lines = list(ZettleConnector(CREDS, http=http).fetch_sales(*DOC_DAY))
    assert [(l.external_id, l.line_no, l.product, l.quantity, l.unit_price, l.total, l.currency, l.status)
            for l in lines] == [
        ('6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 0, 'T-shirt Small', 1.0, 100.0, 100.0, 'SEK', 'paid'),
        ('6a7d7a9c-efd8-4a93-b0ff-45d55d212774', 1, 'T-shirt Medium', 1.0, 100.0, 100.0, 'SEK', 'paid'),
        ('d71e814c-d705-43e7-ac9c-831449d5fc99', 0, 'T-shirt Small', 1.0, 100.0, 100.0, 'SEK', 'refunded'),
    ]
    assert lines[2].ts == datetime(2021, 1, 13, 21, 34, 22, 69000, tzinfo=timezone.utc).timestamp()
    assert http.requests[2].params['lastPurchaseHash'] == '16105736620691x6BTNcFQ-esnIMUSdX8mQ'


def test_documented_discount_example_spreads_purchase_discount_over_rows():
    http = FakeHttp(TOKEN, (200, {'purchases': [DOC_DISCOUNTS], 'lastPurchaseHash': 'h'}), (200, {'purchases': []}))
    lines = list(ZettleConnector(CREDS, http=http).fetch_sales(*DOC_DAY))
    # Rows: 100 − 20 = 80 each; purchase discount 8 is spread 4 + 4 → 76 each.
    assert [(l.product, l.unit_price, l.total) for l in lines] == [
        ('T-shirt Small', 100.0, 76.0), ('T-shirt Large', 100.0, 76.0)]
    assert sum(l.total for l in lines) == DOC_DISCOUNTS['amount'] / 100


def test_unexpected_page_shape_is_a_pos_error():
    http = FakeHttp(TOKEN, (200, ['not', 'a', 'page']))
    with pytest.raises(PosError, match='inattendue'):
        list(ZettleConnector(CREDS, http=http).fetch_sales(*DOC_DAY))
