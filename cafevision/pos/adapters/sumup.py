"""SumUp (SumUp POS, caisse SumUp) — https://developer.sumup.com/tools/sales-api-guide/

Auth: secret API key created by the merchant in the SumUp dashboard (me.sumup.com →
Settings → For Developers → Toolkit → API Keys), sent as ``Authorization: Bearer``.

Sales come from the Sales API v1.0, which exposes item lines (the Transactions API v2.1
only describes payments):

* ``POST /v1.0/merchants/{merchant_code}/sales/search`` with ``start_date`` / ``end_date``
  (inclusive, ISO-8601) and ``payment_statuses``; summary rows, 25 per page at most,
  paginated with an opaque ``pagination_token`` sent back in the body with the same filters.
* ``GET /v1.0/merchants/{merchant_code}/sales/{sale_id}`` for the item lines of each sale.

Only closed, fully-paid sales are exposed (no open tickets). Refunds are separate sales
with negative amounts; charged-back sales are found with ``payment_statuses: CHARGED_BACK``.
Amounts are integers in minor units, to divide by ``10 ** currency.scale``.

The merchant code (``MK01A8C2``-like) is part of every URL. When left empty it is read
from ``GET /v0.1/memberships`` if the key gives access to exactly one merchant account.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Iterator

from ..base import MAX_PAGES, Connector, Field, PosError, SaleLine, iso_utc, parse_iso_datetime, to_float

BASE_URL = 'https://api.sumup.com'
PAGE_SIZE = 25  # Documented maximum for sales search.
MERCHANT_CODE_RE = re.compile(r'^[A-Z0-9]{4,30}$')
REFUND_PAYMENT_TYPES = ('unreferenced_refund',)
SKIPPED_LINE_TYPES = ('FEE',)  # Shipping / service charges are not products.


class SumUpConnector(Connector):
    id = 'sumup'
    name = 'SumUp'
    fields = (
        Field('api_key', 'Clé API secrète', placeholder='sup_sk_…'),
        Field(
            'merchant_code',
            'Code marchand',
            secret=False,
            required=False,
            placeholder='MK01A8C2',
            help='Facultatif si la clé ne donne accès qu’à un seul compte marchand.',
        ),
    )
    docs_url = 'https://developer.sumup.com/tools/sales-api-guide/'
    key_help = (
        'Tableau de bord SumUp (me.sumup.com) → Paramètres → Pour les développeurs → Toolkit → '
        'Clés API → « Créer », puis copiez la clé secrète (elle ne sera plus affichée).'
    )

    def __init__(self, credentials, **kwargs):
        super().__init__(credentials, **kwargs)
        code = self.credentials.get('merchant_code', '').upper()
        if code and not MERCHANT_CODE_RE.fullmatch(code):
            raise PosError('Code marchand SumUp invalide : lettres et chiffres uniquement (ex. MK01A8C2).')
        self._merchant_code = code or None

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self.credentials["api_key"]}'}

    def _merchant(self) -> str:
        if self._merchant_code:
            return self._merchant_code
        page = self.request(
            'GET',
            f'{BASE_URL}/v0.1/memberships',
            headers=self._headers(),
            params={'kind': 'merchant', 'status': 'accepted', 'limit': 25},
        ).json() or {}
        codes = sorted({
            str(item.get('resource_id') or (item.get('resource') or {}).get('id') or '').upper()
            for item in page.get('items') or []
            if str(item.get('type') or (item.get('resource') or {}).get('type') or 'merchant') == 'merchant'
        } - {''})
        if len(codes) != 1:
            raise PosError(
                'SumUp : impossible de déterminer le compte marchand ; renseignez le code marchand.'
            )
        if not MERCHANT_CODE_RE.fullmatch(codes[0]):
            raise PosError('SumUp a renvoyé un code marchand inattendu ; renseignez-le manuellement.')
        self._merchant_code = codes[0]
        return self._merchant_code

    def _merchant_url(self) -> str:
        return f'{BASE_URL}/v1.0/merchants/{urllib.parse.quote(self._merchant(), safe="")}'

    def test(self) -> str:
        code = self._merchant()
        merchant = self.request(
            'GET', f'{BASE_URL}/v1/merchants/{urllib.parse.quote(code, safe="")}', headers=self._headers()
        ).json() or {}
        profile = merchant.get('business_profile') or {}
        company = merchant.get('company') or {}
        return str(profile.get('name') or merchant.get('alias') or company.get('name') or code)

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        base = self._merchant_url()
        budget = [MAX_PAGES]
        charged_back = list(self._search(base, since, until, 'CHARGED_BACK', budget))
        charged_back_ids = {sale_id for sale_id, _ in charged_back}
        seen: set[str] = set()
        for sale_id, row in list(self._search(base, since, until, 'PAID', budget)) + charged_back:
            if sale_id in seen:
                continue
            seen.add(sale_id)
            # Search rows carry ``closed_at``: skip the detail call for rows outside the window
            # (``end_date`` is inclusive server-side, ``until`` is exclusive here).
            stamp = row.get('closed_at') or row.get('created_at')
            if stamp and not since <= parse_iso_datetime(str(stamp)) < until:
                continue
            response = self.request(
                'GET', f'{base}/sales/{urllib.parse.quote(sale_id, safe="")}', headers=self._headers(), ok=(200, 404)
            )
            if response.status == 404:  # Sale no longer exposed; nothing to import.
                continue
            yield from self._lines(response.json() or {}, since, until, sale_id in charged_back_ids)

    def _search(
        self, base: str, since: float, until: float, payment_status: str, budget: list[int]
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        body: dict[str, Any] = {
            'start_date': iso_utc(since),
            'end_date': iso_utc(until),  # Inclusive bound; ``until`` itself is filtered out later.
            'sale_statuses': ['CLOSED'],
            'payment_statuses': [payment_status],
            'pagination_limit': PAGE_SIZE,
        }
        while True:
            if budget[0] <= 0:
                raise PosError('SumUp : trop de pages de ventes, synchronisation interrompue.')
            budget[0] -= 1
            page = self.request('POST', f'{base}/sales/search', headers=self._headers(), json_body=body).json() or {}
            for row in page.get('items') or []:
                if row.get('id'):
                    yield str(row['id']), row
            token = page.get('pagination_token')
            if not token:
                return
            body = {**body, 'pagination_token': token}

    @staticmethod
    def _lines(sale: dict[str, Any], since: float, until: float, charged_back: bool) -> Iterator[SaleLine]:
        stamp = sale.get('closed_at') or sale.get('created_at')
        if not stamp or not sale.get('id'):
            return
        ts = parse_iso_datetime(stamp)
        if not since <= ts < until:
            return
        currency = sale.get('currency') or {}
        try:
            divisor = 10 ** int(currency.get('scale', 2))
        except (TypeError, ValueError):
            divisor = 100

        def money(value: Any) -> float | None:
            amount = to_float(value)
            return None if amount is None else amount / divisor

        payments = sale.get('payments') or []
        sale_total = to_float((sale.get('price') or {}).get('gross_amount'))
        is_refund = (sale_total is not None and sale_total < 0) or any(
            str(p.get('type') or '').lower() in REFUND_PAYMENT_TYPES for p in payments
        )
        for index, item in enumerate(sale.get('items') or []):
            if str(item.get('type') or '').upper() in SKIPPED_LINE_TYPES:
                continue
            price = item.get('price') or {}
            final = price.get('total_gross_amount_final')
            total = money(final if final is not None else price.get('total_gross_amount'))
            # Return-like lines carry negative totals (unit_amount and quantity are >= 0). A
            # positive line inside a net-negative sale (e.g. deposit return + coffee) was sold.
            if charged_back or (total is not None and total < 0) or (is_refund and not total):
                status = 'refunded'
            else:
                status = 'paid'
            yield SaleLine(
                external_id=str(sale['id']),
                line_no=index,
                ts=ts,
                product=_product_name(item),
                quantity=to_float(item.get('quantity')) or 0.0,
                unit_price=money(price.get('unit_amount')),
                total=abs(total) if total is not None else None,  # Positive; status says refund.
                currency=str(currency['code']).upper() if currency.get('code') else None,
                status=status,
            )


def _product_name(item: dict[str, Any]) -> str:
    name = str(item.get('name') or '').strip()
    variant = ''
    for feature in item.get('features') or []:
        if feature.get('name') == 'variant_name':
            variant = str(feature.get('value') or '').strip()
            break
    if variant and variant.lower() not in name.lower():
        return f'{name} {variant}'.strip()
    return name or 'Article sans nom'
