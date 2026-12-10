"""Lightspeed Retail X-Series (ex-Vend) — https://x-series-api.lightspeedhq.com/docs

Auth: *personal token* created by an admin user of the store (Plus plan) in Retail POS →
Setup → Personal tokens (« Apps » on accounts opened after 27 January 2026), sent as
``Authorization: Bearer <token>``
(https://x-series-api.lightspeedhq.com/docs/authorization,
https://x-series-api.lightspeedhq.com/docs/quick_start).

Every store has its own host ``https://{domain_prefix}.retail.lightspeed.app``; the
legacy ``{prefix}.vendhq.com`` hosts stopped accepting API calls on 31 March 2025
(https://x-series-api.lightspeedhq.com/changelog/2024-04-deprecation-of-vendhq-domain).
The prefix typed by the merchant is validated strictly and the host is always rebuilt on
``retail.lightspeed.app`` (SSRF guard).

Endpoints (date-based API version, https://x-series-api.lightspeedhq.com/docs/versioning-strategy):

* ``GET /api/{version}/retailer`` → ``data.name``, ``data.currency.code`` (connection test).
* ``GET /api/{version}/search?type=sales&date_from=…&date_to=…`` with ``offset`` /
  ``page_size`` (max 1000) and ``page_info.has_next_page`` — the only sales endpoint with a
  server-side date filter (``GET /sales`` only pages on ``after=<version>`` through the
  whole history).
* ``GET /api/{version}/products/{id}`` → ``data.variant_name`` when a sale line carries
  only a product id.

Sales use ``date`` (UTC), ``state`` (``parked`` | ``pending`` | ``closed`` | ``voided``) and,
per line, ``quantity``, ``pricing.price`` / ``pricing.total`` (tax exclusive, decimal
amounts in major units) plus ``tax.amount`` / ``tax.total``. Returns are stored with a
negative quantity and negative totals and a ``return.is_return`` flag
(https://x-series-api.lightspeedhq.com/docs/sales_returns). The parser also accepts the
legacy 2.0 shape (``sale_date``, ``status``, ``price``, ``price_total``, ``is_return``…).
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Mapping

from ..base import (
    MAX_PAGES,
    Connector,
    Field,
    HttpFn,
    PosAuthError,
    PosError,
    SaleLine,
    iso_utc,
    parse_iso_datetime,
    to_float,
    urllib_transport,
)

API_VERSION = '2026-10'
HOST_SUFFIX = '.retail.lightspeed.app'
PAGE_SIZE = 500
WINDOW_S = 31 * 86400  # The search endpoint answers 400 when the date window is too large.

_PREFIX_RE = re.compile(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?')
_UUID_RE = re.compile(r'[0-9a-fA-F-]{8,64}')

_OPEN_STATES = {'parked', 'pending'}
_CLOSED_STATUSES = {
    'CLOSED', 'ONACCOUNT_CLOSED', 'LAYBY_CLOSED', 'DISPATCHED_CLOSED',
    'PICKED_UP_CLOSED', 'SERVICE_CLOSED',
}
_OPEN_STATUSES = {
    'SAVED', 'ONACCOUNT', 'LAYBY', 'AWAITING_DISPATCH', 'AWAITING_PICKUP', 'SERVICE', 'OPEN',
}


def normalize_prefix(value: str) -> str:
    """User input → domain prefix; anything else is refused (SSRF guard).

    Accepts ``macafe``, ``macafe.retail.lightspeed.app``, ``https://macafe.retail.lightspeed.app/…``
    and the legacy ``macafe.vendhq.com``.
    """
    text = (value or '').strip().lower()
    if text.startswith('http://'):
        raise PosError('L’adresse Lightspeed doit utiliser https://')
    if text.startswith('https://'):
        text = text[len('https://'):].split('/', 1)[0]  # Pasted store URL: keep the host only.
    text = text.rstrip('/')
    for suffix in (HOST_SUFFIX, '.vendhq.com'):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    if not _PREFIX_RE.fullmatch(text):
        raise PosError(
            'Préfixe de domaine Lightspeed invalide : indiquez la partie avant '
            '« .retail.lightspeed.app » dans l’adresse de votre caisse (ex. « moncafe »).'
        )
    return text


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes')
    return bool(value)


def _sum(a: float | None, b: float | None) -> float | None:
    if a is None:
        return None
    return a + (b or 0.0)


class LightspeedXConnector(Connector):
    id = 'lightspeed_x'
    name = 'Lightspeed Retail (X-Series)'
    fields = (
        Field(
            'domain_prefix',
            'Préfixe de domaine',
            secret=False,
            placeholder='moncafe',
            help='La partie avant « .retail.lightspeed.app » dans l’adresse de votre caisse.',
        ),
        Field('personal_token', 'Jeton personnel', placeholder='Jeton personnel Lightspeed'),
    )
    docs_url = 'https://x-series-api.lightspeedhq.com/docs/authorization'
    key_help = (
        'Retail POS Lightspeed (compte administrateur, forfait Plus) → Configuration → '
        'Jetons personnels (« Apps » sur les comptes récents) → « Ajouter un jeton personnel », '
        'puis copiez le jeton affiché une seule fois.'
    )

    def __init__(self, credentials: Mapping[str, str], *, http: HttpFn = urllib_transport):
        super().__init__(credentials, http=http)
        self.prefix = normalize_prefix(self.credentials['domain_prefix'])
        self._currency: str | None = None
        self._currency_loaded = False
        self._product_names: dict[str, str] = {}

    # -- transport ---------------------------------------------------------------------

    @property
    def _base_url(self) -> str:
        return f'https://{self.prefix}{HOST_SUFFIX}/api/{API_VERSION}'

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self.credentials["personal_token"]}'}

    def _get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        response = self.request('GET', f'{self._base_url}{path}', headers=self._headers(), params=params)
        payload = response.json()
        if not isinstance(payload, dict):
            raise PosError('Réponse inattendue de Lightspeed.')
        return payload

    def _retailer(self) -> dict[str, Any]:
        data = self._get('/retailer').get('data')
        return data if isinstance(data, dict) else {}

    # -- public API --------------------------------------------------------------------

    def test(self) -> str:
        retailer = self._retailer()
        self._remember_currency(retailer)
        return str(retailer.get('name') or retailer.get('domain_prefix') or self.prefix)

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        if until <= since:
            return
        if not self._currency_loaded:
            self._remember_currency(self._retailer())
        seen: set[str] = set()
        pages = 0
        start = since
        while start < until:
            end = min(start + WINDOW_S, until)
            offset = 0
            while True:
                if pages >= MAX_PAGES:
                    raise PosError('Lightspeed : trop de pages de ventes, synchronisation interrompue.')
                pages += 1
                page = self._search(start, end, offset)
                sales = page.get('data') or []
                for sale in sales:
                    if not isinstance(sale, dict):
                        continue
                    key = str(sale.get('id') or '')
                    if key and key in seen:
                        continue  # Offset paging may repeat a sale if the result set shifted.
                    if key:
                        seen.add(key)
                    yield from self._lines(sale, since, until)
                offset += len(sales)
                info = page.get('page_info') or {}
                total = page.get('total_count')
                if not sales or not info.get('has_next_page'):
                    break
                if isinstance(total, int) and offset >= total:
                    break
            start = end

    # -- helpers -----------------------------------------------------------------------

    def _remember_currency(self, retailer: Mapping[str, Any]) -> None:
        currency = retailer.get('currency')
        code = currency.get('code') if isinstance(currency, dict) else None
        self._currency = str(code).upper() if code else None
        self._currency_loaded = True

    def _search(self, start: float, end: float, offset: int) -> dict[str, Any]:
        params = {
            'type': 'sales',
            'date_from': iso_utc(start),
            'date_to': iso_utc(end),
            'page_size': PAGE_SIZE,
            'offset': offset,
        }
        response = self.request(
            'GET', f'{self._base_url}/search', headers=self._headers(), params=params, ok=(200, 400)
        )
        if response.status == 400:
            raise PosError('Lightspeed a refusé la recherche des ventes sur cette période (HTTP 400).')
        payload = response.json()
        if not isinstance(payload, dict):
            raise PosError('Réponse inattendue de Lightspeed.')
        return payload

    def _product_name(self, line: Mapping[str, Any]) -> str:
        product = line.get('product') if isinstance(line.get('product'), dict) else {}
        name = str(product.get('name') or line.get('product_name') or line.get('name') or '').strip()
        variant = str(product.get('variant_name') or line.get('variant_name') or '').strip()
        if name:
            if variant and variant.lower() not in name.lower():
                return f'{name} {variant}'
            return name
        if variant:
            return variant
        product_id = str(product.get('id') or line.get('product_id') or '').strip()
        if product_id:
            return self._lookup_product(product_id) or str(product.get('sku') or product.get('handle') or 'Produit inconnu')
        return str(product.get('sku') or product.get('handle') or 'Produit inconnu')

    def _lookup_product(self, product_id: str) -> str | None:
        if product_id in self._product_names:
            return self._product_names[product_id] or None
        name = ''
        if _UUID_RE.fullmatch(product_id):
            try:
                data = self._get(f'/products/{product_id}').get('data') or {}
            except PosAuthError:
                raise
            except PosError:
                data = {}  # Deleted product: keep the sale line, just without a name.
            if isinstance(data, dict):
                name = str(data.get('variant_name') or data.get('name') or '').strip()
        self._product_names[product_id] = name
        return name or None

    @staticmethod
    def _sale_status(sale: Mapping[str, Any]) -> str:
        state = str(sale.get('state') or '').strip().lower()
        status = str(sale.get('status') or '').strip().upper()
        if state == 'voided' or status == 'VOIDED':
            return 'cancelled'
        if state == 'closed' or status in _CLOSED_STATUSES:
            return 'paid'
        if state in _OPEN_STATES or status in _OPEN_STATUSES:
            return 'open'
        return 'open'

    def _lines(self, sale: Mapping[str, Any], since: float, until: float) -> Iterator[SaleLine]:
        stamp = sale.get('date') or sale.get('sale_date') or sale.get('created_at')
        if not stamp:
            return
        ts = parse_iso_datetime(str(stamp))
        if not since <= ts < until:
            return
        external_id = str(sale.get('id') or sale.get('invoice_number') or '')
        if not external_id:
            return
        sale_status = self._sale_status(sale)
        for index, line in enumerate(sale.get('line_items') or sale.get('register_sale_products') or []):
            if not isinstance(line, dict):
                continue
            pricing = line.get('pricing') if isinstance(line.get('pricing'), dict) else line
            tax = line.get('tax')
            if isinstance(tax, dict):
                tax_unit, tax_total = to_float(tax.get('amount')), to_float(tax.get('total'))
            else:
                tax_unit, tax_total = to_float(tax), to_float(line.get('tax_total'))
            quantity = to_float(line.get('quantity')) or 0.0
            unit_price = _sum(to_float(pricing.get('price')), tax_unit)
            total = _sum(to_float(pricing.get('total', pricing.get('price_total'))), tax_total)
            line_return = line.get('return') if isinstance(line.get('return'), dict) else {}
            is_return = _flag(line_return.get('is_return')) or _flag(line.get('is_return')) or quantity < 0
            status = sale_status
            if str(line.get('status') or '').upper() == 'VOIDED':
                status = 'cancelled'
            elif is_return and sale_status == 'paid':
                status = 'refunded'
            if is_return:
                quantity = abs(quantity)
                unit_price = abs(unit_price) if unit_price is not None else None
                total = abs(total) if total is not None else None
            yield SaleLine(
                external_id=external_id,
                line_no=index,
                ts=ts,
                product=self._product_name(line),
                quantity=quantity,
                unit_price=round(unit_price, 4) if unit_price is not None else None,
                total=round(total, 4) if total is not None else None,
                currency=self._currency,
                status=status,
            )
