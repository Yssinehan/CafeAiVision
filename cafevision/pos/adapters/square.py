"""Square POS — https://developer.squareup.com/docs/orders-api/manage-orders/search-orders

Auth: production personal access token (Developer Console → application →
Credentials → Production → « Production Access token »), sent as
``Authorization: Bearer`` with a pinned ``Square-Version`` header.

Sales come from ``POST /v2/orders/search`` (SearchOrders) on every location returned
by ``GET /v2/locations`` (at most 10 location ids per search). Orders are filtered
server-side on ``closed_at`` — which requires a ``state_filter`` on COMPLETED and/or
CANCELED and ``sort_field`` = ``CLOSED_AT`` — and paginated with an opaque ``cursor``
that must be sent back with the original query. Square's time range is inclusive on
both ends, so ``until`` is excluded client-side.

Refunds are separate *return orders* whose ``returns[].return_line_items`` list the
returned products (positive amounts); exchanges carry both ``line_items`` (new sale)
and ``returns`` in one order. Money amounts are integers in the currency's smallest
denomination (cents for EUR/USD, yen for JPY).
"""
from __future__ import annotations

import re
from typing import Any, Iterator

from ..base import MAX_PAGES, Connector, Field, PosError, SaleLine, iso_utc, parse_iso_datetime, to_float

BASE_URL = 'https://connect.squareup.com/v2'
SQUARE_VERSION = '2026-11-18'
PAGE_SIZE = 500  # SearchOrders default 500, max 1000.
MAX_LOCATIONS_PER_SEARCH = 10

# ISO 4217 minor-unit exponents that differ from the usual 2 decimals.
_ZERO_DECIMAL = frozenset(
    'BIF CLP DJF GNF ISK JPY KMF KRW PYG RWF UGX UYI VND VUV XAF XOF XPF'.split()
)
_THREE_DECIMAL = frozenset('BHD IQD JOD KWD LYD OMR TND'.split())
_FOUR_DECIMAL = frozenset('CLF UYW'.split())

# Square pre-fills the single variation of an item with this name; it adds no information.
_DEFAULT_VARIATION_NAMES = frozenset({'regular'})

_TOKEN_RE = re.compile(r'^[A-Za-z0-9._~+/=-]{10,512}$')


def _exponent(currency: str | None) -> int:
    code = (currency or '').upper()
    if code in _ZERO_DECIMAL:
        return 0
    if code in _THREE_DECIMAL:
        return 3
    if code in _FOUR_DECIMAL:
        return 4
    return 2


def _money(value: Any) -> tuple[float | None, str | None]:
    """Square ``Money`` → (amount in major units, ISO currency)."""
    if not isinstance(value, dict):
        return None, None
    currency = str(value.get('currency') or '').upper() or None
    amount = to_float(value.get('amount'))
    if amount is None:
        return None, currency
    exponent = _exponent(currency)
    return round(amount / 10 ** exponent, exponent), currency


def _product_name(item: dict[str, Any]) -> str:
    name = str(item.get('name') or '').strip()
    variant = str(item.get('variation_name') or '').strip()
    if variant and variant.lower() not in _DEFAULT_VARIATION_NAMES and variant.lower() != name.lower():
        if name and variant.lower().startswith(name.lower()):
            # Some sellers name variations after the item ("Lavender candle (small)").
            return variant
        return f'{name} {variant}'.strip()
    return name or variant or 'Article'


class SquareConnector(Connector):
    id = 'square'
    name = 'Square'
    fields = (
        Field(
            'access_token',
            'Jeton d’accès de production',
            placeholder='EAAA…',
            help='Jeton d’accès personnel Square (environnement Production, pas Sandbox).',
        ),
    )
    docs_url = 'https://developer.squareup.com/docs/build-basics/access-tokens'
    key_help = (
        'Connectez-vous sur developer.squareup.com/apps avec votre compte Square et ouvrez '
        '(ou créez) une application. Dans « Credentials », choisissez « Production » puis '
        'cliquez sur « Show » dans la case « Production Access token » et copiez le jeton.'
    )

    def __init__(self, credentials, **kwargs):
        super().__init__(credentials, **kwargs)
        if not _TOKEN_RE.match(self.credentials.get('access_token', '')):
            raise PosError('Jeton d’accès Square invalide : copiez-le sans espace ni retour à la ligne.')

    def _headers(self) -> dict[str, str]:
        return {
            'Authorization': f'Bearer {self.credentials["access_token"]}',
            'Square-Version': SQUARE_VERSION,
        }

    @staticmethod
    def _raise_on_errors(payload: Any) -> None:
        errors = payload.get('errors') if isinstance(payload, dict) else None
        if errors:
            codes = ', '.join(
                sorted({str(e.get('code') or e.get('category') or '?') for e in errors if isinstance(e, dict)})
            )
            raise PosError(f'Square a renvoyé une erreur ({codes or "inconnue"}).')

    def test(self) -> str:
        payload = self.request('GET', f'{BASE_URL}/merchants', headers=self._headers()).json() or {}
        self._raise_on_errors(payload)
        merchants = payload.get('merchant') or []
        merchant = merchants[0] if merchants and isinstance(merchants[0], dict) else {}
        return str(merchant.get('business_name') or merchant.get('id') or 'Compte Square')

    def _location_ids(self) -> list[str]:
        payload = self.request('GET', f'{BASE_URL}/locations', headers=self._headers()).json() or {}
        self._raise_on_errors(payload)
        ids = [str(loc['id']) for loc in payload.get('locations') or [] if isinstance(loc, dict) and loc.get('id')]
        return list(dict.fromkeys(ids))

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        if until <= since:
            return
        location_ids = self._location_ids()
        if not location_ids:
            raise PosError('Aucun point de vente trouvé sur ce compte Square.')
        query = {
            'filter': {
                'state_filter': {'states': ['COMPLETED', 'CANCELED']},
                'date_time_filter': {
                    'closed_at': {
                        'start_at': iso_utc(since, milliseconds=True),
                        'end_at': iso_utc(until, milliseconds=True),
                    }
                },
            },
            'sort': {'sort_field': 'CLOSED_AT', 'sort_order': 'ASC'},
        }
        pages = 0
        for start in range(0, len(location_ids), MAX_LOCATIONS_PER_SEARCH):
            body: dict[str, Any] = {
                'location_ids': location_ids[start:start + MAX_LOCATIONS_PER_SEARCH],
                'query': query,
                'limit': PAGE_SIZE,
                'return_entries': False,
            }
            while True:
                pages += 1
                if pages > MAX_PAGES:
                    raise PosError('Square : trop de pages de commandes, synchronisation interrompue.')
                page = self.request(
                    'POST', f'{BASE_URL}/orders/search', headers=self._headers(), json_body=body
                ).json() or {}
                self._raise_on_errors(page)
                for order in page.get('orders') or []:
                    if isinstance(order, dict):
                        yield from self._lines(order, since, until)
                cursor = page.get('cursor')
                if not cursor:
                    break
                body = {**body, 'cursor': cursor}

    @staticmethod
    def _lines(order: dict[str, Any], since: float, until: float) -> Iterator[SaleLine]:
        order_id = order.get('id')
        stamp = order.get('closed_at')
        if not order_id or not stamp:
            return
        ts = parse_iso_datetime(stamp)
        if not since <= ts < until:
            return
        state = str(order.get('state') or '').upper()
        if state == 'CANCELED':
            sale_status = 'cancelled'
        elif state in ('OPEN', 'DRAFT'):
            sale_status = 'open'
        else:
            sale_status = 'paid'
        _, order_currency = _money(order.get('total_money'))

        entries: list[tuple[dict[str, Any], str]] = [
            (item, sale_status) for item in order.get('line_items') or [] if isinstance(item, dict)
        ]
        return_status = 'cancelled' if sale_status == 'cancelled' else 'refunded'
        for ret in order.get('returns') or []:
            if isinstance(ret, dict):
                entries.extend(
                    (item, return_status) for item in ret.get('return_line_items') or [] if isinstance(item, dict)
                )

        for index, (item, status) in enumerate(entries):
            unit_price, unit_currency = _money(item.get('base_price_money'))
            total, total_currency = _money(item.get('total_money'))
            yield SaleLine(
                external_id=str(order_id),
                line_no=index,
                ts=ts,
                product=_product_name(item),
                quantity=to_float(item.get('quantity')) or 0.0,
                unit_price=unit_price,
                total=total,
                currency=total_currency or unit_currency or order_currency,
                status=status,
            )
