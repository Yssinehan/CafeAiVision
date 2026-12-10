"""Clover — https://docs.clover.com/dev/docs/making-rest-api-calls

Auth: merchant-specific API token created in the Clover Merchant Dashboard
(Paramètres → Business Operations → API tokens), sent as ``Authorization: Bearer``,
plus the 13-character merchant id (mId). The REST host depends on the merchant's
region (api.clover.com, api.eu.clover.com, api.la.clover.com; sandbox
apisandbox.dev.clover.com), chosen from a fixed list — never typed as a URL.

Sales come from ``GET /v3/merchants/{mId}/orders`` with ``expand=lineItems`` and
``filter=createdTime>=…`` / ``filter=createdTime<…`` (epoch milliseconds), paginated
with ``offset`` / ``limit`` (hard limit 1000). Clover only serves 90 days per
time-filtered request, so longer ranges are split into 89-day windows. Amounts are
integers in the currency's minor unit (cents); ``unitQty`` is a fixed-point quantity
scaled by 1000, used only for items priced per unit.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterator

from ..base import MAX_PAGES, Connector, Field, PosError, SaleLine, to_float

REGION_HOSTS = {
    'us': 'https://api.clover.com',
    'eu': 'https://api.eu.clover.com',
    'la': 'https://api.la.clover.com',
    'sandbox': 'https://apisandbox.dev.clover.com',
}
REGION_ALIASES = {
    '': 'us', 'us': 'us', 'ca': 'us', 'na': 'us', 'usa': 'us', 'canada': 'us',
    'amerique du nord': 'us', 'amérique du nord': 'us',
    'eu': 'eu', 'europe': 'eu',
    'la': 'la', 'latam': 'la', 'amerique latine': 'la', 'amérique latine': 'la',
    'sandbox': 'sandbox', 'test': 'sandbox',
}
MERCHANT_ID_RE = re.compile(r'^[A-Z0-9]{13}$')
PAGE_SIZE = 1000  # Documented hard limit per request.
# Clover serves at most 90 days per time-filtered request and silently keeps only the
# most recent 90 days of a longer range; 89-day windows leave a margin for how Clover
# counts the boundary.
WINDOW_MS = 89 * 24 * 3600 * 1000
EXPAND = 'lineItems,lineItems.modifications'
# ISO 4217 currencies without minor unit; every other currency uses cents.
ZERO_DECIMAL = frozenset({'BIF', 'CLP', 'DJF', 'GNF', 'ISK', 'JPY', 'KMF', 'KRW', 'PYG',
                          'RWF', 'UGX', 'VND', 'VUV', 'XAF', 'XOF', 'XPF'})


def _elements(value: Any) -> list[Any]:
    """Expanded Clover collections are ``{"elements": [...]}``; accept a bare list too."""
    if isinstance(value, dict):
        value = value.get('elements')
    return value if isinstance(value, list) else []


class CloverConnector(Connector):
    id = 'clover'
    name = 'Clover'
    fields = (
        Field('api_token', 'Jeton API', placeholder='Jeton API Clover'),
        Field(
            'merchant_id',
            'Identifiant marchand (MID)',
            secret=False,
            placeholder='13 caractères, ex. 7R56PZ0Z0EAB1',
            help='Visible dans l’adresse du tableau de bord Clover, après /m/.',
        ),
        Field(
            'region',
            'Région',
            secret=False,
            required=False,
            placeholder='us',
            help='us (États-Unis/Canada), eu (Europe), la (Amérique latine) ou sandbox.',
        ),
    )
    docs_url = 'https://docs.clover.com/dev/docs/making-rest-api-calls'
    key_help = (
        'Tableau de bord marchand Clover → Paramètres → « Voir tous les paramètres » → '
        'Business Operations → API tokens → « Create new token », avec au minimum la '
        'permission de lecture des commandes (Orders Read) et des infos marchand.'
    )

    def __init__(self, credentials, **kwargs):
        super().__init__(credentials, **kwargs)
        region = self.credentials.get('region', '').strip().lower()
        if region not in REGION_ALIASES:
            raise PosError('Région Clover inconnue : choisissez us, eu, la ou sandbox.')
        self.base_url = REGION_HOSTS[REGION_ALIASES[region]]
        merchant_id = self.credentials['merchant_id'].strip().upper()
        if not MERCHANT_ID_RE.fullmatch(merchant_id):
            raise PosError('Identifiant marchand Clover invalide : 13 lettres ou chiffres attendus.')
        self.merchant_id = merchant_id

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self.credentials["api_token"]}'}

    def _url(self, suffix: str = '') -> str:
        return f'{self.base_url}/v3/merchants/{self.merchant_id}{suffix}'

    def test(self) -> str:
        merchant = self.request('GET', self._url(), headers=self._headers()).json() or {}
        return str(merchant.get('name') or 'Compte Clover')

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        # Work on integer epoch milliseconds: for an integer createdTime,
        # ms >= since*1000  <=>  ms >= ceil(since*1000) (same for until), so the
        # server filters and the client guard agree exactly and windows never drop
        # an order on a boundary.
        start_ms, until_ms = math.ceil(since * 1000), math.ceil(until * 1000)
        pages = 0
        while start_ms < until_ms:
            end_ms = min(start_ms + WINDOW_MS, until_ms)
            offset = 0
            while True:
                if pages >= MAX_PAGES:
                    raise PosError('Clover : trop de pages de commandes, synchronisation interrompue.')
                pages += 1
                params = {
                    'filter': [f'createdTime>={start_ms}', f'createdTime<{end_ms}'],
                    'expand': EXPAND,
                    'limit': PAGE_SIZE,
                    'offset': offset,
                }
                page = self.request('GET', self._url('/orders'), headers=self._headers(), params=params).json() or {}
                orders = _elements(page)
                for order in orders:
                    if isinstance(order, dict):
                        yield from self._lines(order, start_ms, end_ms)
                if len(orders) < PAGE_SIZE:
                    break
                offset += len(orders)
            start_ms = end_ms

    @staticmethod
    def _lines(order: dict[str, Any], start_ms: int, end_ms: int) -> Iterator[SaleLine]:
        created = to_float(order.get('createdTime'))
        if created is None or not order.get('id'):
            return
        if not start_ms <= created < end_ms:
            return
        ts = created / 1000.0
        currency = str(order.get('currency') or '').strip().upper() or None
        divisor = 1.0 if currency in ZERO_DECIMAL else 100.0
        order_status = _order_status(order)
        for index, item in enumerate(_elements(order.get('lineItems'))):
            if not isinstance(item, dict):
                continue
            name = str(item.get('name') or item.get('alternateName') or '').strip()
            variants = [
                str(mod.get('name') or '').strip()
                for mod in _elements(item.get('modifications'))
                if isinstance(mod, dict) and str(mod.get('name') or '').strip()
            ]
            product = ' '.join([name, *variants]).strip()
            unit_qty = to_float(item.get('unitQty'))
            quantity = unit_qty / 1000.0 if unit_qty is not None else 1.0
            price = to_float(item.get('price'))
            mods_total = sum(to_float(mod.get('amount')) or 0.0
                             for mod in _elements(item.get('modifications')) if isinstance(mod, dict))
            unit_cents = price + mods_total if price is not None else None
            unit_price = unit_cents / divisor if unit_cents is not None else None
            if order_status != 'cancelled' and (item.get('refunded') or item.get('exchanged')):
                status = 'refunded'
            else:
                status = order_status
            yield SaleLine(
                external_id=str(order['id']),
                line_no=index,
                ts=ts,
                product=product,
                quantity=quantity,
                unit_price=unit_price,
                total=round(unit_price * quantity, 6) if unit_price is not None else None,
                currency=currency,
                status=status,
            )


def _order_status(order: dict[str, Any]) -> str:
    if order.get('deletedTimestamp'):
        return 'cancelled'
    payment = str(order.get('paymentState') or '').upper()
    if payment in ('REFUNDED', 'CREDITED'):
        return 'refunded'
    if payment == 'PAID' or payment == 'PARTIALLY_REFUNDED':
        return 'paid'
    if payment in ('OPEN', 'PARTIALLY_PAID'):
        return 'open'
    # Older orders may lack paymentState: "locked" means payment was taken.
    state = str(order.get('state') or '').lower()
    return 'paid' if state in ('locked', 'paid') else 'open'
