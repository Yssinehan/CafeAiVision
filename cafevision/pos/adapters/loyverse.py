"""Loyverse POS — https://developer.loyverse.com/docs/

Auth: personal access token (Back Office → Paramètres → Jetons d'accès), sent as
``Authorization: Bearer``. Sales come from ``GET /v1.0/receipts`` filtered on
``created_at_min`` / ``created_at_max`` and paginated with an opaque ``cursor``.
"""
from __future__ import annotations

from typing import Any, Iterator

from ..base import MAX_PAGES, Connector, Field, PosError, SaleLine, iso_utc, parse_iso_datetime, to_float

BASE_URL = 'https://api.loyverse.com/v1.0'
PAGE_SIZE = 250


class LoyverseConnector(Connector):
    id = 'loyverse'
    name = 'Loyverse'
    fields = (
        Field('access_token', 'Jeton d’accès', placeholder='Jeton Loyverse'),
    )
    docs_url = 'https://developer.loyverse.com/docs/'
    key_help = 'Back Office Loyverse → Paramètres → Jetons d’accès → « + Ajouter un jeton d’accès ».'

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self.credentials["access_token"]}'}

    def test(self) -> str:
        merchant = self.request('GET', f'{BASE_URL}/merchant/', headers=self._headers()).json()
        return str(merchant.get('business_name') or merchant.get('email') or 'Compte Loyverse')

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        params: dict[str, Any] = {
            'created_at_min': iso_utc(since, milliseconds=True),
            'created_at_max': iso_utc(until, milliseconds=True),
            'limit': PAGE_SIZE,
        }
        for _ in range(MAX_PAGES):
            page = self.request('GET', f'{BASE_URL}/receipts', headers=self._headers(), params=params).json()
            for receipt in page.get('receipts') or []:
                yield from self._lines(receipt, since, until)
            cursor = page.get('cursor')
            if not cursor:
                return
            params = {'cursor': cursor, 'limit': PAGE_SIZE}
        raise PosError('Loyverse : trop de pages de tickets, synchronisation interrompue.')

    @staticmethod
    def _lines(receipt: dict[str, Any], since: float, until: float) -> Iterator[SaleLine]:
        stamp = receipt.get('receipt_date') or receipt.get('created_at')
        if not stamp:
            return
        ts = parse_iso_datetime(stamp)
        if not since <= ts < until:
            return
        if receipt.get('cancelled_at'):
            status = 'cancelled'
        elif str(receipt.get('receipt_type', 'SALE')).upper() == 'REFUND':
            status = 'refunded'
        else:
            status = 'paid'
        for index, item in enumerate(receipt.get('line_items') or []):
            name = str(item.get('item_name') or '').strip()
            variant = str(item.get('variant_name') or '').strip()
            yield SaleLine(
                external_id=str(receipt.get('receipt_number') or receipt.get('id')),
                line_no=index,
                ts=ts,
                product=f'{name} {variant}'.strip() if variant else name,
                quantity=to_float(item.get('quantity')) or 0.0,
                unit_price=to_float(item.get('price')),
                total=to_float(item.get('total_money')),
                currency=None,
                status=status,
            )
