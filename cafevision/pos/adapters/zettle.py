"""Zettle by PayPal — https://developer.zettle.com/docs/

Auth (self-hosted app, "assertion grant"): the merchant creates an API key in
my.zettle.com → Intégrations → Clés API with the ``READ:PURCHASE`` scope; a client ID
is shown with it. Both are exchanged at ``POST https://oauth.zettle.com/token``
(form: ``grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer``, ``client_id``,
``assertion``) for a bearer token valid 7200 s, without refresh token.

Sales come from ``GET https://purchase.izettle.com/purchases/v2`` filtered on
``startDate`` (inclusive) / ``endDate`` (exclusive, UTC) and paginated with
``lastPurchaseHash`` until a page comes back empty. Amounts are integers in minor
currency units. A refund is a separate purchase with ``refund: true`` and negative
quantities; the refunded original keeps its lines (``refunded: true``) and is still
reported as paid so the refund is not counted twice. Line totals are net of the row
discount (``discountValue``) and of the purchase discount (``discounts[].value``),
which is spread over the rows pro rata, as documented in purchase.adoc.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterator

from ..base import (
    MAX_PAGES,
    Connector,
    Field,
    PosAuthError,
    PosError,
    SaleLine,
    iso_utc,
    parse_iso_datetime,
    to_float,
)

TOKEN_URL = 'https://oauth.zettle.com/token'
PURCHASES_URL = 'https://purchase.izettle.com/purchases/v2'
JWT_BEARER_GRANT = 'urn:ietf:params:oauth:grant-type:jwt-bearer'
PAGE_SIZE = 1000  # Documented range 1–1000.
TOKEN_MARGIN_S = 60.0

_JWT_SHAPE = re.compile(r'^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*$')
_OFFSET_NO_COLON = re.compile(r'([+-]\d{2})(\d{2})$')
# ISO 4217 currencies without minor unit (Zettle markets all use 2 decimals today).
_ZERO_DECIMAL = frozenset({'BIF', 'CLP', 'DJF', 'GNF', 'ISK', 'JPY', 'KMF', 'KRW', 'PYG',
                           'RWF', 'UGX', 'VND', 'VUV', 'XAF', 'XOF', 'XPF'})
_THREE_DECIMAL = frozenset({'BHD', 'IQD', 'JOD', 'KWD', 'LYD', 'OMR', 'TND'})
_AUTH_ERRORS = ('invalid_grant', 'invalid_client', 'unauthorized_client', 'invalid_scope')


def _minor_divisor(currency: str | None) -> int:
    code = (currency or '').upper()
    if code in _ZERO_DECIMAL:
        return 1
    if code in _THREE_DECIMAL:
        return 1000
    return 100


def _parse_ts(value: str) -> float:
    # Zettle writes offsets as "+0000"; normalise to "+00:00" for older Pythons.
    return parse_iso_datetime(_OFFSET_NO_COLON.sub(r'\1:\2', value.strip()))


class ZettleConnector(Connector):
    id = 'zettle'
    name = 'Zettle by PayPal'
    fields = (
        Field('api_key', 'Clé API', placeholder='eyJraWQiOi…',
              help='Clé créée avec l’autorisation « READ:PURCHASE » (lecture des achats).'),
        Field('client_id', 'Identifiant client (client ID)', secret=False,
              placeholder='c55de605-48b6-42ef-b69e-cd9d14ded15a',
              help='Affiché avec la clé API au moment de sa création.'),
    )
    docs_url = 'https://developer.zettle.com/docs/api/purchase/overview'
    key_help = (
        'Sur my.zettle.com → Intégrations → Outils d’intégration → Clés API → « Créer une clé API », '
        'cochez l’autorisation READ:PURCHASE puis copiez la clé et l’identifiant client affichés.'
    )

    def __init__(self, credentials, **kwargs) -> None:
        super().__init__(credentials, **kwargs)
        if not _JWT_SHAPE.match(self.credentials['api_key']):
            raise PosError('Zettle : la clé API ne ressemble pas à une clé Zettle (format JWT attendu).')
        self._token: str | None = None
        self._token_expiry = 0.0

    # --- auth -----------------------------------------------------------------
    def _access_token(self) -> str:
        if self._token and time.time() < self._token_expiry:
            return self._token
        response = self.request(
            'POST',
            TOKEN_URL,
            form={
                'grant_type': JWT_BEARER_GRANT,
                'client_id': self.credentials['client_id'],
                'assertion': self.credentials['api_key'],
            },
            ok=(200, 400),
        )
        payload = response.json()
        if not isinstance(payload, dict):
            payload = {}
        if response.status == 400:
            if str(payload.get('error') or '') in _AUTH_ERRORS:
                raise PosAuthError(
                    'Zettle a refusé la clé API (clé révoquée, invalide ou identifiant client incorrect).'
                )
            raise PosError('Zettle a refusé la demande de jeton (HTTP 400).')
        token = payload.get('access_token')
        if not token:
            raise PosError('Zettle : réponse sans jeton d’accès.')
        lifetime = to_float(payload.get('expires_in')) or 7200.0
        self._token = str(token)
        self._token_expiry = time.time() + max(lifetime - TOKEN_MARGIN_S, 0.0)
        return self._token

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self._access_token()}'}

    # --- contract -------------------------------------------------------------
    def test(self) -> str:
        # The Purchase API exposes no shop name; this call proves the READ:PURCHASE scope.
        self.request('GET', PURCHASES_URL, headers=self._headers(),
                     params={'limit': 1, 'descending': 'true'}).json()
        return 'Compte Zettle'

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        base_params: dict[str, Any] = {
            'startDate': iso_utc(since, milliseconds=True),
            'endDate': iso_utc(until, milliseconds=True),
            'limit': PAGE_SIZE,
            'descending': 'false',
        }
        params = dict(base_params)
        seen_hash: str | None = None
        for _ in range(MAX_PAGES):
            page = self.request('GET', PURCHASES_URL, headers=self._headers(), params=params).json()
            if not isinstance(page, dict):
                raise PosError('Zettle : réponse inattendue de l’API des achats.')
            purchases = page.get('purchases') or []
            for purchase in purchases:
                yield from self._lines(purchase, since, until)
            last_hash = page.get('lastPurchaseHash')
            if not purchases or not last_hash or last_hash == seen_hash:
                return
            seen_hash = str(last_hash)
            params = {**base_params, 'lastPurchaseHash': seen_hash}
        raise PosError('Zettle : trop de pages d’achats, synchronisation interrompue.')

    @staticmethod
    def _lines(purchase: Any, since: float, until: float) -> Iterator[SaleLine]:
        if not isinstance(purchase, dict):
            return
        stamp = purchase.get('timestamp') or purchase.get('created')
        purchase_id = purchase.get('purchaseUUID1') or purchase.get('purchaseUUID')
        if not stamp or not purchase_id:
            return
        ts = _parse_ts(str(stamp))
        if not since <= ts < until:
            return
        currency = str(purchase.get('currency') or '').upper() or None
        divisor = _minor_divisor(currency)
        status = 'refunded' if purchase.get('refund') else 'paid'
        items = [item for item in purchase.get('products') or [] if isinstance(item, dict)]

        # Row nets (minor units): unitPrice × qty − discountValue (row discount, whole row).
        rows: list[tuple[dict[str, Any], float, float | None, float | None]] = []
        for item in items:
            quantity = abs(to_float(item.get('quantity')) or 0.0)
            unit_minor = to_float(item.get('unitPrice'))
            net = None
            if unit_minor is not None:
                discount = abs(to_float(item.get('discountValue')) or 0.0)
                net = max(abs(unit_minor) * quantity - discount, 0.0)
            rows.append((item, quantity, unit_minor, net))

        # Purchase-level discount ("discounts[].value") is spread over the rows in
        # proportion to each row's (already discounted) price, as the docs describe.
        purchase_discount = 0.0
        for entry in purchase.get('discounts') or []:
            if isinstance(entry, dict):
                purchase_discount += abs(to_float(entry.get('value')) or 0.0)
        rows_sum = sum(net for _, _, _, net in rows if net is not None)
        share = min(purchase_discount / rows_sum, 1.0) if purchase_discount and rows_sum > 0 else 0.0

        for index, (item, quantity, unit_minor, net) in enumerate(rows):
            name = str(item.get('name') or '').strip()
            variant = str(item.get('variantName') or '').strip()
            if not name:
                name = {'CUSTOM_AMOUNT': 'Montant libre', 'GIFTCARD': 'Carte cadeau'}.get(
                    str(item.get('type') or '').upper(), 'Article')
            product = f'{name} {variant}' if variant and variant.lower() != name.lower() else name
            unit_price = abs(unit_minor) / divisor if unit_minor is not None else None
            total = round(net * (1.0 - share) / divisor, 4) if net is not None else None
            yield SaleLine(
                external_id=str(purchase_id),
                line_no=index,
                ts=ts,
                product=product,
                quantity=quantity,
                unit_price=unit_price,
                total=total,
                currency=currency,
                status=status,
            )
