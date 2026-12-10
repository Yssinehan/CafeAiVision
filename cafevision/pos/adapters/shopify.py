"""Shopify (Shopify POS + online orders) — https://shopify.dev/docs/api/admin-graphql

Auth, two ways, both created by the merchant for their own store:

* **Dev Dashboard app** (the only option for apps created since 1 January 2026): the
  merchant creates an app at https://dev.shopify.com/dashboard/, selects the
  ``read_orders`` scope on the app version, releases and installs it on the store, then
  copies *Client ID* / *Client secret* (Settings → Credentials). We exchange them for a
  24 h token with the client credentials grant:
  ``POST https://{shop}.myshopify.com/admin/oauth/access_token`` (form-encoded
  ``grant_type=client_credentials``, ``client_id``, ``client_secret``).
  Docs: https://shopify.dev/docs/apps/build/dev-dashboard/get-api-access-tokens
* **Legacy custom app** created in the Shopify admin before 2026: its Admin API access
  token (``shpat_…``) is pasted directly.

Every call is a GraphQL ``POST /admin/api/{API_VERSION}/graphql.json`` with the
``X-Shopify-Access-Token`` header. Sales come from the ``orders`` query filtered on
``processed_at`` (search syntax), sorted by ``PROCESSED_AT`` and paginated with
``pageInfo.endCursor``. Money fields are ``MoneyBag.shopMoney`` (Decimal strings in major
units, shop currency). Without the ``read_all_orders`` scope Shopify only exposes the
last 60 days of orders.
"""
from __future__ import annotations

import math
import re
import time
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

# Latest stable version on 2026-12-09, accessible until 2027-10-16
# (https://shopify.dev/docs/api/usage/versioning). Shopify "falls forward" to the oldest
# supported version once it expires, so an outdated string degrades rather than breaks.
API_VERSION = '2026-10'

# A single query may not exceed a requested cost of 1,000 points. Rough estimate for the
# query below: 15 orders × (lineItems 2 + 10 × ~5 objects + a few objects) ≈ 850.
PAGE_SIZE = 15
LINE_PAGE_SIZE = 10
EXTRA_LINE_PAGE_SIZE = 100
THROTTLE_RETRIES = 3
THROTTLE_WAIT_S = 2.0

_HANDLE_RE = re.compile(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?')
_SOURCE_RE = re.compile(r'[a-z0-9_-]{1,64}')

_LINE_FIELDS = """
        title
        variantTitle
        quantity
        currentQuantity
        originalUnitPriceSet { shopMoney { amount currencyCode } }
        discountedTotalSet { shopMoney { amount currencyCode } }
"""

ORDERS_QUERY = """
query CafeVisionOrders($first: Int!, $after: String, $query: String, $lines: Int!) {
  orders(first: $first, after: $after, query: $query, sortKey: PROCESSED_AT) {
    pageInfo { hasNextPage endCursor }
    nodes {
      id
      name
      processedAt
      createdAt
      cancelledAt
      test
      sourceName
      displayFinancialStatus
      currencyCode
      lineItems(first: $lines) {
        pageInfo { hasNextPage endCursor }
        nodes {%s}
      }
    }
  }
}
""" % _LINE_FIELDS

LINE_ITEMS_QUERY = """
query CafeVisionOrderLines($id: ID!, $first: Int!, $after: String) {
  order(id: $id) {
    lineItems(first: $first, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {%s}
    }
  }
}
""" % _LINE_FIELDS

SHOP_QUERY = 'query CafeVisionShop { shop { name myshopifyDomain currencyCode } }'

# OrderDisplayFinancialStatus → SaleLine.status (cancellation is checked first).
_FINANCIAL_STATUS = {
    'PAID': 'paid',
    'PARTIALLY_REFUNDED': 'paid',
    'REFUNDED': 'refunded',
    'PENDING': 'open',
    'AUTHORIZED': 'open',
    'PARTIALLY_PAID': 'open',
    'VOIDED': 'cancelled',
    'EXPIRED': 'cancelled',
}

_TOKEN_ERRORS = {
    'shop_not_permitted': 'Shopify : cette app n’appartient pas à la même organisation que la boutique.',
    'application_cannot_be_found': 'Shopify : Client ID introuvable ; recopiez-le depuis Settings du Dev Dashboard.',
    'app_not_installed': 'Shopify : l’app n’est pas installée sur cette boutique ; installez-la depuis le Dev Dashboard.',
}


def normalize_shop(value: str) -> str:
    """User input → ``handle.myshopify.com``; anything else is refused (SSRF guard).

    Accepts ``handle``, ``handle.myshopify.com``, ``https://handle.myshopify.com/`` and
    ``https://admin.shopify.com/store/handle``.
    """
    text = (value or '').strip().lower()
    if text.startswith('http://'):
        raise PosError('L’adresse de la boutique Shopify doit utiliser https://')
    if text.startswith('https://'):
        text = text[len('https://'):]
    text = text.rstrip('/')
    if text.startswith('admin.shopify.com/store/'):
        # Admin URLs may carry a page path (…/store/handle/orders); only the handle is kept.
        text = re.split(r'[/?#]', text[len('admin.shopify.com/store/'):], maxsplit=1)[0]
    elif text.endswith('.myshopify.com'):
        text = text[: -len('.myshopify.com')]
    if not _HANDLE_RE.fullmatch(text):
        raise PosError(
            'Adresse de boutique Shopify invalide : indiquez l’adresse en '
            '« votre-boutique.myshopify.com » (Paramètres → Domaines).'
        )
    return f'{text}.myshopify.com'


def _money(money_bag: Any) -> tuple[float | None, str | None]:
    shop_money = (money_bag or {}).get('shopMoney') or {}
    return to_float(shop_money.get('amount')), shop_money.get('currencyCode')


def _gid_tail(gid: str) -> str:
    """``gid://shopify/Order/123`` → ``123`` (falls back to the full value)."""
    return gid.rsplit('/', 1)[-1] if gid.startswith('gid://') else gid


class ShopifyConnector(Connector):
    id = 'shopify'
    name = 'Shopify'
    fields = (
        Field(
            'shop',
            'Adresse de la boutique',
            secret=False,
            placeholder='ma-boutique.myshopify.com',
            help='L’adresse en .myshopify.com (Shopify → Paramètres → Domaines).',
        ),
        Field(
            'client_id',
            'Client ID (app du Dev Dashboard)',
            secret=False,
            required=False,
            help='Dev Dashboard → votre app → Settings → Credentials.',
        ),
        Field(
            'client_secret',
            'Client secret (app du Dev Dashboard)',
            required=False,
            help='Dev Dashboard → votre app → Settings → Credentials.',
        ),
        Field(
            'access_token',
            'Jeton Admin API (ancienne app, shpat_…)',
            required=False,
            placeholder='shpat_…',
            help='Uniquement pour une app personnalisée créée dans l’admin Shopify avant 2026.',
        ),
        Field(
            'source',
            'Canal de vente',
            secret=False,
            required=False,
            placeholder='pos',
            help='Laisser vide pour toutes les commandes ; « pos » pour les seules ventes en caisse.',
        ),
    )
    docs_url = 'https://shopify.dev/docs/apps/build/dev-dashboard/get-api-access-tokens'
    key_help = (
        'Sur dev.shopify.com : Apps → « Create app », ajoutez le scope read_orders dans la version puis '
        '« Release », dans Settings → Access requests → Protected customer data → « Manage » cochez '
        '« Customer data » et enregistrez, installez l’app sur votre boutique et copiez Client ID et '
        'Client secret depuis Settings. Une app personnalisée créée dans l’admin avant 2026 peut aussi '
        'fournir directement son jeton Admin API (shpat_…).'
    )

    _sleep = staticmethod(time.sleep)  # Patched in tests.

    def __init__(self, credentials: Mapping[str, str], *, http: HttpFn = urllib_transport):
        super().__init__(credentials, http=http)
        self.shop = normalize_shop(self.credentials['shop'])
        has_token = bool(self.credentials.get('access_token'))
        has_client = bool(self.credentials.get('client_id')) and bool(self.credentials.get('client_secret'))
        if not has_token and not has_client:
            raise PosError(
                'Shopify : renseignez le Client ID et le Client secret de votre app '
                '(ou le jeton Admin API d’une ancienne app).'
            )
        source = self.credentials.get('source', '').lower()
        if source and not _SOURCE_RE.fullmatch(source):
            raise PosError('Shopify : canal de vente invalide (lettres, chiffres, « _ » ou « - »).')
        self.source = source or None
        self._token: str | None = self.credentials.get('access_token') or None
        self._token_expires_at = float('inf') if self._token else 0.0

    # -- transport ---------------------------------------------------------------------

    @property
    def _base_url(self) -> str:
        return f'https://{self.shop}'

    def _access_token(self) -> str:
        if self._token and time.time() < self._token_expires_at:
            return self._token
        response = self.request(
            'POST',
            f'{self._base_url}/admin/oauth/access_token',
            form={
                'grant_type': 'client_credentials',
                'client_id': self.credentials['client_id'],
                'client_secret': self.credentials['client_secret'],
            },
            ok=(200, 400, 404),
        )
        if response.status == 404 and not any(code in response.body.decode('utf-8', 'replace') for code in _TOKEN_ERRORS):
            raise PosError('Shopify : boutique introuvable ; vérifiez l’adresse en .myshopify.com.')
        payload = response.json() if response.status == 200 else {}
        token = payload.get('access_token') if isinstance(payload, dict) else None
        if not token:
            raw = response.body.decode('utf-8', 'replace')
            for code, message in _TOKEN_ERRORS.items():
                if code in raw:
                    raise PosAuthError(message)
            raise PosAuthError('Shopify a refusé le Client ID / Client secret.')
        expires_in = to_float(payload.get('expires_in')) or 86399.0
        self._token = str(token)
        self._token_expires_at = time.time() + max(expires_in - 60.0, 0.0)
        return self._token

    def _graphql(self, query: str, variables: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = {'query': query, 'variables': dict(variables or {})}
        for attempt in range(THROTTLE_RETRIES + 1):
            response = self.request(
                'POST',
                f'{self._base_url}/admin/api/{API_VERSION}/graphql.json',
                headers={'X-Shopify-Access-Token': self._access_token()},
                json_body=body,
            )
            payload = response.json()
            if not isinstance(payload, dict):
                raise PosError('Réponse inattendue de Shopify.')
            errors = payload.get('errors')
            if not errors:
                return payload.get('data') or {}
            codes = {
                str((err.get('extensions') or {}).get('code') or '').upper()
                for err in (errors if isinstance(errors, list) else [])
                if isinstance(err, dict)
            }
            if 'THROTTLED' in codes and attempt < THROTTLE_RETRIES:
                self._sleep(THROTTLE_WAIT_S)
                continue
            if 'THROTTLED' in codes:
                raise PosError('Shopify limite le nombre de requêtes ; nouvel essai plus tard.')
            messages = ' '.join(
                str(err.get('message') or '') for err in (errors if isinstance(errors, list) else []) if isinstance(err, dict)
            ).lower()
            if 'not approved to' in messages:
                # Orders are protected customer data: the app needs that access request too.
                raise PosAuthError(
                    'Shopify : l’app n’a pas accès aux données client protégées ; dans le Dev Dashboard, '
                    'Settings → Access requests → Protected customer data → cochez « Customer data ».'
                )
            if 'ACCESS_DENIED' in codes:
                raise PosAuthError(
                    'Shopify refuse l’accès aux commandes : ajoutez le scope read_orders à l’app '
                    'puis réinstallez-la.'
                )
            detail = ', '.join(sorted(code for code in codes if code))
            raise PosError(f'Shopify a renvoyé une erreur GraphQL ({detail or "inconnue"}).')
        raise PosError('Shopify limite le nombre de requêtes ; nouvel essai plus tard.')  # pragma: no cover

    # -- contract ------------------------------------------------------------------------

    def test(self) -> str:
        shop = self._graphql(SHOP_QUERY).get('shop') or {}
        return str(shop.get('name') or shop.get('myshopifyDomain') or self.shop)

    def _search_query(self, since: float, until: float) -> str:
        # Whole seconds; widen the window outward and let _lines() apply the exact bounds.
        terms = [
            f"processed_at:>='{iso_utc(math.floor(since))}'",
            f"processed_at:<'{iso_utc(math.ceil(until))}'",
        ]
        if self.source:
            terms.append(f'source_name:{self.source}')
        return ' AND '.join(terms)

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        variables: dict[str, Any] = {
            'first': PAGE_SIZE,
            'after': None,
            'query': self._search_query(since, until),
            'lines': LINE_PAGE_SIZE,
        }
        for _ in range(MAX_PAGES):
            orders = self._graphql(ORDERS_QUERY, variables).get('orders') or {}
            for order in orders.get('nodes') or []:
                yield from self._lines(order, since, until)
            page_info = orders.get('pageInfo') or {}
            cursor = page_info.get('endCursor')
            if not page_info.get('hasNextPage') or not cursor:
                return
            variables = {**variables, 'after': cursor}
        raise PosError('Shopify : trop de pages de commandes, synchronisation interrompue.')

    def _all_line_items(self, order: dict[str, Any]) -> list[dict[str, Any]]:
        connection = order.get('lineItems') or {}
        items = list(connection.get('nodes') or [])
        page_info = connection.get('pageInfo') or {}
        for _ in range(MAX_PAGES):
            if not page_info.get('hasNextPage') or not page_info.get('endCursor'):
                return items
            data = self._graphql(
                LINE_ITEMS_QUERY,
                {'id': order['id'], 'first': EXTRA_LINE_PAGE_SIZE, 'after': page_info['endCursor']},
            )
            connection = (data.get('order') or {}).get('lineItems') or {}
            items.extend(connection.get('nodes') or [])
            page_info = connection.get('pageInfo') or {}
        raise PosError('Shopify : trop de lignes dans une commande, synchronisation interrompue.')

    def _lines(self, order: dict[str, Any], since: float, until: float) -> Iterator[SaleLine]:
        if order.get('test'):
            return  # Test orders (Bogus gateway, test mode) are not real sales.
        stamp = order.get('processedAt') or order.get('createdAt')
        if not stamp or not order.get('id'):
            return
        ts = parse_iso_datetime(stamp)
        if not since <= ts < until:
            return
        financial = str(order.get('displayFinancialStatus') or '').upper()
        if order.get('cancelledAt'):
            order_status = 'cancelled'
        else:
            order_status = _FINANCIAL_STATUS.get(financial, 'open')
        external_id = _gid_tail(str(order['id']))
        for index, item in enumerate(self._all_line_items(order)):
            title = str(item.get('title') or '').strip()
            variant = str(item.get('variantTitle') or '').strip()
            if variant.lower() == 'default title':
                variant = ''
            ordered = to_float(item.get('quantity')) or 0.0
            current = to_float(item.get('currentQuantity'))
            unit_price, currency = _money(item.get('originalUnitPriceSet'))
            total, total_currency = _money(item.get('discountedTotalSet'))
            status, quantity = order_status, ordered
            if order_status == 'paid' and current is not None and current < ordered:
                if current <= 0:
                    # Whole line refunded (or removed by an order edit).
                    status = 'refunded' if financial == 'PARTIALLY_REFUNDED' else 'cancelled'
                else:
                    # Partial refund/removal: report only the units the customer kept.
                    if total is not None and ordered:
                        total = round(total * current / ordered, 2)
                    quantity = current
            yield SaleLine(
                external_id=external_id,
                line_no=index,
                ts=ts,
                product=f'{title} {variant}'.strip() if variant else title,
                quantity=quantity,
                unit_price=unit_price,
                total=total,
                currency=currency or total_currency or order.get('currencyCode'),
                status=status,
            )
