"""Hiboutik — https://faq.hiboutik.com/en/api-development/api-getting-started-authorization-api-credentials

Auth: HTTP Basic with the API login (the user's e-mail) and the API key, both shown in
the back office under Paramètres → API. The base URL is per account:
``https://{compte}.hiboutik.com/api``. The API user's rights (Paramètres → Utilisateurs →
Gestion des accès) limit what the key can read.

Sales come from ``GET /closed_sales/{store_id}/{yyyy}/{mm}/{dd}`` (one call per store and
per local day, paginated with ``?p=`` at 250 results per page), then the lines of each
sale from ``GET /sales/{sale_id}`` (``line_items``). Stores come from ``GET /stores``.
Dates are local wall-clock times without offset, so the shop's time zone is a setting.
Amounts are decimal values in major currency units. A void or return is recorded by
Hiboutik as another closed sale with negative quantities; those lines are reported as
``refunded`` and the original sale stays ``paid`` so nothing is counted twice.

Hiboutik caps API calls per shop (10 000 per month at the time of writing), and each
sale costs one detail call unless the list already carries ``line_items``.
"""
from __future__ import annotations

import base64
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..base import MAX_PAGES, Connector, Field, HttpResponse, PosError, SaleLine, parse_iso_datetime, to_float

PAGE_SIZE = 250  # Documented: "Results per page : 250".
DEFAULT_TIMEZONE = 'Europe/Paris'
MAX_DAYS = 400  # One closed_sales call per store and per day: keep a sync bounded.

_ACCOUNT = re.compile(r'^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$')
_ACCOUNT_URL = re.compile(r'^(?:https://)?([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)\.hiboutik\.com/?(?:api/?)?$')
_STORE_ID = re.compile(r'^[0-9]{1,9}$')
_TIMEZONE = re.compile(r'^(?:UTC|[A-Za-z_]+(?:/[A-Za-z0-9_+-]+){1,2})$')
_CURRENCY = re.compile(r'^[A-Z]{3}$')
_CONTENT_RANGE = re.compile(r'(\d+)\s*-\s*(\d+)\s*/\s*(\d+)')
_LOCAL_FORMATS = ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%dT%H:%M:%S')


def account_subdomain(value: str) -> str:
    """Return the validated account name (``moncafe`` for ``moncafe.hiboutik.com``)."""
    text = value.strip().lower()
    match = _ACCOUNT_URL.match(text)
    if match:
        text = match.group(1)
    if not _ACCOUNT.match(text):
        raise PosError(
            'Nom de compte Hiboutik invalide : indiquez seulement le nom de votre compte '
            '(par exemple « moncafe » pour https://moncafe.hiboutik.com).'
        )
    return text


class HiboutikConnector(Connector):
    id = 'hiboutik'
    name = 'Hiboutik'
    fields = (
        Field('account', 'Nom du compte', secret=False, placeholder='moncafe',
              help='La partie avant .hiboutik.com dans l’adresse de votre caisse.'),
        Field('login', 'Login API (e-mail)', secret=False, placeholder='vous@exemple.fr'),
        Field('api_key', 'Clé API', placeholder='Clé API Hiboutik'),
        Field('store_id', 'Numéro de boutique', secret=False, required=False, placeholder='1',
              help='Laissez vide pour importer toutes les boutiques du compte.'),
        Field('timezone', 'Fuseau horaire de la boutique', secret=False, required=False,
              placeholder=DEFAULT_TIMEZONE),
    )
    docs_url = 'https://faq.hiboutik.com/en/api-development/api-getting-started-authorization-api-credentials'
    # 10 000 calls per shop per month: sync hourly and never re-read known tickets.
    min_sync_interval_s = 3600.0
    key_help = (
        'Dans Hiboutik, menu Paramètres → API : copiez le login API (votre e-mail) et la clé API. '
        'L’utilisateur doit avoir accès aux ventes dans Paramètres → Utilisateurs → Gestion des accès. '
        'Synchronisation toutes les heures pour ménager le quota Hiboutik (10 000 appels par mois).'
    )

    def __init__(self, credentials, **kwargs):
        super().__init__(credentials, **kwargs)
        self.account = account_subdomain(self.credentials['account'])
        self.base_url = f'https://{self.account}.hiboutik.com/api'
        store = self.credentials.get('store_id', '')
        if store and not _STORE_ID.match(store):
            raise PosError('Numéro de boutique Hiboutik invalide : indiquez un nombre (par exemple 1).')
        self.store_id = int(store) if store else None
        self.tz = _zone(self.credentials.get('timezone') or DEFAULT_TIMEZONE)

    def _headers(self) -> dict[str, str]:
        pair = f'{self.credentials["login"]}:{self.credentials["api_key"]}'.encode('utf-8')
        return {'Authorization': 'Basic ' + base64.b64encode(pair).decode('ascii')}

    def _get(self, path: str, params: dict[str, Any] | None = None) -> HttpResponse:
        return self.request('GET', self.base_url + path, headers=self._headers(), params=params)

    def _stores(self) -> list[dict[str, Any]]:
        stores = self._get('/stores').json()
        if not isinstance(stores, list):
            raise PosError('Hiboutik : liste des boutiques illisible.')
        return [s for s in stores if isinstance(s, dict)]

    def test(self) -> str:
        stores = self._stores()
        if self.store_id is not None:
            stores = [s for s in stores if str(s.get('store_id')) == str(self.store_id)]
            if not stores:
                raise PosError(f'Hiboutik : la boutique n° {self.store_id} est introuvable sur ce compte.')
        names = [str(s.get('store_name')).strip() for s in stores if str(s.get('store_name') or '').strip()]
        return ', '.join(names) if names else f'Compte Hiboutik {self.account}'

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        if until <= since:
            return
        days = self._local_days(since, until)
        if self.store_id is not None:
            store_ids = [self.store_id]
        else:
            store_ids = [int(s['store_id']) for s in self._stores() if _STORE_ID.match(str(s.get('store_id', '')))]
        seen: set[str] = set()
        for store_id in store_ids:
            for day in days:
                for summary in self._closed_sales(store_id, day):
                    sale_id = str(summary.get('sale_id') or '').strip()
                    if not sale_id.isdigit() or sale_id in seen:
                        continue
                    seen.add(sale_id)
                    if sale_id in self.known_ids:
                        continue  # Already stored; a later void arrives as a new sale.
                    sale = summary if isinstance(summary.get('line_items'), list) else self._sale(sale_id)
                    if sale is not None:
                        yield from self._lines(sale, since, until)

    def _local_days(self, since: float, until: float) -> list[date]:
        first = datetime.fromtimestamp(since, tz=timezone.utc).astimezone(self.tz).date()
        last = datetime.fromtimestamp(until - 1e-6, tz=timezone.utc).astimezone(self.tz).date()
        count = (last - first).days + 1
        if count > MAX_DAYS:
            raise PosError(f'Hiboutik : période trop longue (plus de {MAX_DAYS} jours), réduisez-la.')
        return [first + timedelta(days=offset) for offset in range(count)]

    def _closed_sales(self, store_id: int, day: date) -> Iterator[dict[str, Any]]:
        path = f'/closed_sales/{store_id}/{day.year:04d}/{day.month:02d}/{day.day:02d}'
        for page_no in range(1, MAX_PAGES + 1):
            response = self._get(path, {'p': page_no})
            page = response.json()
            if page is None:
                return
            if not isinstance(page, list):
                raise PosError('Hiboutik : liste des ventes clôturées illisible.')
            yield from (sale for sale in page if isinstance(sale, dict))
            if len(page) < PAGE_SIZE or _is_last_page(response):
                return
        raise PosError('Hiboutik : trop de pages de ventes, synchronisation interrompue.')

    def _sale(self, sale_id: str) -> dict[str, Any] | None:
        body = self._get(f'/sales/{sale_id}').json()
        if isinstance(body, list):
            body = body[0] if body else None
        return body if isinstance(body, dict) else None

    def _lines(self, sale: dict[str, Any], since: float, until: float) -> Iterator[SaleLine]:
        stamp = sale.get('completed_at') or sale.get('created_at')
        if not stamp:
            return
        ts = self._parse_local(str(stamp))
        if not since <= ts < until:
            return
        sale_id = str(sale.get('sale_id') or '').strip()
        if not sale_id:
            return
        currency = str(sale.get('currency') or '').strip().upper()
        for index, item in enumerate(sale.get('line_items') or []):
            if not isinstance(item, dict):
                continue
            quantity = to_float(item.get('quantity')) or 0.0
            unit_price = to_float(item.get('item_unit_gross'))
            if unit_price is None:
                unit_price = to_float(item.get('product_price'))
            # Returns and voids are lines with a negative quantity; a discount line has a
            # negative price but is part of a paid sale.
            refunded = quantity < 0
            quantity = abs(quantity)  # Positive amounts; the status carries the refund.
            if refunded and unit_price is not None:
                unit_price = abs(unit_price)
            yield SaleLine(
                external_id=sale_id,
                line_no=index,
                ts=ts,
                product=_product_name(item),
                quantity=quantity,
                unit_price=unit_price,
                total=round(quantity * unit_price, 2) if unit_price is not None else None,
                currency=currency if _CURRENCY.match(currency) else None,
                status='refunded' if refunded else 'paid',
            )

    def _parse_local(self, value: str) -> float:
        text = value.strip()
        for fmt in _LOCAL_FORMATS:
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=self.tz).timestamp()
            except ValueError:
                continue
        return parse_iso_datetime(text)  # Offset-aware ISO value, or a French error.


def _zone(name: str) -> ZoneInfo:
    if not _TIMEZONE.match(name):
        raise PosError('Fuseau horaire invalide : utilisez un nom comme Europe/Paris.')
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise PosError(f'Fuseau horaire inconnu : {name}.') from exc


def _is_last_page(response: HttpResponse) -> bool:
    match = _CONTENT_RANGE.search(response.header('Content-Range') or '')
    return bool(match) and int(match.group(2)) >= int(match.group(3))


def _product_name(item: dict[str, Any]) -> str:
    name = str(item.get('product_model') or item.get('product_name') or '').strip() or 'Article'
    size = str(item.get('size_name') or '').strip()
    if size and str(item.get('product_size') or '0') != '0':
        return f'{name} {size}'
    return name
