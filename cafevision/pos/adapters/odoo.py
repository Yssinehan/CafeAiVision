"""Odoo Point of Sale (Odoo Online, Odoo.sh or self-hosted).

Docs: https://www.odoo.com/documentation/19.0/developer/reference/external_api.html
(and the 18.0 page for the legacy RPC services).

Auth: a user API key (Préférences → Sécurité du compte → Nouvelle clé API, Odoo 14+).
External API access needs an Odoo *Custom* plan on Odoo Online.

Two transports, chosen automatically on the first call:

* Odoo 19+ — JSON-2: ``POST /json/2/<model>/<method>`` with ``Authorization: bearer
  <key>`` and named arguments in the JSON body. ``X-Odoo-Database`` selects the
  database on multi-database servers; it is only sent when the user typed the
  database name, because Odoo 19 silently drops to "no database" (404) when the
  header is rejected by the server's dbfilter, whereas Odoo Online picks the
  database from the Host header.
* Odoo 14-18 — JSON-RPC: ``POST /jsonrpc`` calling ``common.authenticate(db, login,
  key, {})`` then ``object.execute_kw(db, uid, key, model, method, args, kwargs)``.
  Odoo plans to remove it in Odoo Online 21.1 and Odoo 22; it is only used when
  ``/json/2`` answers 404.

Sales: ``pos.order`` (``date_order`` is a UTC datetime serialised as naive
``YYYY-MM-DD HH:MM:SS``) and its ``pos.order.line`` rows. Amounts are floats in major
currency units. Both models are paginated by increasing ``id`` (keyset).
"""
from __future__ import annotations

import re
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Iterator

from ..base import (
    MAX_PAGES,
    Connector,
    Field,
    PosAuthError,
    PosError,
    SaleLine,
    parse_iso_datetime,
    to_float,
)

ORDER_PAGE_SIZE = 200
LINE_PAGE_SIZE = 1000
ORDER_FIELDS = ['id', 'name', 'date_order', 'state', 'currency_id']
LINE_FIELDS = ['id', 'order_id', 'product_id', 'full_product_name', 'qty', 'price_unit', 'price_subtotal_incl']

# DNS hostname with at least two labels and an alphabetic TLD (no IP literals).
_HOST_RE = re.compile(
    r'^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$'
)
_DB_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$')
_ODOO_COM_RE = re.compile(r'^([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)\.odoo\.com$')
_REF_PREFIX_RE = re.compile(r'^\[[^\]]*\]\s*')


def normalise_instance_url(raw: str) -> str:
    """``mycafe.odoo.com`` / ``https://mycafe.odoo.com/odoo/pos`` → ``https://mycafe.odoo.com``."""
    text = raw.strip()
    if '://' not in text:
        text = 'https://' + text
    try:
        parsed = urllib.parse.urlsplit(text)
        port = parsed.port
    except ValueError as exc:
        raise PosError('Adresse Odoo invalide.') from exc
    if parsed.scheme.lower() != 'https':
        raise PosError('L’adresse Odoo doit commencer par https://')
    if parsed.username or parsed.password or '@' in parsed.netloc:
        raise PosError('L’adresse Odoo ne doit pas contenir d’identifiants.')
    host = (parsed.hostname or '').rstrip('.').lower()
    if not _HOST_RE.match(host):
        raise PosError('Adresse Odoo invalide : indiquez un nom de domaine, par exemple https://moncafe.odoo.com')
    if port not in (None, 443):
        raise PosError('Adresse Odoo invalide : seul le port HTTPS standard (443) est accepté.')
    return f'https://{host}'


def _odoo_datetime(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def _many2one_label(value: Any) -> str:
    if isinstance(value, (list, tuple)) and len(value) >= 2 and value[1]:
        return str(value[1])
    return ''


def _many2one_id(value: Any) -> Any:
    if isinstance(value, (list, tuple)) and value:
        return value[0]
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class OdooConnector(Connector):
    id = 'odoo'
    name = 'Odoo'
    fields = (
        Field('url', 'Adresse de votre Odoo', secret=False,
              placeholder='https://moncafe.odoo.com',
              help='L’adresse affichée dans votre navigateur quand vous êtes connecté à Odoo.'),
        Field('api_key', 'Clé API', placeholder='Clé API Odoo'),
        Field('login', 'Identifiant (e-mail)', secret=False, required=False,
              placeholder='vous@exemple.com',
              help='L’e-mail de connexion de l’utilisateur qui a créé la clé (obligatoire pour Odoo 18 et antérieur).'),
        Field('database', 'Base de données', secret=False, required=False,
              placeholder='moncafe',
              help='Nom de la base Odoo ; sur Odoo Online il est déduit de l’adresse si vous le laissez vide.'),
    )
    docs_url = 'https://www.odoo.com/documentation/19.0/developer/reference/external_api.html'
    key_help = (
        'Dans Odoo, cliquez sur votre avatar → Mon profil / Préférences → onglet « Sécurité du compte » '
        '→ « Nouvelle clé API ». Sur Odoo Online, l’accès API nécessite un abonnement « Custom ».'
    )

    def __init__(self, credentials, **kwargs):
        super().__init__(credentials, **kwargs)
        self.base_url = normalise_instance_url(self.credentials['url'])
        database = self.credentials.get('database', '')
        if database and not _DB_RE.match(database):
            raise PosError('Nom de base de données Odoo invalide.')
        # Only an explicitly typed name goes into the JSON-2 X-Odoo-Database header.
        self._db_header = database
        if not database:  # Odoo Online legacy RPC: the database is named after the subdomain.
            match = _ODOO_COM_RE.match(urllib.parse.urlsplit(self.base_url).hostname or '')
            database = match.group(1) if match else ''
        self.database = database
        self.login = self.credentials.get('login', '')
        self._mode: str | None = None  # 'json2' or 'jsonrpc', detected on first call.
        self._uid: int | None = None
        self._rpc_id = 0

    # ------------------------------------------------------------------ transport
    def _safe_message(self, message: Any) -> str:
        text = str(message or '').strip().replace(self.credentials['api_key'], '***')
        return text[:200]

    def _json2(self, model: str, method: str, body: dict[str, Any]) -> tuple[int, Any]:
        headers = {'Authorization': f'Bearer {self.credentials["api_key"]}'}
        if self._db_header:
            headers['X-Odoo-Database'] = self._db_header
        response = self.request(
            'POST', f'{self.base_url}/json/2/{model}/{method}', headers=headers,
            json_body=body, ok=(200, 400, 404, 422, 500),
        )
        if response.status == 200:
            return 200, response.json()
        try:
            payload = response.json()
        except PosError:
            payload = None
        return response.status, payload

    def _jsonrpc(self, service: str, method: str, args: list[Any]) -> Any:
        self._rpc_id += 1
        body = {
            'jsonrpc': '2.0',
            'method': 'call',
            'params': {'service': service, 'method': method, 'args': args},
            'id': self._rpc_id,
        }
        response = self.request('POST', f'{self.base_url}/jsonrpc', json_body=body, ok=(200, 404))
        if response.status == 404:
            raise PosError('Odoo : API introuvable à cette adresse (vérifiez l’adresse Odoo).')
        payload = response.json()
        if not isinstance(payload, dict):
            raise PosError('Réponse inattendue d’Odoo.')
        error = payload.get('error')
        if error:
            data = error.get('data') if isinstance(error, dict) else None
            data = data if isinstance(data, dict) else {}
            kind = str(data.get('name') or '')
            if kind.endswith('AccessDenied'):
                raise PosAuthError('Odoo a refusé l’identifiant ou la clé API.')
            if kind.endswith('AccessError'):
                raise PosAuthError('Odoo : cet utilisateur n’a pas accès au Point de Vente.')
            detail = self._safe_message(data.get('message') or (error.get('message') if isinstance(error, dict) else ''))
            raise PosError(f'Odoo a renvoyé une erreur : {detail}' if detail else 'Odoo a renvoyé une erreur.')
        return payload.get('result')

    def _authenticate_legacy(self) -> int:
        if not self.login:
            raise PosError('Odoo 18 ou antérieur (ou serveur à plusieurs bases) : renseignez '
                           'l’identifiant (e-mail) de l’utilisateur et le nom de la base de données.')
        if not self.database:
            raise PosError('Odoo 18 ou antérieur (ou serveur à plusieurs bases) : '
                           'renseignez le nom de la base de données.')
        uid = self._jsonrpc('common', 'authenticate', [self.database, self.login, self.credentials['api_key'], {}])
        if not isinstance(uid, int) or isinstance(uid, bool) or uid <= 0:
            raise PosAuthError('Odoo a refusé l’identifiant ou la clé API.')
        return uid

    def _whoami(self) -> int:
        """Detect the transport and return the API key owner's user id."""
        if self._uid is not None:
            return self._uid
        status, payload = self._json2('res.users', 'context_get', {})
        if status == 200 and isinstance(payload, dict) and isinstance(payload.get('uid'), int):
            self._mode, self._uid = 'json2', payload['uid']
        elif status == 404:
            self._mode, self._uid = 'jsonrpc', self._authenticate_legacy()
        elif status == 200:
            raise PosError('Réponse inattendue d’Odoo.')
        else:
            self._raise_json2(status, payload)
        return self._uid  # type: ignore[return-value]

    def _raise_json2(self, status: int, payload: Any) -> None:
        message = payload.get('message') if isinstance(payload, dict) else ''
        detail = self._safe_message(message)
        suffix = f' : {detail}' if detail else ''
        raise PosError(f'Odoo a répondu HTTP {status}{suffix}')

    def _call(self, model: str, method: str, *, args: list[Any] | None = None, **kwargs: Any) -> Any:
        """Call ``model.method`` with named arguments, whatever the transport."""
        uid = self._whoami()
        if self._mode == 'json2':
            body: dict[str, Any] = dict(kwargs)
            if args is not None:
                body['ids'] = args
            status, payload = self._json2(model, method, body)
            if status != 200:
                self._raise_json2(status, payload)
            return payload
        positional = [args] if args is not None else []
        return self._jsonrpc(
            'object', 'execute_kw',
            [self.database, uid, self.credentials['api_key'], model, method, positional, kwargs],
        )

    # ------------------------------------------------------------------ contract
    def test(self) -> str:
        uid = self._whoami()
        users = self._call('res.users', 'read', args=[uid], fields=['name', 'company_id'])
        if isinstance(users, list) and users and isinstance(users[0], dict):
            company = _many2one_label(users[0].get('company_id'))
            return company or str(users[0].get('name') or 'Compte Odoo')
        return 'Compte Odoo'

    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        date_domain = [
            ['date_order', '>=', _odoo_datetime(since)],
            ['date_order', '<', _odoo_datetime(until)],
        ]
        last_id = 0
        for _ in range(MAX_PAGES):
            orders = self._call(
                'pos.order', 'search_read',
                domain=date_domain + [['id', '>', last_id]],
                fields=ORDER_FIELDS, limit=ORDER_PAGE_SIZE, order='id asc',
            )
            if not isinstance(orders, list):
                raise PosError('Réponse inattendue d’Odoo (commandes).')
            orders = [o for o in orders if isinstance(o, dict) and isinstance(o.get('id'), int)]
            if not orders:
                return
            lines_by_order = self._lines_for([o['id'] for o in orders])
            for order in orders:
                yield from self._sale_lines(order, lines_by_order.get(order['id'], []), since, until)
            last_id = max(o['id'] for o in orders)
            if len(orders) < ORDER_PAGE_SIZE:
                return
        raise PosError('Odoo : trop de pages de commandes, synchronisation interrompue.')

    def _lines_for(self, order_ids: list[int]) -> dict[int, list[dict[str, Any]]]:
        grouped: dict[int, list[dict[str, Any]]] = {}
        last_id = 0
        for _ in range(MAX_PAGES):
            lines = self._call(
                'pos.order.line', 'search_read',
                domain=[['order_id', 'in', order_ids], ['id', '>', last_id]],
                fields=LINE_FIELDS, limit=LINE_PAGE_SIZE, order='id asc',
            )
            if not isinstance(lines, list):
                raise PosError('Réponse inattendue d’Odoo (lignes de commande).')
            lines = [l for l in lines if isinstance(l, dict) and isinstance(l.get('id'), int)]
            for line in lines:
                order_id = _many2one_id(line.get('order_id'))
                if order_id is not None:
                    grouped.setdefault(order_id, []).append(line)
            if len(lines) < LINE_PAGE_SIZE:
                for rows in grouped.values():
                    rows.sort(key=lambda row: row['id'])
                return grouped
            last_id = max(l['id'] for l in lines)
        raise PosError('Odoo : trop de pages de lignes de commande, synchronisation interrompue.')

    @staticmethod
    def _sale_lines(order: dict[str, Any], lines: list[dict[str, Any]], since: float, until: float) -> Iterator[SaleLine]:
        stamp = order.get('date_order')
        if not stamp or not isinstance(stamp, str):
            return
        ts = parse_iso_datetime(stamp)  # Odoo serialises UTC as naive "YYYY-MM-DD HH:MM:SS".
        if not since <= ts < until:
            return
        state = str(order.get('state') or '')
        currency = _many2one_label(order.get('currency_id')) or None
        if currency and not re.fullmatch(r'[A-Z]{3}', currency):
            currency = None
        for index, line in enumerate(lines):
            qty = to_float(line.get('qty')) or 0.0
            unit_price = to_float(line.get('price_unit'))
            total = to_float(line.get('price_subtotal_incl'))
            if state == 'cancel':
                status = 'cancelled'
            elif state == 'draft':
                status = 'open'
            elif qty < 0:
                status = 'refunded'
            else:
                status = 'paid'
            if qty < 0:  # Refund lines are negative in Odoo; the status carries the sign.
                qty = -qty
                total = abs(total) if total is not None else None
                unit_price = abs(unit_price) if unit_price is not None else None
            product = str(line.get('full_product_name') or '').strip() or _many2one_label(line.get('product_id'))
            product = _REF_PREFIX_RE.sub('', product).strip() or 'Produit'
            yield SaleLine(
                external_id=str(order['id']),
                line_no=index,
                ts=ts,
                product=product,
                quantity=qty,
                unit_price=unit_price,
                total=total,
                currency=currency,
                status=status,
            )
