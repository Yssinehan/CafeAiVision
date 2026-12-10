"""Contract shared by every cash-register (POS) connector.

A connector turns one provider's API into a stream of :class:`SaleLine` — one row per
product line of a ticket. Connectors only *read* sales; they never write to the POS.

Network access goes through an injectable ``http`` callable so tests run offline. The
default transport (:func:`urllib_transport`) refuses plain HTTP, private / link-local
addresses (cloud metadata endpoints) and redirects, because some connectors take a
user-supplied base URL.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, ClassVar, Iterator, Mapping

USER_AGENT = 'CafeVision-POS/1.0'
DEFAULT_TIMEOUT_S = 20.0
MAX_RESPONSE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 200  # Hard stop for pagination loops: 200 pages per sync.

SALE_STATUSES = ('paid', 'refunded', 'cancelled', 'open')


class PosError(Exception):
    """Failure whose message is safe to show to the user (never contains secrets)."""


class PosAuthError(PosError):
    """The provider rejected the credentials (HTTP 401/403 or equivalent)."""


@dataclass(frozen=True)
class Field:
    """One credential or setting the user types to connect a provider."""

    key: str
    label: str
    secret: bool = True
    required: bool = True
    placeholder: str = ''
    help: str = ''


@dataclass(frozen=True)
class SaleLine:
    """One product line of a ticket, normalised across providers.

    ``external_id`` is the provider's ticket/order/receipt id and ``line_no`` the
    0-based line position, so ``(external_id, line_no)`` is stable across syncs.
    ``ts`` is the sale time as a UTC epoch in seconds. Refunds and cancellations are
    reported with their status rather than dropped. Sign convention: ``quantity``,
    ``unit_price`` and ``total`` are positive even for refunds — the status says it.
    """

    external_id: str
    line_no: int
    ts: float
    product: str
    quantity: float
    unit_price: float | None = None
    total: float | None = None
    currency: str | None = None
    status: str = 'paid'

    def __post_init__(self) -> None:
        if self.status not in SALE_STATUSES:
            raise ValueError(f'statut de vente inconnu : {self.status!r}')
        if not self.external_id:
            raise ValueError('identifiant de ticket manquant')


@dataclass
class HttpRequest:
    method: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)
    params: Mapping[str, Any] | None = None
    json_body: Any = None
    form: Mapping[str, str] | None = None
    timeout: float = DEFAULT_TIMEOUT_S

    def full_url(self) -> str:
        if not self.params:
            return self.url
        query = urllib.parse.urlencode(
            [(k, v) for k, v in self.params.items() if v is not None], doseq=True
        )
        return f'{self.url}{"&" if "?" in self.url else "?"}{query}'


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode('utf-8') or 'null')
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PosError('Réponse illisible de la caisse (JSON invalide).') from exc

    def header(self, name: str) -> str | None:
        lowered = name.lower()
        for key, value in self.headers.items():
            if key.lower() == lowered:
                return value
        return None


HttpFn = Callable[[HttpRequest], HttpResponse]


def ensure_public_https_url(url: str) -> str:
    """Reject URLs that are not https or that resolve to a non-public address."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname:
        raise PosError('L’adresse de la caisse doit commencer par https://')
    if parsed.username or parsed.password:
        raise PosError('L’adresse de la caisse ne doit pas contenir d’identifiants.')
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise PosError(f'Adresse introuvable : {parsed.hostname}') from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise PosError('Cette adresse pointe vers un réseau privé ; elle est refusée.')
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None  # Surface 3xx as HTTPError instead of following it.


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(request: HttpRequest) -> HttpResponse:
    url = ensure_public_https_url(request.full_url())
    headers = {'User-Agent': USER_AGENT, 'Accept': 'application/json', **request.headers}
    data = None
    if request.json_body is not None:
        data = json.dumps(request.json_body).encode('utf-8')
        headers.setdefault('Content-Type', 'application/json')
    elif request.form is not None:
        data = urllib.parse.urlencode(request.form).encode('utf-8')
        headers.setdefault('Content-Type', 'application/x-www-form-urlencoded')
    req = urllib.request.Request(url, data=data, headers=headers, method=request.method.upper())
    try:
        with _OPENER.open(req, timeout=request.timeout) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            status, response_headers = response.status, dict(response.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read(MAX_RESPONSE_BYTES + 1) if exc.fp else b''
        status, response_headers = exc.code, dict(exc.headers.items()) if exc.headers else {}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PosError('Caisse injoignable (réseau ou délai dépassé).') from exc
    if len(body) > MAX_RESPONSE_BYTES:
        raise PosError('Réponse de la caisse trop volumineuse.')
    return HttpResponse(status, response_headers, body)


def parse_iso_datetime(value: str) -> float:
    """ISO-8601 string → UTC epoch seconds. Naive values are taken as UTC."""
    text = value.strip()
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PosError(f'Date illisible renvoyée par la caisse : {value!r}') from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def iso_utc(ts: float, *, milliseconds: bool = False) -> str:
    """UTC epoch seconds → ``2026-12-09T14:05:00Z`` (optionally with milliseconds)."""
    moment = datetime.fromtimestamp(ts, tz=timezone.utc)
    if milliseconds:
        return moment.strftime('%Y-%m-%dT%H:%M:%S.') + f'{moment.microsecond // 1000:03d}Z'
    return moment.strftime('%Y-%m-%dT%H:%M:%SZ')


def to_float(value: Any) -> float | None:
    if value is None or value == '':
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class Connector(ABC):
    """Base class for one POS provider.

    Subclasses set the class attributes, implement :meth:`test` and
    :meth:`fetch_sales`, and call the API only through :meth:`request`.
    """

    id: ClassVar[str]
    name: ClassVar[str]
    fields: ClassVar[tuple[Field, ...]]
    docs_url: ClassVar[str]
    key_help: ClassVar[str]  # Where the user finds the key, in French, one or two sentences.
    # Providers with tight API quotas raise this; the scheduler never syncs more often.
    min_sync_interval_s: ClassVar[float] = 0.0

    def __init__(self, credentials: Mapping[str, str], *, http: HttpFn = urllib_transport):
        missing = [f.label for f in self.fields if f.required and not str(credentials.get(f.key, '')).strip()]
        if missing:
            raise PosError('Champ requis manquant : ' + ', '.join(missing))
        self.credentials = {k: str(v).strip() for k, v in credentials.items()}
        self.http = http
        # Ticket ids already stored for the sync window, so quota-bound providers can
        # skip re-reading their details. Set by the service before fetch_sales().
        self.known_ids: frozenset[str] = frozenset()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        form: Mapping[str, str] | None = None,
        ok: tuple[int, ...] = (200,),
    ) -> HttpResponse:
        response = self.http(
            HttpRequest(method, url, dict(headers or {}), params, json_body, form)
        )
        if response.status in (401, 403):
            raise PosAuthError(f'{self.name} a refusé la clé API (HTTP {response.status}).')
        if response.status == 429:
            raise PosError(f'{self.name} limite le nombre de requêtes ; nouvel essai plus tard.')
        if response.status not in ok:
            raise PosError(f'{self.name} a répondu HTTP {response.status}.')
        return response

    @abstractmethod
    def test(self) -> str:
        """Check the credentials with one cheap call; return the account/shop name."""

    @abstractmethod
    def fetch_sales(self, since: float, until: float) -> Iterator[SaleLine]:
        """Yield every sale line whose time is in ``[since, until)`` (UTC epochs)."""

    @classmethod
    def describe(cls) -> dict[str, Any]:
        return {
            'id': cls.id,
            'name': cls.name,
            'docs_url': cls.docs_url,
            'key_help': cls.key_help,
            'fields': [
                {
                    'key': f.key,
                    'label': f.label,
                    'secret': f.secret,
                    'required': f.required,
                    'placeholder': f.placeholder,
                    'help': f.help,
                }
                for f in cls.fields
            ],
        }
