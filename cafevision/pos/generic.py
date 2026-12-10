"""Provider-independent sale sources: the universal webhook and CSV export import.

Any POS that can export a CSV, or call a URL (directly or through Zapier / Make),
works with these two paths, which is what makes CaféVision compatible with
registers that have no public API.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone, tzinfo
from typing import Any, Iterable, Iterator

from .base import PosError, SaleLine, parse_iso_datetime, to_float

MAX_WEBHOOK_TICKETS = 500
MAX_LINES_PER_TICKET = 200
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 200_000

# Webhook JSON (documented in the UI):
# {"id": "T-1042", "date": "2026-12-09T09:14:00+01:00", "status": "paid", "currency": "EUR",
#  "items": [{"name": "Espresso", "quantity": 2, "price": 1.5}]}
# A list of such tickets, or {"tickets": [...]}, is accepted too.
WEBHOOK_EXAMPLE = {
    'id': 'T-1042',
    'date': '2026-12-09T09:14:00+01:00',
    'status': 'paid',
    'currency': 'EUR',
    'items': [
        {'name': 'Espresso', 'quantity': 2, 'price': 1.5},
        {'name': 'Jus d’orange', 'quantity': 1, 'price': 3.5},
    ],
}


def _norm(text: str) -> str:
    folded = unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '_', folded.lower()).strip('_')


_STATUS_WORDS = (
    ('cancelled', ('annul', 'cancel', 'void', 'supprim', 'delete')),
    ('refunded', ('rembours', 'refund', 'retour', 'avoir', 'return')),
    ('open', ('ouvert', 'open', 'en_cours', 'pending', 'attente', 'draft', 'brouillon')),
    ('paid', ('pay', 'paid', 'valid', 'clos', 'closed', 'complet', 'complete', 'encaiss', 'termin', 'regl', 'ok', 'sale', 'vente')),
)


def parse_status(value: Any) -> str:
    text = _norm(value or '')
    if not text:
        return 'paid'
    for status, words in _STATUS_WORDS:
        if any(word in text for word in words):
            return status
    return 'paid'


def parse_moment(value: Any, local_tz: tzinfo) -> float:
    """Epoch (s or ms), ISO-8601, or common French/European formats → UTC epoch."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number / 1000 if number > 1e11 else number
    text = str(value or '').strip()
    if not text:
        raise PosError('date manquante')
    if re.fullmatch(r'\d{9,13}(\.\d+)?', text):
        return parse_moment(float(text), local_tz)
    if re.match(r'\d{4}-\d{2}-\d{2}', text):
        iso = text.replace(' ', 'T', 1)
        has_zone = iso.endswith('Z') or re.search(r'[+-]\d{2}:?\d{2}$', iso[10:])
        if has_zone:
            return parse_iso_datetime(iso)
        try:
            return datetime.fromisoformat(iso).replace(tzinfo=local_tz).timestamp()
        except ValueError as exc:
            raise PosError(f'date illisible : {text!r}') from exc
    for fmt in (
        '%d/%m/%Y %H:%M:%S', '%d/%m/%Y %H:%M', '%d/%m/%Y',
        '%d-%m-%Y %H:%M:%S', '%d-%m-%Y %H:%M', '%d-%m-%Y',
        '%d.%m.%Y %H:%M:%S', '%d.%m.%Y %H:%M', '%d.%m.%Y',
        '%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M', '%Y/%m/%d',
        '%d/%m/%y %H:%M', '%d/%m/%y',
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=local_tz).timestamp()
        except ValueError:
            continue
    raise PosError(f'date illisible : {text!r}')


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ''):
            return mapping[key]
    return None


def parse_webhook(payload: Any, local_tz: tzinfo = timezone.utc) -> list[SaleLine]:
    if isinstance(payload, dict) and isinstance(payload.get('tickets'), list):
        tickets = payload['tickets']
    elif isinstance(payload, list):
        tickets = payload
    elif isinstance(payload, dict):
        tickets = [payload]
    else:
        raise PosError('Corps JSON attendu : un ticket, une liste de tickets ou {"tickets": [...]}.')
    if len(tickets) > MAX_WEBHOOK_TICKETS:
        raise PosError(f'Au plus {MAX_WEBHOOK_TICKETS} tickets par envoi.')
    lines: list[SaleLine] = []
    for position, ticket in enumerate(tickets):
        if not isinstance(ticket, dict):
            raise PosError(f'Ticket n°{position + 1} : objet JSON attendu.')
        lowered = {_norm(k): v for k, v in ticket.items()}
        ticket_id = _first(lowered, 'id', 'ticket_id', 'order_id', 'receipt_id', 'number', 'numero')
        if ticket_id is None:
            raise PosError(f'Ticket n°{position + 1} : champ "id" manquant.')
        moment = _first(lowered, 'date', 'created_at', 'datetime', 'timestamp', 'time', 'closed_at')
        try:
            ts = parse_moment(moment, local_tz)
        except PosError as exc:
            raise PosError(f'Ticket {ticket_id} : {exc}') from exc
        status = parse_status(_first(lowered, 'status', 'statut', 'state'))
        currency = _first(lowered, 'currency', 'devise')
        items = _first(lowered, 'items', 'lines', 'line_items', 'articles', 'produits', 'products')
        if items is None:  # Flat one-line ticket.
            items = [ticket]
        if not isinstance(items, list) or len(items) > MAX_LINES_PER_TICKET:
            raise PosError(f'Ticket {ticket_id} : "items" doit être une liste de {MAX_LINES_PER_TICKET} lignes au plus.')
        for line_no, item in enumerate(items):
            if not isinstance(item, dict):
                raise PosError(f'Ticket {ticket_id} : ligne {line_no + 1} invalide.')
            low = {_norm(k): v for k, v in item.items()}
            name = _first(low, 'name', 'product', 'produit', 'article', 'item', 'item_name', 'label', 'libelle')
            if name is None:
                raise PosError(f'Ticket {ticket_id} : ligne {line_no + 1} sans nom de produit.')
            quantity = to_float(_first(low, 'quantity', 'qty', 'quantite', 'qte'))
            unit_price = to_float(_first(low, 'price', 'unit_price', 'prix', 'prix_unitaire'))
            total = to_float(_first(low, 'total', 'amount', 'montant'))
            quantity = 1.0 if quantity is None else quantity
            if total is None and unit_price is not None:
                total = round(unit_price * quantity, 4)
            lines.append(
                SaleLine(
                    external_id=str(ticket_id)[:120],
                    line_no=line_no,
                    ts=ts,
                    product=str(name).strip()[:200],
                    quantity=quantity,
                    unit_price=unit_price,
                    total=total,
                    currency=str(currency).upper()[:8] if currency else None,
                    status=status,
                )
            )
    return lines


# ——— CSV ———

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    'datetime': ('date_heure', 'date_et_heure', 'datetime', 'horodatage', 'timestamp', 'created_at',
                 'date_de_vente', 'date_vente', 'sale_date', 'date_time', 'date_de_creation', 'closed_at'),
    'date': ('date', 'jour', 'day'),
    'time': ('heure', 'time', 'hour'),
    'ticket': ('ticket', 'n_ticket', 'no_ticket', 'num_ticket', 'numero_ticket', 'numero', 'receipt',
               'receipt_number', 'order_id', 'order', 'commande', 'id_commande', 'transaction',
               'transaction_id', 'id', 'id_ticket', 'facture', 'invoice'),
    'product': ('produit', 'article', 'product', 'item', 'item_name', 'libelle', 'designation', 'nom',
                'name', 'nom_produit', 'product_name', 'description'),
    'quantity': ('quantite', 'qte', 'qty', 'quantity', 'nombre', 'nb', 'quantite_vendue'),
    'unit_price': ('prix_unitaire', 'pu', 'unit_price', 'prix', 'price', 'prix_ttc', 'prix_unitaire_ttc'),
    'total': ('total', 'montant', 'amount', 'total_ttc', 'montant_ttc', 'ca', 'chiffre_affaires', 'net', 'total_ligne'),
    'status': ('statut', 'status', 'etat', 'state'),
    'currency': ('devise', 'currency', 'monnaie'),
}


def _detect_columns(header: list[str]) -> dict[str, int]:
    normalized = [_norm(h) for h in header]
    found: dict[str, int] = {}
    for role, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:  # Exact alias first, in priority order.
            if alias in normalized and normalized.index(alias) not in found.values():
                found[role] = normalized.index(alias)
                break
    if 'datetime' not in found and 'date' in found:
        found['datetime'] = found.pop('date')
    if 'product' not in found or 'datetime' not in found:
        raise PosError(
            'Colonnes introuvables : le fichier doit contenir au moins une date et un produit '
            '(ex. « Date », « Produit », « Quantité », « Prix »).'
        )
    return found


def _decode(data: bytes) -> str:
    for encoding in ('utf-8-sig', 'cp1252'):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode('latin-1')


def _number(value: str) -> float | None:
    text = (value or '').strip().replace(' ', '').replace(' ', '')
    text = re.sub(r'[^\d,.\-]', '', text)  # Drop currency symbols.
    if not text:
        return None
    if ',' in text and '.' in text:  # 1.234,50 or 1,234.50
        text = text.replace('.', '').replace(',', '.') if text.rfind(',') > text.rfind('.') else text.replace(',', '')
    else:
        text = text.replace(',', '.')
    return to_float(text)


def parse_csv(data: bytes, local_tz: tzinfo) -> tuple[list[SaleLine], dict[str, Any]]:
    if len(data) > MAX_CSV_BYTES:
        raise PosError('Fichier trop volumineux (5 Mo maximum).')
    text = _decode(data)
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=';,\t|')
    except csv.Error:
        delimiter = ';' if sample.count(';') > sample.count(',') else ','
        dialect = type('Fallback', (csv.excel,), {'delimiter': delimiter})
    reader = csv.reader(io.StringIO(text), dialect)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise PosError('Fichier vide.') from exc
    columns = _detect_columns(header)

    def cell(row: list[str], role: str) -> str:
        index = columns.get(role)
        return row[index].strip() if index is not None and index < len(row) else ''

    lines: list[SaleLine] = []
    errors: list[str] = []
    skipped = 0
    seen: Counter[str] = Counter()
    line_numbers: Counter[str] = Counter()
    for row_no, row in enumerate(reader, start=2):
        if row_no - 1 > MAX_CSV_ROWS:
            raise PosError(f'Au plus {MAX_CSV_ROWS} lignes par fichier.')
        if not any(c.strip() for c in row):
            continue
        product = cell(row, 'product')
        stamp = cell(row, 'datetime')
        if 'time' in columns and cell(row, 'time'):
            stamp = f'{stamp} {cell(row, "time")}'
        if not product:
            skipped += 1
            continue
        try:
            ts = parse_moment(stamp, local_tz)
        except PosError as exc:
            skipped += 1
            if len(errors) < 5:
                errors.append(f'Ligne {row_no} : {exc}')
            continue
        quantity = _number(cell(row, 'quantity'))
        quantity = 1.0 if quantity is None else quantity
        unit_price = _number(cell(row, 'unit_price'))
        total = _number(cell(row, 'total'))
        if total is None and unit_price is not None:
            total = round(unit_price * quantity, 4)
        ticket = cell(row, 'ticket')
        if not ticket:
            # Stable synthetic id so re-importing the same export does not duplicate rows.
            fingerprint = '|'.join([stamp, product, str(quantity), str(unit_price), str(total)])
            seen[fingerprint] += 1
            ticket = 'csv-' + hashlib.sha1(f'{fingerprint}#{seen[fingerprint]}'.encode()).hexdigest()[:16]
        line_no = line_numbers[ticket]
        line_numbers[ticket] += 1
        currency = cell(row, 'currency')
        lines.append(
            SaleLine(
                external_id=ticket[:120],
                line_no=line_no,
                ts=ts,
                product=product[:200],
                quantity=quantity,
                unit_price=unit_price,
                total=total,
                currency=currency.upper()[:8] or None,
                status=parse_status(cell(row, 'status')),
            )
        )
    detected = {role: header[index] for role, index in columns.items()}
    return lines, {'rows': len(lines), 'skipped': skipped, 'errors': errors, 'columns': detected}


def iter_chunks(items: Iterable[SaleLine], size: int = 500) -> Iterator[list[SaleLine]]:
    chunk: list[SaleLine] = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
