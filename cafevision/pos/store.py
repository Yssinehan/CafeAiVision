"""Persistence for POS connections, sales lines and the product → container map.

Sales metadata lives in ``pos.sqlite3``. Credentials live apart in ``pos_secrets.json``
(mode 0600) and never leave the server: the API only returns a masked hint. Webhook
tokens are stored as SHA-256 digests. Without a data directory everything is in memory.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from .base import SaleLine
from .mapping import product_key

SALES_RETENTION_S = 400 * 24 * 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS connections (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    label TEXT NOT NULL,
    account TEXT NOT NULL DEFAULT '',
    key_hint TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    last_sync REAL,
    last_status TEXT NOT NULL DEFAULT 'pending',
    last_error TEXT NOT NULL DEFAULT '',
    synced_until REAL,
    webhook_hash TEXT UNIQUE
);
CREATE TABLE IF NOT EXISTS sales (
    conn_id TEXT NOT NULL REFERENCES connections(id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,
    line_no INTEGER NOT NULL,
    ts REAL NOT NULL,
    product TEXT NOT NULL,
    product_key TEXT NOT NULL,
    quantity REAL NOT NULL,
    unit_price REAL,
    total REAL,
    currency TEXT,
    status TEXT NOT NULL,
    PRIMARY KEY (conn_id, external_id, line_no)
);
CREATE INDEX IF NOT EXISTS sales_ts ON sales(ts);
CREATE TABLE IF NOT EXISTS product_map (
    product_key TEXT PRIMARY KEY,
    container TEXT NOT NULL,
    updated REAL NOT NULL
);
"""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def mask_secret(value: str) -> str:
    value = value or ''
    return f'••••{value[-4:]}' if len(value) >= 8 else '••••'


class PosStore:
    def __init__(self, data_dir: str | os.PathLike[str] | None = None):
        self._lock = threading.RLock()
        self.persistent = data_dir is not None
        if data_dir is not None:
            directory = Path(data_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(directory / 'pos.sqlite3', check_same_thread=False)
            self._db.execute('PRAGMA journal_mode = WAL')
            self._secrets_path: Path | None = directory / 'pos_secrets.json'
        else:
            self._db = sqlite3.connect(':memory:', check_same_thread=False)
            self._secrets_path = None
        self._db.execute('PRAGMA foreign_keys = ON')
        self._db.executescript(_SCHEMA)
        self._memory_secrets: dict[str, dict[str, str]] = {}

    # ——— Secrets ———

    def _read_secrets(self) -> dict[str, dict[str, str]]:
        if self._secrets_path is None:
            return self._memory_secrets
        try:
            return json.loads(self._secrets_path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}

    def _write_secrets(self, data: dict[str, dict[str, str]]) -> None:
        if self._secrets_path is None:
            self._memory_secrets = data
            return
        temporary = self._secrets_path.with_suffix('.tmp')
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(data, handle)
        os.replace(temporary, self._secrets_path)
        try:
            os.chmod(self._secrets_path, 0o600)
        except OSError:  # Windows keeps its own ACLs.
            pass

    def credentials(self, conn_id: str) -> dict[str, str]:
        with self._lock:
            return dict(self._read_secrets().get(conn_id, {}))

    # ——— Connections ———

    def add_connection(
        self,
        provider: str,
        label: str,
        *,
        credentials: dict[str, str] | None = None,
        account: str = '',
        key_hint: str = '',
        webhook: bool = False,
    ) -> tuple[dict[str, Any], str | None]:
        """Create a connection; returns it and, for webhooks, the one-time URL token."""
        conn_id = secrets.token_hex(6)
        token = secrets.token_urlsafe(32) if webhook else None
        with self._lock, self._db:
            self._db.execute(
                'INSERT INTO connections (id, provider, label, account, key_hint, created, webhook_hash) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (conn_id, provider, label[:80], account[:120], key_hint, time.time(),
                 _digest(token) if token else None),
            )
            if credentials:
                data = self._read_secrets()
                data[conn_id] = dict(credentials)
                self._write_secrets(data)
        return self.connection(conn_id), token

    def connection(self, conn_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                'SELECT c.id, c.provider, c.label, c.account, c.key_hint, c.created, c.last_sync, '
                'c.last_status, c.last_error, c.synced_until, c.webhook_hash IS NOT NULL, '
                '(SELECT COUNT(*) FROM sales s WHERE s.conn_id = c.id) '
                'FROM connections c WHERE c.id = ?',
                (conn_id,),
            ).fetchone()
        if row is None:
            return None
        keys = ('id', 'provider', 'label', 'account', 'key_hint', 'created', 'last_sync',
                'last_status', 'last_error', 'synced_until', 'webhook', 'sales_lines')
        result = dict(zip(keys, row))
        result['webhook'] = bool(result['webhook'])
        return result

    def connections(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = [r[0] for r in self._db.execute('SELECT id FROM connections ORDER BY created')]
        return [c for c in (self.connection(i) for i in ids) if c]

    def connection_for_webhook(self, token: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                'SELECT id FROM connections WHERE webhook_hash = ?', (_digest(token),)
            ).fetchone()
        return self.connection(row[0]) if row else None

    def delete_connection(self, conn_id: str) -> bool:
        with self._lock, self._db:
            deleted = self._db.execute('DELETE FROM connections WHERE id = ?', (conn_id,)).rowcount
            data = self._read_secrets()
            if data.pop(conn_id, None) is not None:
                self._write_secrets(data)
        return bool(deleted)

    def mark_sync(self, conn_id: str, *, ok: bool, error: str = '', synced_until: float | None = None) -> None:
        with self._lock, self._db:
            self._db.execute(
                'UPDATE connections SET last_sync = ?, last_status = ?, last_error = ?, '
                'synced_until = COALESCE(?, synced_until) WHERE id = ?',
                (time.time(), 'ok' if ok else 'error', error[:300], synced_until, conn_id),
            )

    # ——— Sales ———

    def upsert_sales(self, conn_id: str, lines: Iterable[SaleLine]) -> int:
        rows = [
            (conn_id, l.external_id, l.line_no, l.ts, l.product, product_key(l.product), l.quantity,
             l.unit_price, l.total, l.currency, l.status)
            for l in lines
        ]
        if not rows:
            return 0
        with self._lock, self._db:
            self._db.executemany(
                'INSERT INTO sales (conn_id, external_id, line_no, ts, product, product_key, quantity, '
                'unit_price, total, currency, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(conn_id, external_id, line_no) DO UPDATE SET ts = excluded.ts, '
                'product = excluded.product, product_key = excluded.product_key, '
                'quantity = excluded.quantity, unit_price = excluded.unit_price, '
                'total = excluded.total, currency = excluded.currency, status = excluded.status',
                rows,
            )
            self._db.execute('DELETE FROM sales WHERE ts < ?', (time.time() - SALES_RETENTION_S,))
        return len(rows)

    def sales(self, since: float, until: float) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._db.execute(
                'SELECT s.conn_id, c.label, s.external_id, s.line_no, s.ts, s.product, s.product_key, '
                's.quantity, s.unit_price, s.total, s.currency, s.status '
                'FROM sales s JOIN connections c ON c.id = s.conn_id '
                'WHERE s.ts >= ? AND s.ts < ? ORDER BY s.ts',
                (since, until),
            )
            keys = [d[0] for d in cursor.description]
            keys[1] = 'source'
            return [dict(zip(keys, row)) for row in cursor.fetchall()]

    def known_external_ids(self, conn_id: str, since: float) -> frozenset[str]:
        with self._lock:
            return frozenset(r[0] for r in self._db.execute(
                'SELECT DISTINCT external_id FROM sales WHERE conn_id = ? AND ts >= ?', (conn_id, since)))

    def known_products(self) -> list[dict[str, Any]]:
        """Every product ever sold with its most recent display name and volume."""
        with self._lock:
            rows = self._db.execute(
                'SELECT product_key, MAX(product), SUM(quantity), MAX(ts) FROM sales '
                "WHERE status = 'paid' GROUP BY product_key ORDER BY SUM(quantity) DESC"
            ).fetchall()
        return [
            {'product_key': key, 'product': name, 'quantity': qty, 'last_sold': last}
            for key, name, qty, last in rows
        ]

    # ——— Product map ———

    def product_map(self) -> dict[str, str]:
        with self._lock:
            return dict(self._db.execute('SELECT product_key, container FROM product_map'))

    def set_product_container(self, key: str, container: str | None) -> None:
        with self._lock, self._db:
            if container is None:
                self._db.execute('DELETE FROM product_map WHERE product_key = ?', (key,))
            else:
                self._db.execute(
                    'INSERT INTO product_map (product_key, container, updated) VALUES (?, ?, ?) '
                    'ON CONFLICT(product_key) DO UPDATE SET container = excluded.container, '
                    'updated = excluded.updated',
                    (key, container, time.time()),
                )
