"""POS orchestration: connect, sync, webhook ingestion, CSV import, scheduling."""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import timezone, tzinfo
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..activity import ActivityLog
from .base import Connector, HttpFn, PosError, urllib_transport
from .generic import iter_chunks, parse_csv, parse_webhook
from .registry import discover_connectors
from .store import PosStore, mask_secret

logger = logging.getLogger(__name__)

INITIAL_HISTORY_S = 7 * 24 * 3600
SYNC_OVERLAP_S = 30 * 60  # Re-read the last 30 min: tickets closed or refunded late.
DEFAULT_SYNC_INTERVAL_S = 120

GENERIC_PROVIDERS = (
    {
        'id': 'webhook',
        'name': 'Webhook universel',
        'kind': 'webhook',
        'key_help': 'Pour toute caisse capable d’appeler une URL à chaque vente, directement ou via Zapier / Make.',
    },
    {
        'id': 'csv',
        'name': 'Import CSV',
        'kind': 'csv',
        'key_help': 'Exportez les ventes de votre caisse en CSV (ou Excel → « Enregistrer sous » CSV) puis importez le fichier.',
    },
)


def zone(name: str | None) -> tzinfo:
    if not name:
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise PosError(f'Fuseau horaire inconnu : {name!r}') from None


class PosService:
    def __init__(
        self,
        store: PosStore,
        activity: ActivityLog,
        *,
        connectors: dict[str, type[Connector]] | None = None,
        http: HttpFn = urllib_transport,
        clock: Callable[[], float] = time.time,
    ):
        self.store = store
        self.activity = activity
        self.connectors = discover_connectors() if connectors is None else connectors
        self.http = http
        self.clock = clock
        self._sync_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._scheduler: threading.Thread | None = None
        self._stop = threading.Event()
        self.background_sync = True  # Tests turn this off to stay deterministic.

    # ——— Catalogue ———

    def providers(self) -> list[dict[str, Any]]:
        listed = [{**cls.describe(), 'kind': 'api'} for cls in self.connectors.values()]
        return listed + [dict(p) for p in GENERIC_PROVIDERS]

    # ——— Connections ———

    def connect(self, provider: str, label: str, credentials: dict[str, Any]) -> dict[str, Any]:
        cls = self.connectors.get(provider)
        if cls is None:
            raise PosError('Caisse inconnue.')
        declared = {f.key for f in cls.fields}
        clean = {k: str(v).strip()[:4096] for k, v in (credentials or {}).items() if k in declared and v is not None}
        connector = cls(clean, http=self.http)
        account = connector.test()
        secret_fields = [f.key for f in cls.fields if f.secret and clean.get(f.key)]
        hint = mask_secret(clean[secret_fields[0]]) if secret_fields else ''
        connection, _ = self.store.add_connection(
            provider, (label or '').strip() or cls.name, credentials=clean, account=account, key_hint=hint
        )
        if self.background_sync:
            self.sync_in_background(connection['id'])
        return connection

    def create_webhook(self, label: str) -> tuple[dict[str, Any], str]:
        connection, token = self.store.add_connection(
            'webhook', (label or '').strip() or 'Webhook universel', webhook=True, key_hint='URL secrète'
        )
        assert token is not None
        return connection, token

    def ingest_webhook(self, token: str, payload: Any, tz_name: str | None = None) -> int:
        connection = self.store.connection_for_webhook(token)
        if connection is None:
            raise LookupError('webhook inconnu')
        lines = parse_webhook(payload, zone(tz_name or os.environ.get('CAFEVISION_TZ')))
        count = self.store.upsert_sales(connection['id'], lines)
        self.store.mark_sync(connection['id'], ok=True)
        return count

    def import_csv(self, data: bytes, tz_name: str | None, conn_id: str | None = None,
                   label: str = '') -> dict[str, Any]:
        lines, report = parse_csv(data, zone(tz_name))
        if not lines:
            raise PosError('Aucune vente lisible dans ce fichier.' + (' ' + report['errors'][0] if report['errors'] else ''))
        connection = self.store.connection(conn_id) if conn_id else None
        if connection is None or connection['provider'] != 'csv':
            connection, _ = self.store.add_connection('csv', (label or '').strip() or 'Import CSV', key_hint='Fichier')
        imported = sum(self.store.upsert_sales(connection['id'], chunk) for chunk in iter_chunks(lines))
        self.store.mark_sync(connection['id'], ok=True, synced_until=max(l.ts for l in lines))
        return {'connection': self.store.connection(connection['id']), 'imported': imported, **report}

    def delete(self, conn_id: str) -> bool:
        return self.store.delete_connection(conn_id)

    # ——— Sync ———

    def _lock(self, conn_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._sync_locks.setdefault(conn_id, threading.Lock())

    def sync(self, conn_id: str) -> dict[str, Any]:
        connection = self.store.connection(conn_id)
        if connection is None:
            raise LookupError('connexion inconnue')
        cls = self.connectors.get(connection['provider'])
        if cls is None:  # Webhook / CSV: nothing to pull.
            return {'connection': connection, 'lines': 0}
        lock = self._lock(conn_id)
        if not lock.acquire(blocking=False):
            raise PosError('Synchronisation déjà en cours.')
        try:
            now = self.clock()
            since = (connection['synced_until'] - SYNC_OVERLAP_S) if connection['synced_until'] else now - INITIAL_HISTORY_S
            connector = cls(self.store.credentials(conn_id), http=self.http)
            connector.known_ids = self.store.known_external_ids(conn_id, since)
            count = 0
            for chunk in iter_chunks(connector.fetch_sales(since, now)):
                count += self.store.upsert_sales(conn_id, chunk)
            self.store.mark_sync(conn_id, ok=True, synced_until=now)
        except PosError as exc:
            self.store.mark_sync(conn_id, ok=False, error=str(exc))
            raise
        except Exception as exc:
            logger.exception('Synchronisation de caisse %s en échec', connection['provider'])
            self.store.mark_sync(conn_id, ok=False, error='Erreur interne pendant la synchronisation.')
            raise PosError('Erreur interne pendant la synchronisation.') from exc
        finally:
            lock.release()
        return {'connection': self.store.connection(conn_id), 'lines': count}

    def sync_in_background(self, conn_id: str) -> None:
        def run() -> None:
            try:
                self.sync(conn_id)
            except (PosError, LookupError):
                pass  # Already recorded on the connection.

        threading.Thread(target=run, name=f'pos-sync-{conn_id}', daemon=True).start()

    def sync_all(self) -> None:
        now = self.clock()
        for connection in self.store.connections():
            cls = self.connectors.get(connection['provider'])
            if cls is None:
                continue
            if connection['last_sync'] and now - connection['last_sync'] < cls.min_sync_interval_s:
                continue  # Respect the provider's API quota.
            try:
                self.sync(connection['id'])
            except (PosError, LookupError):
                continue

    def start_scheduler(self, interval_s: float = DEFAULT_SYNC_INTERVAL_S) -> None:
        if self._scheduler is not None:
            return

        def loop() -> None:
            while not self._stop.wait(interval_s):
                self.sync_all()

        self._scheduler = threading.Thread(target=loop, name='pos-scheduler', daemon=True)
        self._scheduler.start()


def pos_service_from_env(activity: ActivityLog) -> PosService:
    data_dir = os.environ.get('CAFEVISION_DATA_DIR', '').strip()
    service = PosService(PosStore(Path(data_dir) if data_dir else None), activity)
    if os.environ.get('CAFEVISION_POS_SYNC', '').strip() == '1':
        interval = float(os.environ.get('CAFEVISION_POS_SYNC_INTERVAL', DEFAULT_SYNC_INTERVAL_S))
        service.start_scheduler(max(30.0, interval))
    return service
