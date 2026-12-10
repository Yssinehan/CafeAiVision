"""Server-side activity log behind the web dashboard.

Only analysis metadata is kept (time, source, classes, confidences, latency);
images are never stored. Set ``CAFEVISION_DATA_DIR`` to persist the log in
``activity.sqlite3``; without it the log lives in memory until restart.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

RETENTION_SECONDS = 30 * 24 * 3600
TIMELINE_MINUTES = 60
RECENT_LIMIT = 12

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    source TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    objects INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS analyses_ts ON analyses(ts);
CREATE TABLE IF NOT EXISTS objects (
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS objects_analysis ON objects(analysis_id);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    track TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS observations_ts ON observations(ts);
"""


class ActivityLog:
    def __init__(self, path: str | os.PathLike[str] | None = None):
        target = ':memory:'
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            target = str(path)
        self._db = sqlite3.connect(target, check_same_thread=False)
        self._db.execute('PRAGMA foreign_keys = ON')
        if target != ':memory:':
            self._db.execute('PRAGMA journal_mode = WAL')
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self._writes = 0
        self.started_at = time.time()
        self.persistent = target != ':memory:'

    def record(
        self,
        source: str,
        latency_ms: float,
        detections: Iterable[dict[str, Any]],
        *,
        now: float | None = None,
    ) -> None:
        ts = time.time() if now is None else now
        rows = [(str(d['class_name']), float(d['confidence'])) for d in detections]
        with self._lock, self._db:
            cursor = self._db.execute(
                'INSERT INTO analyses (ts, source, latency_ms, objects) VALUES (?, ?, ?, ?)',
                (ts, source, float(latency_ms), len(rows)),
            )
            self._db.executemany(
                'INSERT INTO objects (analysis_id, class_name, confidence) VALUES (?, ?, ?)',
                [(cursor.lastrowid, name, conf) for name, conf in rows],
            )
            self._writes += 1
            if self._writes % 500 == 0:
                self._db.execute('DELETE FROM analyses WHERE ts < ?', (ts - RETENTION_SECONDS,))
                self._db.execute('DELETE FROM observations WHERE ts < ?', (ts - RETENTION_SECONDS,))

    def record_observations(
        self, observations: Iterable[dict[str, Any]], *, now: float | None = None
    ) -> int:
        """Store unique containers confirmed by the live tracker (one row per track)."""
        ts = time.time() if now is None else now
        rows = [
            (ts, str(o['class_name'])[:40], float(o.get('confidence') or 0.0), str(o.get('track') or '')[:60])
            for o in observations
        ]
        if rows:
            with self._lock, self._db:
                self._db.executemany(
                    'INSERT INTO observations (ts, class_name, confidence, track) VALUES (?, ?, ?, ?)',
                    rows,
                )
        return len(rows)

    def observations(self, since: float, until: float) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                'SELECT id, ts, class_name, confidence FROM observations '
                'WHERE ts >= ? AND ts < ? ORDER BY ts',
                (since, until),
            ).fetchall()
        return [
            {'id': i, 'ts': ts, 'class_name': name, 'confidence': conf}
            for i, ts, name, conf in rows
        ]

    def live_minutes(self, since: float, until: float) -> set[int]:
        """Minutes (epoch // 60) during which at least one live frame was analysed."""
        with self._lock:
            return {
                int(row[0])
                for row in self._db.execute(
                    "SELECT DISTINCT CAST(ts / 60 AS INTEGER) FROM analyses "
                    "WHERE source = 'live' AND ts >= ? AND ts < ?",
                    (since, until),
                )
            }

    def stats(self, *, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        with self._lock:
            db = self._db
            total, photos, lives, objects = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(source = 'photo'), 0), "
                "COALESCE(SUM(source = 'live'), 0), COALESCE(SUM(objects), 0) FROM analyses"
            ).fetchone()
            mean_conf = db.execute('SELECT AVG(confidence) FROM objects').fetchone()[0]
            latencies = [
                row[0]
                for row in db.execute(
                    'SELECT latency_ms FROM analyses ORDER BY id DESC LIMIT 500'
                )
            ]
            classes = [
                {'class_name': name, 'count': count, 'mean_confidence': conf}
                for name, count, conf in db.execute(
                    'SELECT class_name, COUNT(*), AVG(confidence) FROM objects '
                    'GROUP BY class_name ORDER BY COUNT(*) DESC, class_name'
                )
            ]
            start_minute = int(now // 60) - TIMELINE_MINUTES + 1
            buckets = {
                minute: (frames, found)
                for minute, frames, found in db.execute(
                    'SELECT CAST(ts / 60 AS INTEGER) AS minute, COUNT(*), SUM(objects) '
                    'FROM analyses WHERE ts >= ? GROUP BY minute',
                    (start_minute * 60,),
                )
            }
            recent_rows = db.execute(
                'SELECT id, ts, source, latency_ms, objects FROM analyses '
                "WHERE source = 'photo' ORDER BY id DESC LIMIT ?",
                (RECENT_LIMIT,),
            ).fetchall()
            recent = []
            for analysis_id, ts, source, latency, count in recent_rows:
                found = [
                    {'class_name': name, 'confidence': conf}
                    for name, conf in db.execute(
                        'SELECT class_name, confidence FROM objects WHERE analysis_id = ? '
                        'ORDER BY confidence DESC',
                        (analysis_id,),
                    )
                ]
                recent.append(
                    {
                        'ts': ts,
                        'source': source,
                        'latency_ms': latency,
                        'objects': count,
                        'detections': found,
                    }
                )

        return {
            'generated_at': now,
            'uptime_s': now - self.started_at,
            'persistent': self.persistent,
            'totals': {
                'analyses': total,
                'photo_analyses': photos,
                'live_frames': lives,
                'objects': objects,
                'mean_confidence': mean_conf,
                'latency_p50_ms': _percentile(latencies, 0.5),
                'latency_p95_ms': _percentile(latencies, 0.95),
            },
            'classes': classes,
            'timeline': [
                {
                    'minute_ts': (start_minute + offset) * 60,
                    'frames': buckets.get(start_minute + offset, (0, 0))[0],
                    'objects': buckets.get(start_minute + offset, (0, 0))[1] or 0,
                }
                for offset in range(TIMELINE_MINUTES)
            ],
            'recent': recent,
        }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def activity_log_from_env() -> ActivityLog:
    data_dir = os.environ.get('CAFEVISION_DATA_DIR', '').strip()
    return ActivityLog(Path(data_dir) / 'activity.sqlite3' if data_dir else None)
