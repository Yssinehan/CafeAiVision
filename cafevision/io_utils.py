"""Stockage des résultats (fichiers CSV/JSON, sans données biométriques)."""
from __future__ import annotations
import csv
import json
from pathlib import Path

EVENT_FIELDS = ['event_id', 'track_id', 'timestamp_s', 'beverage_type',
                'object_type', 'confidence', 'direction', 'source', 'model_name']
POS_FIELDS = ['timestamp_s', 'product', 'quantity', 'status']
MATCH_FIELDS = ['event_id', 'timestamp_s', 'beverage_type', 'status', 'matched_pos', 'commentaire']

def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
