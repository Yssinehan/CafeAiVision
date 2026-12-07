"""Per-video paths and persistence for independent manual annotations."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from .evaluation import GROUND_TRUTH_FIELDS, ground_truth_for_video, load_ground_truth_csv


def video_artifact_key(video_name: str) -> str:
    """Return a filesystem-safe per-video key derived only from its filename."""
    stem = Path(video_name.replace('\\', '/')).stem
    key = re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('._-')
    if not key:
        raise ValueError('Le nom de vidéo ne contient aucun caractère exploitable')
    return key


def video_artifact_paths(
    video_name: str, *, root: str | Path = '.'
) -> dict[str, Path]:
    """Keep calibration, manual annotations, and evaluation separate per video."""
    base = Path(root)
    key = video_artifact_key(video_name)
    return {
        'calibration': base / 'outputs' / key / 'calibration.json',
        'annotations': base / 'annotations' / key / 'ground_truth.csv',
        'evaluation': base / 'outputs' / 'evaluation' / key,
    }


def load_video_annotations(
    path: str | Path, video_name: str
) -> list[dict[str, Any]]:
    annotation_path = Path(path)
    if not annotation_path.is_file():
        return []
    rows = load_ground_truth_csv(annotation_path)
    selected = ground_truth_for_video(rows, video_name)
    return [
        {field: row[field] for field in GROUND_TRUTH_FIELDS}
        for row in selected
    ]


def serialize_video_annotations(
    video_name: str, rows: list[dict[str, Any]]
) -> str:
    """Validate and serialize using the evaluation module's existing CSV schema."""
    fields = list(GROUND_TRUTH_FIELDS)
    for optional_field in (
        'annotation_id', 'frame_number', 'ambiguous', 'status',
        'annotated_start_s', 'annotated_end_s',
    ):
        if any(optional_field in row for row in rows):
            fields.append(optional_field)
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        output_row = {
            'video': Path(video_name.replace('\\', '/')).name,
            'timestamp': row.get('timestamp', ''),
            'object_type': row.get('object_type', ''),
            'direction': row.get('direction', ''),
            'counted': row.get('counted', ''),
        }
        for optional_field in fields[len(GROUND_TRUTH_FIELDS):]:
            output_row[optional_field] = row.get(optional_field, '')
        writer.writerow(output_row)
    contents = output.getvalue()
    validated = load_ground_truth_csv(io.StringIO(contents))
    if len(validated) != len(rows):
        raise ValueError('Le nombre d’annotations CSV ne correspond pas')
    return contents


def save_video_annotations(
    path: str | Path, video_name: str, rows: list[dict[str, Any]]
) -> str:
    contents = serialize_video_annotations(video_name, rows)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(contents, encoding='utf-8-sig', newline='')
    return contents
