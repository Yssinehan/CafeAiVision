"""Persistence and validation for normalized service-line calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def validate_calibration(data: dict[str, Any]) -> dict[str, Any]:
    try:
        start = tuple(float(value) for value in data['line_start'])
        end = tuple(float(value) for value in data['line_end'])
        service_side = str(data['service_side'])
        hysteresis = float(data.get('hysteresis', .01))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Calibration invalide: ligne, côté de service ou hystérésis absent') from exc

    if len(start) != 2 or len(end) != 2:
        raise ValueError('Chaque point de ligne doit contenir x et y')
    if any(not 0 <= value <= 1 for value in (*start, *end)):
        raise ValueError('Les coordonnées de ligne doivent être normalisées entre 0 et 1')
    if start == end:
        raise ValueError('Les deux points de ligne doivent être distincts')
    if service_side not in {'positive', 'negative'}:
        raise ValueError("service_side doit être 'positive' ou 'negative'")
    if not 0 <= hysteresis < .25:
        raise ValueError('hysteresis doit être compris entre 0 et 0.25')
    calibration = {
        'line_start': list(start),
        'line_end': list(end),
        'service_side': service_side,
        'hysteresis': hysteresis,
    }
    detector = data.get('detector')
    if detector is not None:
        if detector not in {'yolo', 'rtmdet_tiny'}:
            raise ValueError("detector doit être 'yolo' ou 'rtmdet_tiny'")
        calibration['detector'] = detector
    return calibration


def load_calibration(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding='utf-8') as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError('Le fichier de calibration doit contenir un objet JSON')
    return validate_calibration(data)


def save_calibration(path: str | Path, data: dict[str, Any]) -> dict[str, Any]:
    calibration = validate_calibration(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as file:
        json.dump(calibration, file, ensure_ascii=False, indent=2)
    return calibration


def normalized_line_from_canvas(
    line: dict[str, Any], *, canvas_width: int, canvas_height: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Convert Fabric.js canvas-space endpoints to normalized image coordinates."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError('Dimensions du canvas invalides')
    try:
        left = float(line.get('left', 0))
        top = float(line.get('top', 0))
        scale_x = float(line.get('scaleX', 1))
        scale_y = float(line.get('scaleY', 1))
        angle = math.radians(float(line.get('angle', 0)))
        flip_x = -1 if line.get('flipX', False) else 1
        flip_y = -1 if line.get('flipY', False) else 1
        points = []
        for endpoint in ('1', '2'):
            x = float(line[f'x{endpoint}']) * scale_x * flip_x
            y = float(line[f'y{endpoint}']) * scale_y * flip_y
            points.append((
                left + x * math.cos(angle) - y * math.sin(angle),
                top + x * math.sin(angle) + y * math.cos(angle),
            ))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("L'objet dessiné n'est pas une ligne exploitable") from exc
    normalized_points = (
        (points[0][0] / canvas_width, points[0][1] / canvas_height),
        (points[1][0] / canvas_width, points[1][1] / canvas_height),
    )
    if normalized_points[0] == normalized_points[1]:
        raise ValueError('La ligne de calibration doit avoir une longueur')
    return normalized_points
