"""Extraction des détections de contenants depuis les résultats Ultralytics."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence


COCO_CONTAINER_CLASSES = {'cup', 'wine glass', 'bottle', 'glass'}
KNOWN_BEVERAGES = {'espresso', 'cafe_au_lait', 'the', 'jus', 'eau', 'soda'}


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    visual_category: str
    beverage_type: str
    confidence: float
    track_id: int | None


def _class_name(names: Mapping[int, str] | Sequence[str], class_id: int) -> str:
    try:
        name = names[class_id]
    except (IndexError, KeyError):
        return ''
    return str(name).lower().strip()


def decode_detections(
    result: object,
    names: Mapping[int, str] | Sequence[str],
) -> list[Detection]:
    """Keep relevant detected classes whether or not tracking assigned an ID."""
    boxes = getattr(result, 'boxes', None)
    if boxes is None:
        return []

    coordinates = boxes.xyxy.cpu().tolist()
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    track_ids = boxes.id
    track_ids = track_ids.int().cpu().tolist() if track_ids is not None else [None] * len(coordinates)

    detections = []
    for coordinates, class_id, confidence, track_id in zip(
        coordinates, class_ids, confidences, track_ids
    ):
        name = _class_name(names, int(class_id))
        if name not in COCO_CONTAINER_CLASSES and name not in KNOWN_BEVERAGES:
            continue
        x1, y1, x2, y2 = (int(value) for value in coordinates)
        detections.append(Detection(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            visual_category=name,
            beverage_type=name if name in KNOWN_BEVERAGES else 'unknown',
            confidence=float(confidence),
            track_id=int(track_id) if track_id is not None else None,
        ))
    return detections
