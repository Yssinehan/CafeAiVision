"""Démonstration webcam avec confirmation des détections entre deux images."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING

from .detection import COCO_CONTAINER_CLASSES, KNOWN_BEVERAGES

if TYPE_CHECKING:
    from ultralytics.engine.results import Boxes, Results


class LiveDetectionFilter:
    """Display a box only if it matches a box in the preceding inference."""

    def __init__(self) -> None:
        self._previous: Boxes | None = None

    def confirm(self, result: Results) -> Results:
        previous = self._previous
        current = result.boxes
        self._previous = current
        if previous is None or current is None or not len(previous) or not len(current):
            return result[[]]

        from ultralytics.utils.metrics import box_iou

        overlaps = box_iou(previous.xyxy, current.xyxy)
        same_class = previous.cls[:, None] == current.cls
        candidates = (same_class & (overlaps >= 0.3)).nonzero().tolist()
        candidates.sort(key=lambda pair: overlaps[pair[0], pair[1]].item(), reverse=True)

        matched_previous: set[int] = set()
        matched_current: set[int] = set()
        for old_index, new_index in candidates:
            if old_index in matched_previous or new_index in matched_current:
                continue
            matched_previous.add(old_index)
            matched_current.add(new_index)
        return result[sorted(matched_current)]


def run_live(camera: int, *, model_path: str, confidence: float = 0.25) -> None:
    if camera < 0:
        raise ValueError('Le numéro de caméra doit être positif ou nul.')
    if not 0 < confidence <= 1:
        raise ValueError('Le seuil de confiance doit être compris entre 0 et 1.')

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Installe les dépendances indiquées dans requirements.txt.') from exc

    model = YOLO(model_path)
    relevant_names = COCO_CONTAINER_CLASSES | KNOWN_BEVERAGES
    class_ids = [
        class_id for class_id, name in model.names.items()
        if name.lower().strip() in relevant_names
    ]
    if model.task != 'detect' or not class_ids:
        raise ValueError('Choisis un modèle de détection entraîné sur les contenants.')

    detection_filter = LiveDetectionFilter()
    window = 'CafeVision | Webcam en direct | Q pour quitter'
    window_open = False
    predictions = model.predict(
        source=camera,
        stream=True,
        stream_buffer=False,
        classes=class_ids,
        conf=confidence,
        imgsz=416,
        device='cpu',
        show=False,
        save=False,
        verbose=False,
    )
    try:
        with closing(predictions):
            for result in predictions:
                if window_open:
                    try:
                        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                cv2.imshow(window, detection_filter.confirm(result).plot())
                window_open = True
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
    finally:
        if window_open:
            cv2.destroyAllWindows()
