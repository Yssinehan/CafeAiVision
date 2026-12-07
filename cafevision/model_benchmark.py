"""Reproducible, same-frame detection benchmarks for optional model adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import threading
import time
from typing import Any, Iterable

import numpy as np


COMMON_CLASSES = ('bottle', 'cup', 'wine glass')
COMMON_CLASS_IDS = {name: index for index, name in enumerate(COMMON_CLASSES)}
COCO_CONTAINER_NAMES = {name.casefold(): name for name in COMMON_CLASSES}
RTMDET_MODEL_ID = 'rtmdet_tiny_8xb32-300e_coco'
RTMDET_DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent.parent
    / 'models'
    / 'rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth'
)


@dataclass(frozen=True)
class BenchmarkDetection:
    """Bounding boxes use pixel xyxy coordinates in the original frame."""

    class_id: int
    model_class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def _class_name(names: Any, class_id: int) -> str:
    try:
        value = names[class_id]
    except (IndexError, KeyError, TypeError):
        return ''
    return str(value).strip().casefold()


class YOLO26nAdapter:
    name = 'YOLO26n'

    def __init__(
        self,
        weights: str = 'yolo26n.pt',
        *,
        device: str = 'cpu',
        allow_download: bool = False,
    ):
        start = time.perf_counter()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                'Ultralytics est absent; installez les dépendances principales.'
            ) from exc
        if (
            not allow_download
            and not Path(weights).is_file()
            and Path(weights).suffix.casefold() == '.pt'
        ):
            raise FileNotFoundError(
                f'Poids YOLO absents: {weights}. Autorisez leur téléchargement '
                'dans le benchmark ou indiquez un fichier local.'
            )
        self.model = YOLO(weights)
        self.weights = weights
        self.device = device
        self.initialization_s = time.perf_counter() - start

    def predict(
        self, frame_bgr: np.ndarray, *, threshold: float
    ) -> tuple[list[BenchmarkDetection], dict[str, float]]:
        results = self.model.predict(
            source=frame_bgr,
            conf=threshold,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        boxes = getattr(result, 'boxes', None)
        normalized = []
        if boxes is not None:
            coords = boxes.xyxy.cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            names = getattr(result, 'names', self.model.names)
            for xyxy, model_class_id, confidence in zip(
                coords, class_ids, confidences
            ):
                name = _class_name(names, int(model_class_id))
                if name not in COCO_CONTAINER_NAMES:
                    continue
                normalized.append(BenchmarkDetection(
                    class_id=COMMON_CLASS_IDS[name],
                    model_class_id=int(model_class_id),
                    class_name=name,
                    confidence=float(confidence),
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                ))
        speed = getattr(result, 'speed', {}) or {}
        return normalized, {
            key: float(value)
            for key, value in speed.items()
            if key in {'preprocess', 'inference', 'postprocess'}
        }


class RFDETRNanoAdapter:
    name = 'RF-DETR Nano'

    def __init__(self, *, device: str = 'cpu'):
        started = time.perf_counter()
        try:
            from rfdetr import RFDETRNano
        except ImportError as exc:
            raise RuntimeError(
                'RF-DETR optionnel absent. Créez un environnement séparé avec '
                '`pip install -r requirements-benchmark.txt`.'
            ) from exc
        import torch

        self.model = RFDETRNano()
        model_context = getattr(self.model, 'model', None)
        torch_model = getattr(model_context, 'model', None)
        if (
            model_context is None
            or torch_model is None
            or not hasattr(torch_model, 'to')
        ):
            raise RuntimeError(
                'La version RF-DETR ne fournit pas le contexte PyTorch attendu; '
                'impossible de garantir le device demandé.'
            )
        torch_model.to(device)
        model_context.device = torch.device(device)
        self.device = device
        self.initialization_s = time.perf_counter() - started

    @staticmethod
    def _prediction_class_names(prediction: Any, model: Any) -> Any:
        data = getattr(prediction, 'data', None)
        if isinstance(data, dict) and 'class_name' in data:
            return data['class_name']
        try:
            from rfdetr.assets.coco_classes import COCO_CLASSES
        except ImportError:
            for owner in (prediction, model):
                names = getattr(owner, 'class_names', None)
                if names is not None:
                    return names
                names = getattr(owner, 'names', None)
                if names is not None:
                    return names
            return None
        return COCO_CLASSES

    @staticmethod
    def _to_list(values: Any) -> list:
        if hasattr(values, 'tolist'):
            return values.tolist()
        return list(values)

    def predict(
        self, frame_bgr: np.ndarray, *, threshold: float
    ) -> tuple[list[BenchmarkDetection], dict[str, float]]:
        from PIL import Image

        frame_rgb = frame_bgr[:, :, ::-1].copy()
        prediction = self.model.predict(
            Image.fromarray(frame_rgb),
            threshold=threshold,
        )
        coords = getattr(prediction, 'xyxy', None)
        confidences = getattr(prediction, 'confidence', None)
        class_ids = getattr(prediction, 'class_id', None)
        if coords is None or confidences is None or class_ids is None:
            raise RuntimeError(
                'RF-DETR a retourné un format inconnu: xyxy, confidence et '
                'class_id sont requis.'
            )
        coords = self._to_list(coords)
        confidences = self._to_list(confidences)
        class_ids = self._to_list(class_ids)
        per_detection_names = self._prediction_class_names(
            prediction, self.model
        )
        has_per_detection_names = (
            per_detection_names is not None
            and isinstance(per_detection_names, (list, tuple, np.ndarray))
            and len(per_detection_names) == len(coords)
        )
        detections = []
        for detection_index, (xyxy, confidence, raw_class_id) in enumerate(zip(
            coords, confidences, class_ids
        )):
            model_class_id = int(raw_class_id)
            if has_per_detection_names:
                name = str(
                    per_detection_names[detection_index]
                ).strip().casefold()
            elif per_detection_names is None:
                raise RuntimeError(
                    'Métadonnées des classes RF-DETR indisponibles; aucun mapping '
                    'd’identifiants n’est supposé.'
                )
            elif isinstance(per_detection_names, (list, tuple, np.ndarray)):
                name = (
                    str(per_detection_names[model_class_id]).strip().casefold()
                    if 0 <= model_class_id < len(per_detection_names) else ''
                )
            else:
                name = _class_name(per_detection_names, model_class_id)
            if name not in COCO_CONTAINER_NAMES:
                continue
            detections.append(BenchmarkDetection(
                class_id=COMMON_CLASS_IDS[name],
                model_class_id=model_class_id,
                class_name=name,
                confidence=float(confidence),
                x1=float(xyxy[0]),
                y1=float(xyxy[1]),
                x2=float(xyxy[2]),
                y2=float(xyxy[3]),
            ))
        return detections, {}


class RTMDetTinyAdapter:
    """CPU inference adapter using MMDetection's official RTMDet-Tiny model."""

    name = 'RTMDet-Tiny'

    def __init__(
        self,
        weights: str | Path = RTMDET_DEFAULT_WEIGHTS,
        *,
        device: str = 'cpu',
    ):
        if device != 'cpu':
            raise ValueError('RTMDet-Tiny est configuré pour une inférence CPU.')
        checkpoint = Path(weights)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f'Poids RTMDet-Tiny absents: {checkpoint}. '
                'Téléchargez le checkpoint officiel avant le lancement.'
            )
        started = time.perf_counter()
        try:
            from mmdet.apis import DetInferencer
        except ImportError as exc:
            raise RuntimeError(
                'RTMDet-Tiny nécessite MMDetection, MMCV et MMEngine dans '
                'l’environnement actif; consultez requirements-rtmdet.txt.'
            ) from exc

        self.inferencer = DetInferencer(
            model=RTMDET_MODEL_ID,
            weights=str(checkpoint),
            device=device,
            show_progress=False,
        )
        self.model = self.inferencer.model
        metadata = getattr(self.model, 'dataset_meta', None)
        self.class_names = metadata.get('classes') if isinstance(metadata, dict) else None
        if not self.class_names:
            raise RuntimeError(
                'Métadonnées COCO de MMDetection absentes; mapping des classes '
                'RTMDet impossible.'
            )
        self.weights = str(checkpoint)
        self.device = device
        self.initialization_s = time.perf_counter() - started

    def predict(
        self, frame_bgr: np.ndarray, *, threshold: float
    ) -> tuple[list[BenchmarkDetection], dict[str, float]]:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Le seuil RTMDet doit être compris entre 0 et 1.')
        result = self.inferencer(
            frame_bgr,
            pred_score_thr=threshold,
            return_datasamples=True,
        )
        samples = result.get('predictions') if isinstance(result, dict) else None
        if not samples:
            raise RuntimeError(
                'MMDetection n’a pas retourné de DataSample pour la frame.'
            )
        instances = getattr(samples[0], 'pred_instances', None)
        if instances is None:
            raise RuntimeError(
                'Sortie RTMDet invalide: pred_instances est absent.'
            )
        boxes = np.asarray(instances.bboxes.detach().cpu().numpy())
        scores = np.asarray(instances.scores.detach().cpu().numpy())
        labels = np.asarray(instances.labels.detach().cpu().numpy())
        if boxes.shape != (len(scores), 4) or len(labels) != len(scores):
            raise RuntimeError(
                'Sortie RTMDet invalide: nombres ou forme des boîtes, scores '
                'et classes incohérents.'
            )

        detections = []
        for box, score, raw_label in zip(boxes, scores, labels):
            model_class_id = int(raw_label)
            if not 0 <= model_class_id < len(self.class_names):
                raise RuntimeError(
                    f'Identifiant de classe COCO RTMDet inconnu: {model_class_id}.'
                )
            name = str(self.class_names[model_class_id]).strip().casefold()
            if name not in COCO_CONTAINER_NAMES or float(score) < threshold:
                continue
            detections.append(BenchmarkDetection(
                class_id=COMMON_CLASS_IDS[name],
                model_class_id=model_class_id,
                class_name=name,
                confidence=float(score),
                x1=float(box[0]),
                y1=float(box[1]),
                x2=float(box[2]),
                y2=float(box[3]),
            ))
        return detections, {}


def sample_video_frames(
    video_path: str | Path,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    every_n_frames: int = 30,
    max_frames: int = 120,
) -> tuple[list[tuple[int, float, np.ndarray]], dict[str, Any]]:
    """Use one deterministic frame list for every selected detector."""
    import cv2

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f'Vidéo introuvable: {path}')
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError('Le début doit être un temps fini positif ou nul.')
    if every_n_frames < 1 or max_frames < 1:
        raise ValueError('Les pas et limites de frames doivent être positifs.')
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f'Lecture vidéo impossible: {path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError('Métadonnées de durée/FPS vidéo invalides.')
    duration = frame_count / fps
    stop_s = duration if end_s is None else end_s
    if not math.isfinite(stop_s) or stop_s < start_s or start_s >= duration:
        capture.release()
        raise ValueError('L’intervalle temporel est invalide pour cette vidéo.')
    stop_s = min(stop_s, duration)
    first = max(0, int(start_s * fps))
    last = min(frame_count - 1, int(stop_s * fps))
    indices = list(range(first, last + 1, every_n_frames))[:max_frames]
    frames = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f'Lecture de la frame {index} impossible.')
            frames.append((index, index / fps, frame))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError('Aucune frame n’a été lue dans l’intervalle choisi.')
    return frames, {
        'file_name': path.name,
        'frame_count': frame_count,
        'fps': fps,
        'width': width,
        'height': height,
        'duration_s': duration,
        'start_s': start_s,
        'end_s': stop_s,
        'frame_indices': [frame[0] for frame in frames],
        'every_n_frames': every_n_frames,
        'full_interval_sampled': (
            every_n_frames == 1
            and len(frames) == last - first + 1
            and frames[0][0] == first
            and frames[-1][0] == last
        ),
    }


def apply_roi(
    frame: np.ndarray,
    detections: Iterable[BenchmarkDetection],
    roi: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, list[BenchmarkDetection], dict[str, int]]:
    """Crop a normalized ROI and map detector boxes back to original pixels."""
    if roi is None:
        return frame, list(detections), {'x1': 0, 'y1': 0, 'x2': frame.shape[1], 'y2': frame.shape[0]}
    left, top, right, bottom = roi
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError('La zone d’intérêt doit être normalisée et non vide.')
    height, width = frame.shape[:2]
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = max(x1 + 1, int(right * width)), max(y1 + 1, int(bottom * height))
    crop = frame[y1:y2, x1:x2]
    mapped = [
        BenchmarkDetection(
            **{
                **asdict(detection),
                'x1': detection.x1 + x1,
                'y1': detection.y1 + y1,
                'x2': detection.x2 + x1,
                'y2': detection.y2 + y1,
            }
        )
        for detection in detections
    ]
    return crop, mapped, {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}


def _memory_monitor():
    try:
        import psutil
    except ImportError:
        return None
    process = psutil.Process(os.getpid())
    state = {'peak_rss_bytes': process.memory_info().rss, 'running': True}

    def sample():
        while state['running']:
            state['peak_rss_bytes'] = max(
                state['peak_rss_bytes'], process.memory_info().rss
            )
            time.sleep(.025)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    return state, thread, process


def _draw_detections(frame: np.ndarray, detections: list[BenchmarkDetection]) -> np.ndarray:
    import cv2

    output = frame.copy()
    for detection in detections:
        point1 = (round(detection.x1), round(detection.y1))
        point2 = (round(detection.x2), round(detection.y2))
        cv2.rectangle(output, point1, point2, (0, 210, 80), 2)
        cv2.putText(
            output,
            f'{detection.class_name} {detection.confidence:.2f}',
            (point1[0], max(18, point1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            .5,
            (0, 210, 80),
            1,
            cv2.LINE_AA,
        )
    return output


def render_comparison_frame(
    frame: np.ndarray,
    frame_detections: dict[str, list[dict[str, Any]]],
) -> np.ndarray:
    """Draw each model's normalized output side by side for one selected frame."""
    import cv2

    panels = []
    for model_name, serialized in frame_detections.items():
        detections = [BenchmarkDetection(**item) for item in serialized]
        panel = _draw_detections(frame, detections)
        cv2.putText(
            panel, model_name, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
            .8, (255, 255, 255), 2, cv2.LINE_AA,
        )
        panels.append(panel)
    if not panels:
        raise ValueError('Aucune sortie de modèle disponible pour cette frame.')
    return cv2.hconcat(panels)


def _new_byte_tracker():
    try:
        from ultralytics.cfg import get_cfg
        from ultralytics.utils.checks import check_yaml
        from ultralytics.trackers.byte_tracker import BYTETracker
    except ImportError as exc:
        raise RuntimeError(
            'ByteTrack externe nécessite la dépendance Ultralytics.'
        ) from exc
    args = get_cfg(check_yaml('bytetrack.yaml'))
    args.track_buffer = 30
    return BYTETracker(args=args)


def _track_and_count(
    frames: list[tuple[int, float, np.ndarray]],
    predictions: list[list[BenchmarkDetection]],
    *,
    calibration: dict[str, Any],
) -> list[dict[str, Any]]:
    events, _ = _track_and_count_with_metrics(
        frames, predictions, calibration=calibration
    )
    return events


def _track_and_count_with_metrics(
    frames: list[tuple[int, float, np.ndarray]],
    predictions: list[list[BenchmarkDetection]],
    *,
    calibration: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from ultralytics.engine.results import Boxes
    from .counting import LineCounter, Observation

    tracker = _new_byte_tracker()
    counter = LineCounter(
        line_start=tuple(calibration['line_start']),
        line_end=tuple(calibration['line_end']),
        service_side=calibration['service_side'],
        margin=float(calibration['hysteresis']),
        max_missing_frames=30,
    )
    events = []
    unique_track_ids = set()
    track_observations = 0
    frames_with_tracks = 0
    input_detections = 0
    for (frame_index, timestamp_s, frame), detections in zip(frames, predictions):
        height, width = frame.shape[:2]
        input_detections += len(detections)
        box_rows = [
            [
                detection.x1, detection.y1, detection.x2, detection.y2,
                detection.confidence, detection.class_id,
            ]
            for detection in detections
        ]
        data = torch.tensor(box_rows, dtype=torch.float32)
        if not box_rows:
            data = torch.empty((0, 6), dtype=torch.float32)
        tracked = tracker.update(
            Boxes(data, (height, width)).cpu().numpy(), img=frame
        )
        observations = []
        for row in (tracked if tracked is not None else ()):
            detection_index = int(row[7])
            if not 0 <= detection_index < len(detections):
                continue
            track_id = int(row[4])
            unique_track_ids.add(track_id)
            track_observations += 1
            detection = detections[detection_index]
            observations.append(Observation(
                track_id=track_id,
                x=max(0.0, min(1.0, float((row[0] + row[2]) / 2 / width))),
                y=max(0.0, min(1.0, float((row[1] + row[3]) / 2 / height))),
                object_type=detection.class_name,
                beverage_type='indetermine',
                confidence=float(row[5]),
            ))
        if observations:
            frames_with_tracks += 1
        events.extend(
            event.to_dict()
            for event in counter.update(
                observations,
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                model_name='benchmark',
            )
        )
    tracking_metrics = {
        'input_detections': input_detections,
        'tracked_observations': track_observations,
        'unique_track_ids': len(unique_track_ids),
        'frames_with_tracks': frames_with_tracks,
        'detection_assignment_rate': (
            round(track_observations / input_detections, 4)
            if input_detections else None
        ),
        'identity_stability_status': 'not_evaluated_without_identity_ground_truth',
    }
    return events, tracking_metrics


def run_benchmark(
    video_path: str | Path,
    *,
    adapters: dict[str, Any],
    thresholds: dict[str, float],
    start_s: float = 0,
    end_s: float | None = None,
    every_n_frames: int = 30,
    max_frames: int = 120,
    warmup_frames: int = 2,
    roi: tuple[float, float, float, float] | None = None,
    calibration: dict[str, Any] | None = None,
    ground_truth_events: list[dict[str, Any]] | None = None,
    annotated_intervals: list[tuple[float, float]] | None = None,
    progress_callback: Any = None,
    output_dir: str | Path = 'outputs/model_benchmark',
) -> dict[str, Any]:
    """Run selected adapters against exactly the same sampled source frames."""
    if not adapters:
        raise ValueError('Sélectionnez au moins un détecteur.')
    if warmup_frames < 0:
        raise ValueError('Le nombre de frames de warm-up doit être positif ou nul.')
    if roi is not None:
        left, top, right, bottom = roi
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError('La zone d’intérêt doit être normalisée et non vide.')
    for name in adapters:
        threshold = thresholds.get(name)
        if threshold is None or not 0 <= threshold <= 1:
            raise ValueError(f'Seuil invalide ou absent pour {name}.')
    frames, video_meta = sample_video_frames(
        video_path,
        start_s=start_s,
        end_s=end_s,
        every_n_frames=every_n_frames,
        max_frames=max_frames,
    )
    report: dict[str, Any] = {
        'schema_version': 1,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'complete',
        'video': video_meta,
        'sampling': {
            'strategy': 'frame index stride, inclusive temporal interval',
            'same_frames_for_all_models': True,
            'roi_normalized': list(roi) if roi is not None else None,
        },
        'runtime': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'device': 'cpu',
            'cpu_count': os.cpu_count(),
            'torch_threads': None,
            'ram_bytes': None,
            'ultralytics_version': installed_version('ultralytics'),
            'torch_version': installed_version('torch'),
            'rfdetr_version': installed_version('rfdetr'),
            'mmdet_version': installed_version('mmdet'),
        },
        'ground_truth': {
            'detection_status': 'unavailable',
            'counting_status': 'unavailable',
            'reason': (
                'Aucune annotation de bounding boxes avec intervalles de couverture '
                'complets fournie au benchmark.'
            ),
        },
        'models': {},
    }
    if ground_truth_events is not None and annotated_intervals:
        report['ground_truth']['counting_status'] = 'available_for_evaluation'
        report['ground_truth']['reason'] = None
    try:
        import psutil
        report['runtime']['ram_bytes'] = psutil.virtual_memory().total
    except ImportError:
        pass
    try:
        import torch
        report['runtime']['torch_threads'] = torch.get_num_threads()
    except ImportError:
        pass

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    visualizations: dict[int, dict[str, np.ndarray]] = {}
    predictions_by_model: dict[str, list[list[BenchmarkDetection]]] = {}
    for model_name, adapter in adapters.items():
        model_report: dict[str, Any] = {
            'name': model_name,
            'status': 'complete',
            'threshold': thresholds[model_name],
            'initialization_s': getattr(adapter, 'initialization_s', None),
            'preprocess_ms_mean': None,
            'inference_ms_mean': None,
            'postprocess_ms_mean': None,
            'latency_ms_mean': None,
            'latency_ms_median': None,
            'latency_ms_p95': None,
            'fps': None,
            'rss_before_bytes': None,
            'rss_after_bytes': None,
            'peak_rss_bytes': None,
            'frame_count': len(frames),
            'detections': 0,
            'detections_by_class': {name: 0 for name in COMMON_CLASSES},
            'per_frame': [],
            'counting_events': None,
            'counting_evaluation': None,
            'error': None,
        }
        timer = _memory_monitor()
        if timer is not None:
            model_report['rss_before_bytes'] = timer[2].memory_info().rss
        elapsed_times = []
        model_predictions = []
        try:
            for frame_position, (frame_index, timestamp_s, frame) in enumerate(frames):
                roi_frame = frame
                roi_origin = (0, 0)
                if roi is not None:
                    left, top, right, bottom = roi
                    x1, y1 = int(left * frame.shape[1]), int(top * frame.shape[0])
                    x2 = max(x1 + 1, int(right * frame.shape[1]))
                    y2 = max(y1 + 1, int(bottom * frame.shape[0]))
                    roi_frame = frame[y1:y2, x1:x2]
                    roi_origin = (x1, y1)

                started = time.perf_counter()
                predictions, stage_times = adapter.predict(
                    roi_frame, threshold=thresholds[model_name]
                )
                latency_ms = (time.perf_counter() - started) * 1000
                if frame_position >= warmup_frames:
                    elapsed_times.append(latency_ms)
                mapped_predictions = [
                    BenchmarkDetection(
                        **{
                            **asdict(prediction),
                            'x1': prediction.x1 + roi_origin[0],
                            'y1': prediction.y1 + roi_origin[1],
                            'x2': prediction.x2 + roi_origin[0],
                            'y2': prediction.y2 + roi_origin[1],
                        }
                    )
                    for prediction in predictions
                ]
                model_predictions.append(mapped_predictions)
                model_report['detections'] += len(mapped_predictions)
                for prediction in mapped_predictions:
                    model_report['detections_by_class'][prediction.class_name] += 1
                model_report['per_frame'].append({
                    'frame_index': frame_index,
                    'timestamp_s': timestamp_s,
                    'detection_count': len(mapped_predictions),
                    'latency_ms': round(latency_ms, 4),
                    'warmup': frame_position < warmup_frames,
                    'model_stages_ms': stage_times,
                    'detections': [asdict(item) for item in mapped_predictions],
                })
                visualizations.setdefault(frame_index, {})[model_name] = (
                    _draw_detections(frame, mapped_predictions)
                )
                if progress_callback is not None:
                    progress_callback(
                        model_name, frame_position + 1, len(frames)
                    )
        except Exception as exc:
            model_report['status'] = 'error'
            model_report['error'] = f'{type(exc).__name__}: {exc}'
            report['status'] = 'partial'
        finally:
            if timer is not None:
                timer[0]['running'] = False
                timer[1].join(timeout=1)
                model_report['rss_after_bytes'] = timer[2].memory_info().rss
                model_report['peak_rss_bytes'] = timer[0]['peak_rss_bytes']
        if elapsed_times:
            model_report['latency_ms_mean'] = round(statistics.mean(elapsed_times), 4)
            model_report['latency_ms_median'] = round(statistics.median(elapsed_times), 4)
            model_report['latency_ms_p95'] = round(
                float(np.percentile(elapsed_times, 95)), 4
            )
            model_report['fps'] = round(1000 / statistics.mean(elapsed_times), 4)
        valid_stages = [
            row['model_stages_ms'] for row in model_report['per_frame']
            if row['model_stages_ms'] and not row['warmup']
        ]
        for key in ('preprocess', 'inference', 'postprocess'):
            values = [stage[key] for stage in valid_stages if key in stage]
            if values:
                model_report[f'{key}_ms_mean'] = round(statistics.mean(values), 4)
        predictions_by_model[model_name] = model_predictions
        report['models'][model_name] = model_report

    if calibration is not None and video_meta['full_interval_sampled']:
        for model_name, model_predictions in predictions_by_model.items():
            if report['models'][model_name]['status'] != 'complete':
                continue
            try:
                counted_events, tracking_metrics = _track_and_count_with_metrics(
                    frames, model_predictions, calibration=calibration
                )
                report['models'][model_name]['counting_events'] = counted_events
                report['models'][model_name]['counting_event_count'] = len(counted_events)
                report['models'][model_name]['tracking_metrics'] = tracking_metrics
                if ground_truth_events is not None and annotated_intervals:
                    from .evaluation import evaluate_events
                    report['models'][model_name]['counting_evaluation'] = evaluate_events(
                        counted_events,
                        ground_truth_events,
                        annotated_intervals=annotated_intervals,
                        tolerance_s=1.0,
                    )
                    report['ground_truth']['counting_status'] = 'evaluated'
            except Exception as exc:
                report['models'][model_name]['counting_error'] = (
                    f'{type(exc).__name__}: {exc}'
                )
                report['status'] = 'partial'
    else:
        report['ground_truth']['counting_status'] = 'unavailable'
        if calibration is None:
            report['ground_truth']['reason'] = (
                'Le comptage requiert une calibration propre à cette vidéo.'
            )
        else:
            report['ground_truth']['reason'] = (
                'Le comptage requiert un traitement de chaque frame de l’intervalle; '
                'échantillonnage ou limite de frames incomplet.'
            )

    if not any(model['status'] == 'complete' for model in report['models'].values()):
        report['status'] = 'failed'
    if visualizations:
        frame_index = next(iter(visualizations))
        images = visualizations[frame_index]
        if images:
            import cv2
            from PIL import Image

            ordered_names = list(adapters)
            panels = [
                images[name] for name in ordered_names if name in images
            ]
            if panels:
                comparison = cv2.hconcat(panels)
                image_path = output / f'comparison-frame-{frame_index:06d}.png'
                if not cv2.imwrite(str(image_path), comparison):
                    raise OSError(f'Impossible d’enregistrer {image_path}')
                report['comparison_image'] = str(image_path)
    write_benchmark_report(report, output)
    return report


def write_benchmark_report(report: dict[str, Any], output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    model_rows = []
    for name, result in report.get('models', {}).items():
        model_rows.append({
            'model': name,
            'status': result.get('status'),
            'threshold': result.get('threshold'),
            'sampled_frames': result.get('frame_count'),
            'detections': result.get('detections'),
            'bottle': result.get('detections_by_class', {}).get('bottle'),
            'cup': result.get('detections_by_class', {}).get('cup'),
            'wine_glass': result.get('detections_by_class', {}).get('wine glass'),
            'latency_ms_mean': result.get('latency_ms_mean'),
            'latency_ms_median': result.get('latency_ms_median'),
            'latency_ms_p95': result.get('latency_ms_p95'),
            'fps': result.get('fps'),
            'peak_rss_bytes': result.get('peak_rss_bytes'),
            'tracked_observations': result.get(
                'tracking_metrics', {}
            ).get('tracked_observations'),
            'unique_track_ids': result.get(
                'tracking_metrics', {}
            ).get('unique_track_ids'),
            'counting_event_count': result.get('counting_event_count'),
            'error': result.get('error'),
        })
    csv_path = output / 'report.csv'
    fields = list(model_rows[0]) if model_rows else ['model', 'status']
    with csv_path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(model_rows)
    lines = [
        '# CaféVision Model Benchmark',
        '',
        f"- Status: **{report.get('status', 'unknown')}**",
        f"- Video: `{report.get('video', {}).get('file_name', 'N/A')}`",
        f"- Frames: {len(report.get('video', {}).get('frame_indices', []))}",
        '- Detection Ground Truth: unavailable unless explicitly annotated.',
        '',
        '| Model | Status | Frames | Detections | Mean ms | Median ms | P95 ms | FPS | Peak RSS bytes |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, model in report.get('models', {}).items():
        lines.append(
            f"| {name} | {model.get('status')} | {model.get('frame_count')} | "
            f"{model.get('detections')} | {model.get('latency_ms_mean')} | "
            f"{model.get('latency_ms_median')} | {model.get('latency_ms_p95')} | "
            f"{model.get('fps')} | {model.get('peak_rss_bytes')} |"
        )
    lines.extend([
        '',
        'Detection counts are descriptive and are not an accuracy metric.',
        'Confidence thresholds may not be calibrated equally across models.',
        'A model winner requires representative, human-verified Ground Truth.',
    ])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
