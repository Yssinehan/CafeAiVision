"""Détection / tracking réel YOLO + ByteTrack dans une vidéo fournie par l'utilisateur."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any
from .counting import LineCounter, Observation
from .detection import COCO_CONTAINER_CLASSES, KNOWN_BEVERAGES, decode_detections
from .calibration import validate_calibration
from .io_utils import EVENT_FIELDS, write_csv, write_json
from .tracking import TrackDiagnostics, TrackHistory

logger = logging.getLogger(__name__)

DETECTOR_CHOICES = ('yolo', 'rtmdet_tiny')
DEFAULT_DETECTOR = 'yolo'
DEFAULT_YOLO_MODEL = 'yolo11n.pt'


def default_yolo_model_path() -> str:
    return os.environ.get('CAFEVISION_MODEL_PATH', DEFAULT_YOLO_MODEL)


def validate_detector(detector: str) -> str:
    if detector not in DETECTOR_CHOICES:
        raise ValueError(
            f'Détecteur invalide: {detector}. Choisissez parmi '
            f'{", ".join(DETECTOR_CHOICES)}.'
        )
    return detector


def resolve_detector(
    detector: str | None,
    project_config: dict | None = None,
) -> str:
    selected = detector
    if selected is None and project_config is not None:
        selected = project_config.get('detector', DEFAULT_DETECTOR)
    if selected is None:
        selected = DEFAULT_DETECTOR
    if not isinstance(selected, str):
        raise ValueError('Le champ detector doit être une chaîne de caractères.')
    return validate_detector(selected)


def _track_rtmdet_detections(
    tracker: Any,
    detections: list,
    frame: Any,
):
    import numpy as np
    import torch
    from ultralytics.engine.results import Boxes
    from .detection import Detection

    height, width = frame.shape[:2]
    rows = [
        [
            item.x1, item.y1, item.x2, item.y2,
            item.confidence, item.class_id,
        ]
        for item in detections
    ]
    data = (
        torch.tensor(rows, dtype=torch.float32)
        if rows else torch.empty((0, 6), dtype=torch.float32)
    )
    tracked = tracker.update(
        Boxes(data, (height, width)).cpu().numpy(),
        img=frame,
    )
    tracked = np.asarray(tracked)
    if tracked.size == 0:
        return []
    if tracked.ndim != 2 or tracked.shape[1] < 8:
        raise RuntimeError('ByteTrack a retourné un format de trajectoire invalide.')

    results = []
    for row in tracked:
        detection_index = int(row[7])
        if not 0 <= detection_index < len(detections):
            continue
        item = detections[detection_index]
        results.append(Detection(
            x1=int(item.x1),
            y1=int(item.y1),
            x2=int(item.x2),
            y2=int(item.y2),
            visual_category=item.class_name,
            beverage_type='unknown',
            confidence=float(row[5]),
            track_id=int(row[4]),
        ))
    return results


def analyze_video(video_path: str, *, output: str = 'outputs/reel',
                  source_name: str | None = None,
                  model_path: str | None = None, axis: str = 'x',
                  line_pos: float = .5, direction: str = 'positive',
                  conf: float = .25, save_video: bool = True, device: str = 'cpu',
                  max_frames: int = 0,
                  line_start: tuple[float, float] | None = None,
                  line_end: tuple[float, float] | None = None,
                  service_side: str | None = None, hysteresis: float = .01,
                  detector: str = DEFAULT_DETECTOR,
                  rtmdet_weights: str | None = None):
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f'Vidéo introuvable : {path}')
    detector = validate_detector(detector)
    if model_path is None:
        model_path = default_yolo_model_path()
    try:
        import cv2
        import numpy as np
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('Installe les dépendances : python -m pip install -r requirements.txt') from exc
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Lecture vidéo impossible : {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError('Dimensions vidéo invalides')
    if not 0 < conf <= 1:
        cap.release()
        raise ValueError('conf doit être compris entre 0 et 1')
    rtmdet_tracker = None
    try:
        if detector == 'yolo':
            model = YOLO(model_path)
            model_name = model_path
        else:
            from .model_benchmark import (
                RTMDET_DEFAULT_WEIGHTS,
                RTMDET_MODEL_ID,
                RTMDetTinyAdapter,
                _new_byte_tracker,
            )

            model = RTMDetTinyAdapter(
                weights=rtmdet_weights or RTMDET_DEFAULT_WEIGHTS,
                device=device,
            )
            rtmdet_tracker = _new_byte_tracker()
            model_name = RTMDET_MODEL_ID
    except Exception:
        cap.release()
        raise

    raw_frame_stats = [0, 0]

    def capture_raw_detections(predictor):
        boxes_total = 0
        containers_total = 0
        for raw_result in predictor.results:
            boxes = raw_result.boxes
            if boxes is None:
                continue
            class_ids = boxes.cls.int().tolist()
            boxes_total += len(class_ids)
            for class_id in class_ids:
                name = str(model.names[int(class_id)]).lower().strip()
                if name in COCO_CONTAINER_CLASSES or name in KNOWN_BEVERAGES:
                    containers_total += 1
        raw_frame_stats[:] = [boxes_total, containers_total]

    if detector == 'yolo':
        # This callback is registered before ByteTrack's callback, so it sees NMS detections.
        model.add_callback('on_predict_postprocess_end', capture_raw_detections)
    if line_start is not None or line_end is not None:
        calibration = validate_calibration({
            'line_start': line_start,
            'line_end': line_end,
            'service_side': service_side or direction,
            'hysteresis': hysteresis,
        })
        line_start = tuple(calibration['line_start'])
        line_end = tuple(calibration['line_end'])
        service_side = calibration['service_side']
        hysteresis = calibration['hysteresis']
    counter = LineCounter(
        axis=axis, position=line_pos, direction=direction,
        line_start=line_start, line_end=line_end,
        service_side=service_side, margin=hysteresis,
        max_missing_frames=30,
    )
    track_history = TrackHistory(max_missing_frames=30)
    track_diagnostics = TrackDiagnostics(
        fps=fps, width=w, height=h, max_missing_frames=30
    )
    writer = None
    if save_video:
        writer = cv2.VideoWriter(str(folder/'video_annotee.mp4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError('Échec création video_annotee.mp4 (codec MP4 manquant)')
    events = []
    detected_categories = Counter()
    detection_confidences = []
    raw_detections = 0
    raw_container_detections = 0
    tracked_detections = 0
    uncertain_observations = 0
    tracked_ids: set[int] = set()
    max_active_tracks = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and frame_idx >= max_frames):
                break
            observations = []
            # ByteTrack needs low-score boxes (>= track_low_thresh) to recover tracks.
            if detector == 'yolo':
                results = model.track(
                    frame, persist=True, tracker='bytetrack.yaml',
                    conf=min(conf, .1), verbose=False, imgsz=640,
                    device=device,
                )
                result = results[0]
                detections = decode_detections(result, model.names)
            else:
                raw_predictions, _ = model.predict(
                    frame, threshold=min(conf, .1)
                )
                raw_frame_stats[:] = [
                    len(raw_predictions), len(raw_predictions)
                ]
                detections = _track_rtmdet_detections(
                    rtmdet_tracker, raw_predictions, frame
                )
            raw_detections += raw_frame_stats[0]
            raw_container_detections += raw_frame_stats[1]
            for detection in detections:
                if detection.confidence < conf:
                    continue
                detected_categories[detection.visual_category] += 1
                detection_confidences.append(detection.confidence)
                if detection.track_id is not None:
                    tracked_detections += 1
                    tracked_ids.add(detection.track_id)
                    observations.append(Observation(
                        track_id=detection.track_id,
                        x=max(0, min(1, ((detection.x1+detection.x2)/2)/w)),
                        y=max(0, min(1, ((detection.y1+detection.y2)/2)/h)),
                        object_type=detection.visual_category,
                        beverage_type=(
                            detection.beverage_type
                            if detection.beverage_type != 'unknown' else 'indetermine'
                        ),
                        confidence=detection.confidence))
                else:
                    uncertain_observations += 1
                    logger.debug('incertain: classe=%s confiance=%.3f frame=%d sans_id',
                                 detection.visual_category, detection.confidence, frame_idx)
                if save_video:
                    cv2.rectangle(frame, (detection.x1, detection.y1),
                                  (detection.x2, detection.y2), (0, 240, 190), 2)
                    track_label = (
                        f'#{detection.track_id} TRACKING'
                        if detection.track_id is not None else 'ID -- UNCERTAIN'
                    )
                    cv2.putText(frame,
                                f'{track_label} {detection.visual_category} {detection.confidence:.2f}',
                                (detection.x1, max(20, detection.y1-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 240, 190), 2)
            frame_events = counter.update(
                observations, frame_index=frame_idx,
                timestamp_s=frame_idx/fps, model_name=model_name,
            )
            events.extend(frame_events)
            tracked_objects = track_history.update(
                (detection for detection in detections
                 if detection.confidence >= conf and detection.track_id is not None),
                frame_index=frame_idx)
            track_diagnostics.update(
                (detection for detection in detections
                 if detection.confidence >= conf and detection.track_id is not None),
                frame_index=frame_idx,
            )
            active_tracks = sum(track.state == 'tracking' for track in tracked_objects)
            lost_tracks = len(tracked_objects) - active_tracks
            max_active_tracks = max(max_active_tracks, active_tracks)
            for event in frame_events:
                track_diagnostics.record_crossing(event.track_id)
                logger.info('franchissement_confirme track_id=%d frame=%d temps=%.3fs',
                            event.track_id, frame_idx, event.timestamp_s)
                if save_video:
                    detection = next(
                        (item for item in detections if item.track_id == event.track_id),
                        None,
                    )
                    if detection is not None:
                        center = ((detection.x1 + detection.x2) // 2,
                                  (detection.y1 + detection.y2) // 2)
                        cv2.circle(frame, center, 18, (0, 255, 0), 3)
                        cv2.putText(frame, f'SERVICE #{event.track_id}',
                                    (center[0] + 8, center[1] - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
            if save_video:
                for track in tracked_objects:
                    if len(track.history) > 1:
                        cv2.polylines(
                            frame,
                            [np.array(track.history, dtype='int32')],
                            False, (255, 180, 0), 2,
                        )
                    if track.state == 'lost':
                        cv2.putText(frame, f'#{track.track_id} LOST',
                                    track.center, cv2.FONT_HERSHEY_SIMPLEX,
                                    .45, (150, 150, 150), 1)
                start_px = (int(counter.line_start[0] * w),
                            int(counter.line_start[1] * h))
                end_px = (int(counter.line_end[0] * w),
                          int(counter.line_end[1] * h))
                cv2.line(frame, start_px, end_px, (0, 165, 255), 3)
                midpoint = ((start_px[0] + end_px[0]) // 2,
                            (start_px[1] + end_px[1]) // 2)
                dx = counter.line_end[0] - counter.line_start[0]
                dy = counter.line_end[1] - counter.line_start[1]
                length = (dx * dx + dy * dy) ** .5
                side_factor = 1 if counter.service_side == 'positive' else -1
                arrow_end = (
                    int(midpoint[0] - dy / length * side_factor * 45),
                    int(midpoint[1] + dx / length * side_factor * 45),
                )
                cv2.arrowedLine(frame, midpoint, arrow_end, (0, 165, 255), 3)
                cv2.putText(frame, f'Service: {counter.service_side}',
                            (20, 65), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 165, 255), 2)
                cv2.putText(frame,
                            f'Services: {counter.count}  Suivis: {active_tracks}  Perdus: {lost_tracks}',
                            (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .75, (30, 255, 40), 2)
                writer.write(frame)
            if frame_idx and frame_idx % 100 == 0:
                logger.info(
                    'frame=%d yolo_brut=%d contenants_bruts=%d '
                    'sortie_tracker=%d suivis=%d incertains=%d',
                    frame_idx, raw_detections, raw_container_detections,
                    sum(detected_categories.values()), tracked_detections,
                    uncertain_observations,
                )
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    rows = [e.to_dict() for e in events]
    write_csv(folder/'events.csv', rows, EVENT_FIELDS)
    report = {    'mode': (
        'YOLO + ByteTrack sur vidéo fournie'
        if detector == 'yolo'
        else 'RTMDet-Tiny + ByteTrack sur vidéo fournie'
    ),
    'detector': detector,
    'fichier_source': source_name or str(path), 'modele': model_name,
              'resolution': {'width': w, 'height': h},
              'images_traitees': frame_idx, 'fps_source': fps,
              'duree_s': round(frame_idx / fps, 3) if fps > 0 else None,
              'date_analyse_utc': datetime.now(timezone.utc).isoformat(),
              'device': device,
              'confiance_minimale': conf,
              'tracker': 'bytetrack.yaml',
              'tracker_max_missing_frames': 30,
              'max_frames': max_frames,
              'objets_detectes': sum(detected_categories.values()),
              'categories_visuelles': dict(sorted(detected_categories.items())),
              'detections_yolo_brutes': (
                  raw_detections if detector == 'yolo' else None
              ),
              'detections_contenants_yolo_brutes': (
                  raw_container_detections if detector == 'yolo' else None
              ),
              'detections_rtmdet_brutes': (
                  raw_detections if detector == 'rtmdet_tiny' else None
              ),
              'detections_contenants_rtmdet_brutes': (
                  raw_container_detections if detector == 'rtmdet_tiny' else None
              ),
              'observations_suivies': tracked_detections,
              'identifiants_suivis_uniques': len(tracked_ids),
              'maximum_objets_suivis_simultanement': max_active_tracks,
              'observations_incertaines_sans_id': uncertain_observations,
              'confiance_moyenne': (
                  round(sum(detection_confidences) / len(detection_confidences), 4)
                  if detection_confidences else None
              ),
              'evenements_detectes': len(rows),
              'objets_reapparus_apres_expiration_id': counter.retired_id_observations,
              'diagnostics_tracking': track_diagnostics.report(
                  last_frame=max(0, frame_idx - 1)
              ),
              'calibration': {
                  'line_start': list(counter.line_start),
                  'line_end': list(counter.line_end),
                  'service_side': counter.service_side,
                  'hysteresis': counter.margin,
              },
              'limite': ('Le modèle COCO détecte les contenants, mais ne distingue pas '
                         'espresso / café au lait / thé ; un jeu de données spécialisé est nécessaire.')}
    logger.info(
        'analyse_terminee detecteur=%s frames=%d detections_brutes=%d contenants_bruts=%d '
        'contenants_suivis=%d suivis=%d ids=%d '
        'incertains=%d franchissements=%d ids_expires_reapparus=%d',
        detector, frame_idx, raw_detections, raw_container_detections,
        sum(detected_categories.values()), tracked_detections, len(tracked_ids),
        uncertain_observations, len(rows), counter.retired_id_observations,
    )
    write_json(folder/'rapport_video.json', report)
    return report
