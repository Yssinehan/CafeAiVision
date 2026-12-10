"""Dashboard local, démonstrateur non connecté à une caméra de production."""
import csv
import io
import json
import math
import tempfile
from datetime import datetime
from pathlib import Path
import cv2
from PIL import Image
import pandas as pd
import streamlit as st

import streamlit.elements.image as streamlit_image
if not hasattr(streamlit_image, 'image_to_url'):
    from streamlit.elements.lib.image_utils import image_to_url
    from streamlit.elements.lib.layout_utils import LayoutConfig

    def _canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
        return image_to_url(
            image,
            LayoutConfig(width=width),
            clamp,
            channels,
            output_format,
            image_id,
        )

    setattr(streamlit_image, 'image_to_url', _canvas_image_to_url)

from streamlit_drawable_canvas import st_canvas

from cafevision.calibration import (
    load_calibration,
    normalized_line_from_canvas,
    save_calibration,
    validate_calibration,
)
from cafevision.annotation import (
    load_video_annotations,
    save_video_annotations,
    serialize_video_annotations,
    video_artifact_key,
    video_artifact_paths,
)
from cafevision.evaluation import (
    evaluate_events,
    ground_truth_for_video,
    load_ground_truth_csv,
)
from cafevision.io_utils import read_csv, write_json
from cafevision.model_benchmark import (
    RFDETRNanoAdapter,
    RTMDET_DEFAULT_WEIGHTS,
    RTMDetTinyAdapter,
    YOLO26nAdapter,
    render_comparison_frame,
    run_benchmark,
)
from cafevision.photo import decode_uploaded_photo, predict_photo
from cafevision.video import (
    DEFAULT_DETECTOR,
    DETECTOR_CHOICES,
    default_yolo_model_path,
)

from dataset_studio_app import render_dataset_studio


def _read_video_frame(video_path: str, frame_index: int):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f'Lecture vidéo impossible : {video_path}')
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f'Lecture de l’image {frame_index} impossible')
    return frame, frame_count


@st.cache_resource(show_spinner=False)
def _load_photo_model(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def _photo_detection_page():
    st.header('Détection sur photo')
    st.caption(
        'Importez une image ou prenez une photo avec le téléphone. '
        'L’image est analysée en mémoire et n’est pas enregistrée par CaféVision.'
    )
    source = st.radio(
        'Source de l’image',
        ('Importer une photo', 'Prendre une photo'),
        horizontal=True,
        key='photo-source',
    )
    if source == 'Importer une photo':
        photo = st.file_uploader(
            'Choisir une image',
            type=['jpg', 'jpeg', 'png', 'webp'],
            key='photo-upload',
        )
    else:
        photo = st.camera_input('Prendre une photo', key='photo-camera')

    model_path = st.text_input(
        'Checkpoint YOLO local',
        value=default_yolo_model_path(),
        help='Chemin vers best.pt, par exemple models/beverage_v1/best.pt.',
    )
    confidence = st.slider(
        'Confiance minimale',
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        key='photo-confidence',
    )

    if photo is None:
        st.info('Choisissez une image ou prenez une photo pour commencer.')
        return

    try:
        image = decode_uploaded_photo(photo.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return

    st.image(image, caption='Photo sélectionnée', use_container_width=True)
    if not st.button('Analyser la photo', type='primary', key='analyze-photo'):
        return

    weights = Path(model_path).expanduser()
    if not weights.is_file():
        st.error(
            f'Modèle introuvable : {weights}. Placez best.pt dans le projet '
            'ou corrigez le chemin du checkpoint.'
        )
        return

    try:
        with st.spinner('Analyse de la photo…'):
            model = _load_photo_model(str(weights))
            result = predict_photo(model, image, confidence=confidence)
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f'Analyse impossible : {exc}')
        return

    annotated = result.plot()[:, :, ::-1]
    st.image(
        annotated,
        caption='Détections du modèle',
        channels='RGB',
        use_container_width=True,
    )
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        st.info('Aucun contenant détecté au seuil choisi.')
        return

    rows = [
        {
            'Objet': result.names[int(class_id)],
            'Confiance': f'{float(score):.0%}',
        }
        for class_id, score in zip(
            boxes.cls.int().tolist(),
            boxes.conf.tolist(),
        )
    ]
    st.metric('Contenants détectés', len(rows))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _calibration_page(*, analysis_page=False):
    st.header('Analyse vidéo' if analysis_page else 'Calibration de la ligne de service')
    st.caption(
        'Choisissez une vidéo, dessinez le segment sur une image, puis enregistrez et lancez son analyse.'
    )
    video_file = st.file_uploader(
        'Vidéo de référence', type=['mp4', 'avi', 'mov', 'mkv']
    )
    if video_file is None:
        st.info('Chaque vidéo possède sa propre calibration. Importez une vidéo pour la charger ou la créer.')
        return
    artifact_paths = video_artifact_paths(video_file.name)

    image = None
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=Path(video_file.name).suffix, delete=False) as temp:
            temp.write(video_file.getbuffer())
            temp_path = Path(temp.name)
        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError('Le fichier vidéo envoyé ne peut pas être ouvert')
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if frame_count <= 0:
            raise RuntimeError('La vidéo ne contient aucune image lisible')
        frame_index = st.slider('Image de référence', 0, frame_count - 1, frame_count // 2)
        frame, _ = _read_video_frame(str(temp_path), frame_index)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        canvas_width = min(width, 960)
        canvas_height = max(1, round(height * canvas_width / width))
        image = Image.fromarray(cv2.resize(rgb, (canvas_width, canvas_height)))
        st.caption(
            'Tracez le segment par cliquer-glisser. Le côté positif est à droite '
            'de la ligne orientée du premier vers le second point.'
        )
        canvas = st_canvas(
            fill_color='rgba(0, 0, 0, 0)',
            stroke_width=4,
            stroke_color='#ff3b30',
            background_image=image,
            update_streamlit=True,
            height=canvas_height,
            width=canvas_width,
            drawing_mode='line',
            key=f'calibration-{video_file.file_id}-{frame_index}',
        )
        objects = (canvas.json_data or {}).get('objects', [])
        lines = [obj for obj in objects if obj.get('type') == 'line']
        if not lines:
            st.warning('Dessinez une ligne pour définir les deux points.')
            return
        line_start, line_end = normalized_line_from_canvas(
            lines[-1], canvas_width=canvas_width, canvas_height=canvas_height
        )
        service_side = st.radio(
            'Côté de la zone de service',
            options=['positive', 'negative'],
            horizontal=True,
            help='Le côté opposé est considéré comme la zone de préparation.',
            key=f'calibration-service-side-{video_file.file_id}',
        )
        hysteresis = st.slider(
            'Hystérésis (distance normalisée)', 0.0, 0.05, 0.01, 0.001,
            key=f'calibration-hysteresis-{video_file.file_id}',
        )
        calibration = {
            'line_start': line_start,
            'line_end': line_end,
            'service_side': service_side,
            'hysteresis': hysteresis,
        }
        st.write(
            f"Segment normalisé : `{line_start}` → `{line_end}` ; "
            f"service côté `{service_side}`."
        )
        detector = st.selectbox(
            'Détecteur pour l’analyse',
            DETECTOR_CHOICES,
            format_func=lambda value: (
                'YOLO' if value == 'yolo' else 'RTMDet-Tiny'
            ),
            key=f'calibration-detector-{video_file.file_id}',
        )
        calibration['detector'] = detector
        rtmdet_weights = str(RTMDET_DEFAULT_WEIGHTS)
        if detector == 'rtmdet_tiny':
            rtmdet_weights = st.text_input(
                'Checkpoint RTMDet-Tiny',
                rtmdet_weights,
                key=f'calibration-rtmdet-weights-{video_file.file_id}',
            )
        if st.button('Enregistrer la calibration'):
            save_calibration(artifact_paths['calibration'], calibration)
            st.success(f"Calibration de {video_file.name} enregistrée dans {artifact_paths['calibration']}")
        if st.button('Enregistrer et analyser cette vidéo'):
            save_calibration(artifact_paths['calibration'], calibration)
            from cafevision.video import analyze_video
            result = analyze_video(
                str(temp_path),
                output=artifact_paths['evaluation'] / 'calibrated',
                source_name=video_file.name,
                line_start=line_start,
                line_end=line_end,
                service_side=service_side,
                hysteresis=hysteresis,
                detector=detector,
                rtmdet_weights=rtmdet_weights,
            )
            st.success(f"Analyse terminée : {result['evenements_detectes']} franchissement(s)")
            st.json(result)
            annotated = artifact_paths['evaluation'] / 'calibrated' / 'video_annotee.mp4'
            if annotated.is_file():
                st.video(annotated.read_bytes())
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _step_frame(frame_key, delta, frame_count):
    st.session_state[frame_key] = max(
        0, min(frame_count - 1, st.session_state.get(frame_key, 0) + delta)
    )


def _annotation_page():
    st.header('Annotation Ground Truth')
    st.caption(
        'Les annotations sont saisies manuellement, sans afficher ni préremplir '
        'les prédictions du modèle. La calibration sert seulement de référence '
        'pour le côté et le sens de service.'
    )
    video_file = st.file_uploader(
        'Vidéo à annoter', type=['mp4', 'avi', 'mov', 'mkv'],
        key='ground-truth-video',
    )
    if video_file is None:
        st.info('Importez une vidéo pour démarrer ou reprendre ses annotations.')
        return

    artifact_paths = video_artifact_paths(video_file.name)
    video_key = video_artifact_key(video_file.name)
    upload_key = f'{video_key}-{video_file.file_id}'
    session_key = f'ground-truth-annotations-{upload_key}'
    if session_key not in st.session_state:
        try:
            st.session_state[session_key] = load_video_annotations(
                artifact_paths['annotations'], video_file.name
            )
        except (OSError, ValueError, csv.Error) as exc:
            st.error(f"Annotations enregistrées invalides : {exc}")
            return
    annotations = st.session_state[session_key]

    st.caption(
        f"Fichier d'annotations : `{artifact_paths['annotations']}`. "
        'Le fichier est indépendant des événements détectés par le modèle.'
    )

    calibration_file = st.file_uploader(
        f'Calibration de {video_file.name} (JSON facultatif)',
        type=['json'],
        key=f'ground-truth-calibration-{upload_key}',
    )
    calibration = None
    if calibration_file is not None:
        try:
            calibration = validate_calibration(
                json.loads(calibration_file.getvalue().decode('utf-8-sig'))
            )
            st.caption('Calibration chargée pour cette vidéo uniquement.')
            if st.button(
                'Enregistrer la calibration pour cette vidéo',
                key=f'save-ground-truth-calibration-{upload_key}',
            ):
                save_calibration(artifact_paths['calibration'], calibration)
                st.success(f"Calibration enregistrée : {artifact_paths['calibration']}")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            st.error(f'Calibration invalide : {exc}')
    elif artifact_paths['calibration'].is_file():
        try:
            calibration = load_calibration(artifact_paths['calibration'])
            st.success(f"Calibration propre à cette vidéo chargée : {artifact_paths['calibration']}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            st.error(f'Calibration enregistrée invalide : {exc}')
    else:
        st.info(
            'Aucune calibration enregistrée pour cette vidéo. Vous pouvez annoter '
            'les passages sans calibration ; renseignez alors le sens manuellement.'
        )
    if calibration is not None:
        st.write({
            'ligne': f"{calibration['line_start']} → {calibration['line_end']}",
            'côté service': calibration['service_side'],
        })

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=Path(video_file.name).suffix, delete=False
        ) as temp:
            temp.write(video_file.getbuffer())
            temp_path = Path(temp.name)
        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f'Lecture vidéo impossible : {video_file.name}')
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        if frame_count <= 0 or fps <= 0:
            raise RuntimeError('La vidéo doit contenir des images et un FPS valides')

        frame_key = f'ground-truth-frame-{upload_key}'
        if frame_key not in st.session_state:
            st.session_state[frame_key] = 0
        st.select_slider(
            'Intervalle de navigation (frames)',
            options=[1, 5, 10, 30],
            value=5,
            key=f'ground-truth-frame-step-{upload_key}',
        )
        frame_step = st.session_state[f'ground-truth-frame-step-{upload_key}']
        previous, next_frame = st.columns(2)
        previous.button(
            'Image précédente',
            disabled=st.session_state[frame_key] <= 0,
            key=f'ground-truth-previous-{upload_key}',
            on_click=_step_frame,
            args=(frame_key, -frame_step, frame_count),
        )
        next_frame.button(
            'Image suivante',
            disabled=st.session_state[frame_key] >= frame_count - 1,
            key=f'ground-truth-next-{upload_key}',
            on_click=_step_frame,
            args=(frame_key, frame_step, frame_count),
        )
        frame_index = st.slider(
            'Position dans la vidéo (image)',
            min_value=0,
            max_value=frame_count - 1,
            key=frame_key,
        )
        timestamp_s = frame_index / fps
        frame, _ = _read_video_frame(str(temp_path), frame_index)
        if calibration is not None:
            height, width = frame.shape[:2]
            start = calibration['line_start']
            end = calibration['line_end']
            point_start = (round(start[0] * (width - 1)), round(start[1] * (height - 1)))
            point_end = (round(end[0] * (width - 1)), round(end[1] * (height - 1)))
            cv2.line(frame, point_start, point_end, (0, 0, 255), 3)
            dx = point_end[0] - point_start[0]
            dy = point_end[1] - point_start[1]
            line_length = math.hypot(dx, dy)
            if line_length > 0:
                side = 1 if calibration['service_side'] == 'positive' else -1
                midpoint = (
                    (point_start[0] + point_end[0]) // 2,
                    (point_start[1] + point_end[1]) // 2,
                )
                arrow_length = max(30, round(min(width, height) * 0.12))
                service_point = (
                    max(0, min(width - 1, round(midpoint[0] - side * dy / line_length * arrow_length))),
                    max(0, min(height - 1, round(midpoint[1] + side * dx / line_length * arrow_length))),
                )
                cv2.arrowedLine(
                    frame, midpoint, service_point, (0, 220, 0), 3, tipLength=0.25
                )
                cv2.putText(
                    frame, 'SERVICE', service_point,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2,
                )
        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption=f'{video_file.name} — image {frame_index}/{frame_count - 1} — {timestamp_s:.3f} s',
            use_container_width=True,
        )

        object_options = ['Non précisé', 'cup', 'bottle', 'wine glass']
        direction_options = ['positive', 'negative']
        object_type = st.selectbox(
            'Type d’objet (si identifiable)',
            object_options,
            key=f'ground-truth-add-type-{upload_key}',
        )
        direction = st.selectbox(
            'Sens du déplacement',
            direction_options,
            key=f'ground-truth-add-direction-{upload_key}',
        )
        counted = st.checkbox(
            'Franchissement comptable (service)',
            value=True,
            key=f'ground-truth-add-counted-{upload_key}',
        )
        if st.button(
            'Ajouter une annotation à cette image',
            type='primary',
            key=f'ground-truth-add-{upload_key}',
        ):
            new_row = {
                'video': Path(video_file.name).name,
                'timestamp': round(timestamp_s, 3),
                'object_type': '' if object_type == 'Non précisé' else object_type,
                'direction': direction,
                'counted': counted,
            }
            updated = sorted(
                [*annotations, new_row], key=lambda row: float(row['timestamp'])
            )
            save_video_annotations(
                artifact_paths['annotations'], video_file.name, updated
            )
            st.session_state[session_key] = updated
            st.success(f"Annotation enregistrée à {timestamp_s:.3f} s.")
            st.rerun()

        st.subheader(f'Annotations manuelles ({len(annotations)})')
        if annotations:
            st.dataframe(
                pd.DataFrame([
                    {
                        'index': index,
                        'timestamp': row['timestamp'],
                        'object_type': row['object_type'] or 'Non précisé',
                        'direction': row['direction'],
                        'counted': row['counted'],
                    }
                    for index, row in enumerate(annotations)
                ]),
                use_container_width=True,
                hide_index=True,
            )
            selection_options = {
                f"{index} — {float(row['timestamp']):.3f} s — "
                f"{row['object_type'] or 'Non précisé'} — "
                f"{'comptable' if row['counted'] else 'non comptable'}": index
                for index, row in enumerate(annotations)
            }
            selection = st.selectbox(
                'Annotation à modifier ou supprimer',
                ['Aucune', *selection_options],
                key=f'ground-truth-selection-{upload_key}',
            )
            if selection != 'Aucune':
                selected_index = selection_options[selection]
                selected = annotations[selected_index]
                with st.form(f'ground-truth-edit-{upload_key}-{selected_index}'):
                    edit_time = st.number_input(
                        'Horodatage (secondes)',
                        min_value=0.0,
                        max_value=max(0.0, (frame_count - 1) / fps),
                        value=float(selected['timestamp']),
                        step=1 / fps,
                        format='%.3f',
                    )
                    edit_type_value = (
                        selected['object_type']
                        if selected['object_type'] in object_options else 'Non précisé'
                    )
                    edit_type = st.selectbox(
                        'Type d’objet',
                        object_options,
                        index=object_options.index(edit_type_value),
                    )
                    edit_direction_value = (
                        selected['direction']
                        if selected['direction'] in direction_options else 'positive'
                    )
                    edit_direction = st.selectbox(
                        'Sens',
                        direction_options,
                        index=direction_options.index(edit_direction_value),
                    )
                    edit_counted = st.checkbox(
                        'Franchissement comptable (service)',
                        value=bool(selected['counted']),
                    )
                    save_edit, delete_edit = st.columns(2)
                    save_clicked = save_edit.form_submit_button('Enregistrer les modifications')
                    delete_clicked = delete_edit.form_submit_button('Supprimer cette annotation')
                if save_clicked:
                    updated_row = {
                        'video': Path(video_file.name).name,
                        'timestamp': round(float(edit_time), 3),
                        'object_type': '' if edit_type == 'Non précisé' else edit_type,
                        'direction': edit_direction,
                        'counted': edit_counted,
                    }
                    updated = annotations.copy()
                    updated[selected_index] = updated_row
                    updated.sort(key=lambda row: float(row['timestamp']))
                    save_video_annotations(
                        artifact_paths['annotations'], video_file.name, updated
                    )
                    st.session_state[session_key] = updated
                    st.rerun()
                if delete_clicked:
                    updated = annotations.copy()
                    updated.pop(selected_index)
                    save_video_annotations(
                        artifact_paths['annotations'], video_file.name, updated
                    )
                    st.session_state[session_key] = updated
                    st.rerun()
        else:
            st.info('Aucune annotation enregistrée pour cette vidéo.')

        csv_contents = serialize_annotations_for_download(video_file.name, annotations)
        st.download_button(
            'Exporter le CSV Ground Truth',
            data=csv_contents,
            file_name=f'{video_key}_ground_truth.csv',
            mime='text/csv',
            key=f'ground-truth-download-{upload_key}',
        )
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f'Impossible de lire la vidéo ou les annotations : {exc}')
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def serialize_annotations_for_download(video_name, annotations):
    return serialize_video_annotations(video_name, annotations)


def _evaluation_errors_csv(report):
    output = io.StringIO(newline='')
    fields = ('error_type', 'event_id', 'timestamp_s', 'track_id',
              'object_type', 'absolute_time_error_s')
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    evaluation = report['evaluation']
    for item in evaluation['false_positives']:
        event = item['event']
        writer.writerow({
            'error_type': 'false_positive',
            'event_id': event.get('event_id', ''),
            'timestamp_s': event.get('timestamp_s', ''),
            'track_id': event.get('track_id', ''),
            'object_type': event.get('object_type', ''),
        })
    for item in evaluation['false_negatives']:
        event = item['event']
        writer.writerow({
            'error_type': 'false_negative',
            'event_id': event.get('event_id', ''),
            'timestamp_s': event.get('timestamp', ''),
            'object_type': event.get('object_type', ''),
        })
    return output.getvalue()


def _evaluation_page():
    st.header('Évaluation du comptage')
    st.caption(
        'Comparez les événements détectés aux annotations manuelles. '
        'Les objets visuels ne sont pas une identification certaine du contenu des boissons.'
    )
    video_file = st.file_uploader(
        'Vidéo à analyser', type=['mp4', 'avi', 'mov', 'mkv'], key='evaluation-video'
    )
    artifact_paths = (
        video_artifact_paths(video_file.name) if video_file is not None else None
    )
    upload_key = (
        f"{video_artifact_key(video_file.name)}-{video_file.file_id}"
        if video_file is not None else None
    )
    calibration = None
    if video_file is not None:
        calibration_file = st.file_uploader(
            f'Calibration JSON pour {video_file.name} (facultatif)',
            type=['json'],
            key=f'evaluation-calibration-{upload_key}',
        )
        if calibration_file is not None:
            try:
                calibration = validate_calibration(
                    json.loads(calibration_file.getvalue().decode('utf-8-sig'))
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                st.error(f'Calibration invalide : {exc}')
        elif artifact_paths['calibration'].is_file():
            try:
                calibration = load_calibration(artifact_paths['calibration'])
                st.success(
                    f"Calibration propre à cette vidéo : {artifact_paths['calibration']}"
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                st.warning(f'Calibration non chargée : {exc}')
        else:
            st.warning(
                f"Aucune calibration enregistrée pour {video_file.name}. "
                'Créez-la dans la page Calibration ou importez son JSON.'
            )

    configured_detector = (
        calibration.get('detector', DEFAULT_DETECTOR)
        if calibration is not None else DEFAULT_DETECTOR
    )
    detector = st.selectbox(
        'Détecteur',
        DETECTOR_CHOICES,
        index=DETECTOR_CHOICES.index(configured_detector),
        format_func=lambda value: 'YOLO' if value == 'yolo' else 'RTMDet-Tiny',
        key=f'evaluation-detector-{upload_key or "no-video"}',
    )
    rtmdet_weights = str(RTMDET_DEFAULT_WEIGHTS)
    if detector == 'rtmdet_tiny':
        rtmdet_weights = st.text_input(
            'Checkpoint RTMDet-Tiny',
            rtmdet_weights,
            key=f'evaluation-rtmdet-weights-{upload_key or "no-video"}',
        )

    ground_truth_file = st.file_uploader(
        'Annotations manuelles CSV (facultatif)',
        type=['csv'],
        key=f'evaluation-ground-truth-{upload_key or "no-video"}',
    )
    st.download_button(
        'Télécharger le modèle CSV ground truth',
        data='video,timestamp,object_type,direction,counted\r\n',
        file_name='ground_truth_template.csv',
        mime='text/csv',
    )
    tolerance_s = st.number_input(
        'Tolérance temporelle (secondes)',
        min_value=0.0,
        max_value=60.0,
        value=1.0,
        step=0.1,
        key='evaluation-tolerance',
    )

    ground_truth = None
    ground_truth_error = None
    if ground_truth_file is not None:
        try:
            rows = load_ground_truth_csv(
                io.StringIO(ground_truth_file.getvalue().decode('utf-8-sig'))
            )
            selected_rows = (
                ground_truth_for_video(rows, video_file.name)
                if video_file is not None else []
            )
            ground_truth = selected_rows or None
            if video_file is not None and ground_truth is None:
                st.warning(
                    f"Aucune ligne d'annotation ne correspond à {video_file.name}; "
                    'les métriques resteront indisponibles.'
                )
        except (UnicodeDecodeError, ValueError, csv.Error) as exc:
            ground_truth_error = str(exc)
            st.error(f'CSV ground truth invalide : {exc}')
    elif artifact_paths is not None and artifact_paths['annotations'].is_file():
        try:
            selected_rows = load_video_annotations(
                artifact_paths['annotations'], video_file.name
            )
            ground_truth = selected_rows or None
            st.info(
                f"{len(selected_rows)} annotation(s) manuelle(s) chargée(s) depuis "
                f"{artifact_paths['annotations']}."
            )
        except (OSError, ValueError, csv.Error) as exc:
            ground_truth_error = str(exc)
            st.error(f"Annotations enregistrées invalides : {exc}")

    if st.button(
        'Analyser et évaluer',
        type='primary',
        disabled=video_file is None or calibration is None,
        key='run-count-evaluation',
    ):
        if ground_truth_error:
            st.error('Corrigez le CSV avant de lancer une évaluation.')
        else:
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=Path(video_file.name).suffix, delete=False
                ) as temp:
                    temp.write(video_file.getbuffer())
                    temp_path = Path(temp.name)
                output_path = artifact_paths['evaluation']
                with st.spinner('Analyse CPU en cours...'):
                    from cafevision.video import analyze_video
                    video_report = analyze_video(
                        str(temp_path),
                        output=str(output_path),
                        source_name=video_file.name,
                        device='cpu',
                        line_start=tuple(calibration['line_start']),
                        line_end=tuple(calibration['line_end']),
                        service_side=calibration['service_side'],
                        hysteresis=calibration['hysteresis'],
                        detector=detector,
                        rtmdet_weights=rtmdet_weights,
                    )
                detected_events = read_csv(output_path / 'events.csv')
                evaluation = evaluate_events(
                    detected_events,
                    ground_truth,
                    tolerance_s=tolerance_s,
                )
                report = {
                    'video': video_file.name,
                    'analysis': video_report,
                    'evaluation': evaluation,
                }
                report_path = output_path / 'rapport_evaluation.json'
                write_json(report_path, report)
                report_session_key = f'count-evaluation-report-{upload_key}'
                st.session_state[report_session_key] = report
                st.session_state[f'{report_session_key}-path'] = str(report_path)
                st.session_state[f'{report_session_key}-video-path'] = str(
                    output_path / 'video_annotee.mp4'
                )
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
                st.error(f'Analyse/évaluation échouée : {exc}')
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    report_session_key = f'count-evaluation-report-{upload_key}' if upload_key else None
    report = (
        st.session_state.get(report_session_key)
        if report_session_key is not None else None
    )
    report_path = (
        Path(st.session_state.get(f'{report_session_key}-path', ''))
        if report_session_key is not None else Path()
    )
    if report is None and artifact_paths is not None:
        report_path = artifact_paths['evaluation'] / 'rapport_evaluation.json'
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f'Rapport enregistré illisible : {exc}')
    if report is None:
        _render_comparison_report()
        return
    st.subheader(f"Résultats — {report['video']}")
    diagnostics = report['analysis']['diagnostics_tracking']
    st.subheader('Trajectoires ByteTrack')
    st.dataframe(pd.DataFrame(diagnostics['tracks']),
                 use_container_width=True, hide_index=True)
    if diagnostics['suspected_id_switches']:
        st.warning(
            f"{diagnostics['suspected_id_switch_count']} changement(s) d'ID "
            'suspect(s), à vérifier manuellement.'
        )
        st.dataframe(pd.DataFrame(diagnostics['suspected_id_switches']),
                     use_container_width=True, hide_index=True)
    evaluation = report['evaluation']
    metrics = evaluation['metrics']
    if evaluation['status'] != 'calcule':
        st.info(evaluation['message'])
    else:
        st.caption(
            f"Référence : {evaluation['ground_truth_events']} événements comptés ; "
            f"{evaluation['ground_truth_non_counted_events']} événements annotés non comptables."
        )
        labels = (
            ('TP', 'true_positives'),
            ('FP', 'false_positives'),
            ('FN', 'false_negatives'),
            ('Précision', 'precision'),
            ('Rappel', 'recall'),
            ('F1', 'f1_score'),
        )
        cols = st.columns(len(labels))
        for col, (label, key) in zip(cols, labels):
            value = metrics[key]
            col.metric(label, f'{value:.3f}' if isinstance(value, float) else
                       ('—' if value is None else value))
        st.write({
            'Erreur absolue de comptage': metrics['absolute_count_error'],
            'Doublons': metrics['duplicates'],
            'Écart temporel moyen (s)': metrics['mean_absolute_time_error_s'],
            'Tolérance (s)': evaluation['tolerance_s'],
        })

    st.subheader('Erreurs de correspondance')
    st.write('Faux positifs')
    st.dataframe(pd.DataFrame([
        item['event'] for item in evaluation['false_positives']
    ]), use_container_width=True, hide_index=True)
    st.write('Faux négatifs')
    st.dataframe(pd.DataFrame([
        item['event'] for item in evaluation['false_negatives']
    ]), use_container_width=True, hide_index=True)
    if evaluation['matches']:
        st.write('Événements associés (un-à-un)')
        st.dataframe(pd.DataFrame(evaluation['matches']),
                     use_container_width=True, hide_index=True)
    try:
        report_json = report_path.read_text(encoding='utf-8')
    except OSError as exc:
        st.error(f'Impossible de lire le rapport pour l’export : {exc}')
        report_json = json.dumps(report, ensure_ascii=False, indent=2)
    st.download_button(
        'Exporter le rapport JSON',
        data=report_json,
        file_name='rapport_evaluation.json',
        mime='application/json',
    )
    st.download_button(
        'Exporter les erreurs CSV',
        data=_evaluation_errors_csv(report),
        file_name='erreurs_evaluation.csv',
        mime='text/csv',
    )
    annotated_video = (
        Path(st.session_state.get(f'{report_session_key}-video-path', ''))
        if report_session_key is not None else Path()
    )
    if not annotated_video.is_file() and artifact_paths is not None:
        annotated_video = artifact_paths['evaluation'] / 'video_annotee.mp4'
    if annotated_video.is_file():
        st.subheader('Vidéo annotée')
        st.video(annotated_video.read_bytes())
    _render_comparison_report()


def _render_comparison_report():
    st.subheader('Comparatif par vidéo')
    video_names = {
        path.name for path in Path('video').glob('*')
        if path.is_file() and path.suffix.casefold() in {'.mp4', '.avi', '.mov', '.mkv'}
    }
    annotations_root = Path('annotations')
    if annotations_root.is_dir():
        for csv_path in annotations_root.glob('*/ground_truth.csv'):
            try:
                rows = load_ground_truth_csv(csv_path)
            except (OSError, ValueError, csv.Error) as exc:
                st.warning(f'CSV illisible ({csv_path}) : {exc}')
                continue
            video_names.update(row['video'].replace('\\', '/').rsplit('/', 1)[-1]
                               for row in rows)

    comparison_rows = []
    for video_name in sorted(video_names, key=str.casefold):
        paths = video_artifact_paths(video_name)
        manual_total = 0
        manual_counted = 0
        if paths['annotations'].is_file():
            try:
                manual_rows = load_video_annotations(paths['annotations'], video_name)
                manual_total = len(manual_rows)
                manual_counted = sum(bool(row['counted']) for row in manual_rows)
            except (OSError, ValueError, csv.Error) as exc:
                st.warning(f"Annotations illisibles pour {video_name} : {exc}")
        report_path = paths['evaluation'] / 'rapport_evaluation.json'
        evaluation = None
        tracked_issues = None
        detected_count = None
        if report_path.is_file():
            try:
                stored_report = json.loads(report_path.read_text(encoding='utf-8'))
                evaluation = stored_report['evaluation']
                detected_count = evaluation.get('detected_events')
                diagnostics = stored_report.get('analysis', {}).get(
                    'diagnostics_tracking', {}
                )
                tracked_issues = diagnostics.get('suspected_id_switch_count')
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                st.warning(f'Rapport illisible pour {video_name} : {exc}')
        metrics = evaluation.get('metrics', {}) if evaluation else {}
        comparison_rows.append({
            'Vidéo': video_name,
            'Annotations comptables': manual_counted,
            'Annotations non comptables': manual_total - manual_counted,
            'Passages détectés': detected_count,
            'TP': metrics.get('true_positives'),
            'FP': metrics.get('false_positives'),
            'FN': metrics.get('false_negatives'),
            'Précision': metrics.get('precision'),
            'Rappel': metrics.get('recall'),
            'F1': metrics.get('f1_score'),
            'Changements ID suspects': tracked_issues,
            'Évaluation': evaluation.get('status') if evaluation else 'non exécutée',
        })

    if not comparison_rows:
        st.info('Aucune vidéo ou annotation enregistrée à comparer.')
        return
    st.caption(
        'Les métriques ne sont calculées que pour les vidéos disposant '
        'd’annotations manuelles Ground Truth.'
    )
    st.dataframe(
        pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True
    )
    comparison_report = {
        'note': 'Les métriques sont calculées uniquement à partir des annotations manuelles disponibles.',
        'videos': comparison_rows,
    }
    try:
        report_path = Path('outputs/evaluation/rapport_comparatif.json')
        write_json(report_path, comparison_report)
        st.download_button(
            'Exporter le rapport comparatif JSON',
            data=json.dumps(comparison_report, ensure_ascii=False, indent=2),
            file_name='rapport_comparatif.json',
            mime='application/json',
            key='download-video-comparison-report',
        )
    except OSError as exc:
        st.error(f'Impossible d’enregistrer le rapport comparatif : {exc}')


def _model_benchmark_page():
    st.header('MODEL BENCHMARK')
    st.caption(
        'Les modèles sont comparés sur exactement les mêmes frames. '
        'Le nombre de détections ne représente pas une mesure de précision.'
    )
    video_root = Path('video')
    videos = sorted(
        (
            path for path in video_root.glob('*')
            if path.is_file()
            and path.suffix.casefold() in {'.mp4', '.avi', '.mov', '.mkv'}
        ),
        key=lambda path: path.name.casefold(),
    )
    if not videos:
        st.info('Aucune vidéo locale trouvée dans le dossier video/.')
        return

    video_path = st.selectbox('Vidéo (sélection explicite)', videos, format_func=lambda p: p.name)
    if video_path is None:
        return
    try:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f'Lecture vidéo impossible: {video_path}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        duration_s = (
            float(capture.get(cv2.CAP_PROP_FRAME_COUNT)) / fps
            if fps > 0 else 0
        )
        capture.release()
        if duration_s <= 0:
            raise RuntimeError('Durée vidéo invalide.')
    except (OSError, RuntimeError) as exc:
        st.error(f'Métadonnées vidéo indisponibles: {exc}')
        return

    st.warning(
        'Confirmez que la scène montre une zone de service exploitable. '
        'Aucune vidéo n’est automatiquement qualifiée.'
    )
    relevant_scene = st.checkbox(
        'Je confirme que cette séquence montre une scène pertinente de comptoir.',
        value=False,
        key='benchmark-relevant-scene',
    )
    start_s, end_s = st.slider(
        'Intervalle temporel (s)',
        min_value=0.0,
        max_value=float(duration_s),
        value=(0.0, float(duration_s)),
        key=f'benchmark-interval-{video_path.name}',
    )
    sampling_col1, sampling_col2, sampling_col3 = st.columns(3)
    every_n = sampling_col1.number_input(
        'Pas d’échantillonnage (frames)',
        min_value=1,
        max_value=1000,
        value=1,
        step=1,
    )
    max_frames = sampling_col2.number_input(
        'Maximum de frames',
        min_value=1,
        max_value=500,
        value=30,
        step=1,
    )
    warmups = sampling_col3.number_input(
        'Frames de warm-up',
        min_value=0,
        max_value=20,
        value=2,
        step=1,
    )
    models = st.multiselect(
        'Modèles à comparer',
        ['YOLO26n', 'RTMDet-Tiny', 'RF-DETR Nano'],
        default=['YOLO26n', 'RTMDet-Tiny'],
    )
    if not models:
        st.info('Choisissez au moins un modèle.')
        return

    st.subheader('Seuils de confiance indépendants')
    threshold_cols = st.columns(len(models))
    thresholds = {}
    for column, model_name in zip(threshold_cols, models):
        thresholds[model_name] = column.slider(
            model_name,
            min_value=0.05,
            max_value=0.95,
            value=0.30,
            step=0.05,
            key=f'benchmark-threshold-{model_name}',
        )

    weights = st.text_input('Poids YOLO26n', 'yolo26n.pt')
    allow_download = st.checkbox(
        'Autoriser Ultralytics à télécharger les poids YOLO manquants',
        value=False,
    )
    rtmdet_weights = st.text_input(
        'Checkpoint RTMDet-Tiny', str(RTMDET_DEFAULT_WEIGHTS)
    )
    use_roi = st.checkbox('Limiter à une zone d’intérêt')
    roi = None
    if use_roi:
        roi_cols = st.columns(4)
        left = roi_cols[0].number_input('ROI x gauche', 0.0, 0.99, 0.0, .01)
        top = roi_cols[1].number_input('ROI y haut', 0.0, 0.99, 0.0, .01)
        right = roi_cols[2].number_input('ROI x droite', .01, 1.0, 1.0, .01)
        bottom = roi_cols[3].number_input('ROI y bas', .01, 1.0, 1.0, .01)
        roi = (left, top, right, bottom)

    artifact_paths = video_artifact_paths(video_path.name)
    calibration = None
    if artifact_paths['calibration'].is_file():
        try:
            calibration = load_calibration(artifact_paths['calibration'])
            st.success('Calibration spécifique à cette vidéo chargée.')
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            st.error(f'Calibration invalide: {exc}')
    else:
        st.info('Pas de calibration: le benchmark de comptage sera indisponible.')

    verify_interval = st.checkbox(
        'Je certifie avoir vérifié manuellement chaque passage (y compris les périodes sans passage) '
        'dans tout l’intervalle choisi.',
        value=False,
        disabled=not artifact_paths['annotations'].is_file(),
    )
    ground_truth_events = None
    annotated_intervals = None
    if verify_interval and artifact_paths['annotations'].is_file():
        try:
            ground_truth_events = load_video_annotations(
                artifact_paths['annotations'], video_path.name
            )
            annotated_intervals = [(float(start_s), float(end_s))]
            st.caption(
                f'{len(ground_truth_events)} annotation(s) chargée(s). '
                'Seuls les événements dans l’intervalle certifié sont évalués.'
            )
        except (OSError, ValueError, csv.Error) as exc:
            st.error(f'Ground Truth invalide: {exc}')
            verify_interval = False

    st.caption(
        'Le lancement est borné par le maximum de frames et utilise le CPU. '
        'Les poids RTMDet doivent être présents localement; les téléchargements YOLO '
        'restent soumis à la case de consentement.'
    )
    if st.button(
        'Lancer le benchmark',
        type='primary',
        disabled=not relevant_scene or not models,
        key='start-model-benchmark',
    ):
        adapters = {}
        for model_name in models:
            try:
                if model_name == 'YOLO26n':
                    adapters[model_name] = YOLO26nAdapter(
                        weights=weights,
                        device='cpu',
                        allow_download=allow_download,
                    )
                elif model_name == 'RTMDet-Tiny':
                    adapters[model_name] = RTMDetTinyAdapter(
                        weights=rtmdet_weights,
                        device='cpu',
                    )
                else:
                    adapters[model_name] = RFDETRNanoAdapter(device='cpu')
            except Exception as exc:
                error_message = f'{type(exc).__name__}: {exc}'

                class UnavailableAdapter:
                    initialization_s = None
                    error = error_message

                    def predict(self, frame, *, threshold):
                        raise RuntimeError(self.error)

                adapters[model_name] = UnavailableAdapter()
        run_id = datetime.now().strftime('%Y%m%dT%H%M%S')
        output_dir = (
            Path('outputs') / 'model_benchmark' / video_path.stem / run_id
        )
        progress_bar = st.progress(0.0)
        progress_label = st.empty()
        model_positions = {name: index for index, name in enumerate(models)}

        def update_benchmark_progress(model_name, frame_number, total_frames):
            overall = (
                model_positions[model_name] + frame_number / total_frames
            ) / len(models)
            progress_bar.progress(min(1.0, overall))
            progress_label.caption(
                f'{model_name}: frame échantillonnée {frame_number}/{total_frames}'
            )

        try:
            with st.spinner('Benchmark en cours sur les frames sélectionnées...'):
                result = run_benchmark(
                    video_path,
                    adapters=adapters,
                    thresholds=thresholds,
                    start_s=float(start_s),
                    end_s=float(end_s),
                    every_n_frames=int(every_n),
                    max_frames=int(max_frames),
                    warmup_frames=int(warmups),
                    roi=roi,
                    calibration=calibration,
                    ground_truth_events=(
                        ground_truth_events if verify_interval else None
                    ),
                    annotated_intervals=(
                        annotated_intervals if verify_interval else None
                    ),
                    progress_callback=update_benchmark_progress,
                    output_dir=output_dir,
                )
            st.session_state['model-benchmark-report'] = result
            st.session_state['model-benchmark-video'] = str(video_path)
            st.session_state['model-benchmark-frames'] = [
                (index, index / result['video']['fps'])
                for index in result['video']['frame_indices']
            ]
            st.session_state['model-benchmark-output'] = str(output_dir)
            progress_bar.progress(1.0)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f'Benchmark échoué: {exc}')

    report = st.session_state.get('model-benchmark-report')
    if not report or st.session_state.get('model-benchmark-video') != str(video_path):
        st.info('Les métriques de détection nécessitent des annotations de bounding boxes; actuellement N/A.')
        return
    if report['status'] != 'complete':
        st.warning('Résultats partiels: un ou plusieurs modèles n’ont pas abouti.')

    table_rows = []
    for model_name, model in report['models'].items():
        table_rows.append({
            'Métrique': model_name,
            'État': model['status'],
            'Seuil': model.get('threshold'),
            'Frames': model.get('frame_count'),
            'Tasses': model.get('detections_by_class', {}).get('cup'),
            'Bouteilles': model.get('detections_by_class', {}).get('bottle'),
            'Verres': model.get('detections_by_class', {}).get('wine glass'),
            'Latence moyenne (ms)': model.get('latency_ms_mean'),
            'Latence médiane (ms)': model.get('latency_ms_median'),
            'P95 (ms)': model.get('latency_ms_p95'),
            'FPS': model.get('fps'),
            'Pic RSS (bytes)': model.get('peak_rss_bytes'),
            'Observations ByteTrack': model.get(
                'tracking_metrics', {}
            ).get('tracked_observations'),
            'IDs suivis': model.get(
                'tracking_metrics', {}
            ).get('unique_track_ids'),
            'Franchissements': model.get('counting_event_count'),
            'F1 comptage': (
                model.get('counting_evaluation', {}).get('metrics', {}).get('f1_score')
            ),
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    for model_name, model in report['models'].items():
        if model.get('error'):
            st.error(f"{model_name}: {model['error']}")
        if model.get('counting_error'):
            st.warning(f"{model_name} ByteTrack: {model['counting_error']}")
    st.caption(
        'GT détection: indisponible sans annotations de bounding boxes. '
        'Les confiances des modèles ne sont pas directement comparables.'
    )
    if table_rows:
        chart_data = pd.DataFrame([
            {
                'Modèle': row['Métrique'],
                'Latence moyenne (ms)': row['Latence moyenne (ms)'],
            }
            for row in table_rows
            if row['Latence moyenne (ms)'] is not None
        ])
        if not chart_data.empty:
            st.subheader('Latence d’inférence après warm-up')
            st.bar_chart(chart_data, x='Modèle', y='Latence moyenne (ms)')
        class_rows = []
        for model_name, model in report['models'].items():
            for class_name, count in model.get('detections_by_class', {}).items():
                class_rows.append({
                    'Modèle': model_name,
                    'Classe': class_name,
                    'Détections': count,
                })
        if class_rows:
            st.subheader('Détections descriptives par classe')
            st.bar_chart(
                pd.DataFrame(class_rows),
                x='Classe',
                y='Détections',
                color='Modèle',
            )

    frames = st.session_state.get('model-benchmark-frames', [])
    if frames:
        selected = st.selectbox(
            'Frame comparative',
            frames,
            format_func=lambda item: f'Frame {item[0]} — {item[1]:.2f}s',
        )
        if selected:
            frame, _ = _read_video_frame(str(video_path), int(selected[0]))
            per_model = {}
            for model_name, model in report['models'].items():
                match = next(
                    (
                        item for item in model.get('per_frame', [])
                        if item['frame_index'] == selected[0]
                    ),
                    None,
                )
                if match is not None:
                    per_model[model_name] = match['detections']
            if per_model:
                comparison = render_comparison_frame(frame, per_model)
                st.image(
                    cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB),
                    caption='Même frame source; chaque modèle conserve son mapping de classe.',
                    use_container_width=True,
                )

    output_dir = Path(st.session_state.get('model-benchmark-output', 'outputs/model_benchmark'))
    for filename, label, mime in (
        ('report.json', 'Télécharger JSON', 'application/json'),
        ('report.csv', 'Télécharger CSV', 'text/csv'),
        ('report.md', 'Télécharger Markdown', 'text/markdown'),
    ):
        report_file = output_dir / filename
        if report_file.is_file():
            st.download_button(
                label,
                data=report_file.read_bytes(),
                file_name=report_file.name,
                mime=mime,
                key=f'model-benchmark-{filename}',
            )


st.set_page_config(page_title='CaféVision • PoC', page_icon='☕', layout='wide')
st.title('CaféVision • Tableau de bord du PoC')
st.caption('Prototype exploratoire — les écarts doivent être vérifiés par un humain.')
page = st.sidebar.radio(
    'Navigation',
    [
        'Dashboard',
        'Détection photo',
        'Calibration',
        'Analyse vidéo',
        'Annotation Ground Truth',
        'Évaluation',
        'Model Benchmark',
        'DATASET STUDIO',
    ]
)
if page == 'Détection photo':
    _photo_detection_page()
    st.stop()
if page in {'Calibration', 'Analyse vidéo'}:
    _calibration_page(analysis_page=page == 'Analyse vidéo')
    st.stop()
if page == 'Annotation Ground Truth':
    _annotation_page()
    st.stop()
if page == 'Évaluation':
    _evaluation_page()
    st.stop()
if page == 'Model Benchmark':
    _model_benchmark_page()
    st.stop()
if page == 'DATASET STUDIO':
    render_dataset_studio()
    st.stop()
base = Path(st.sidebar.text_input('Dossier des résultats', 'outputs/demo'))
if not (base/'rapport.json').exists():
    st.warning('Aucun rapprochement trouvé. Exécute : python -m cafevision demo')
    st.stop()
with (base/'rapport.json').open(encoding='utf-8') as f:
    report = json.load(f)
if 'simulation' in report.get('mode', '').lower():
    st.warning('MODE SIMULÉ : les données ne proviennent pas de caméras ou de ventes réelles.')
cols = st.columns(4)
for col, key, label in zip(cols,
                           ['boissons_observees', 'unites_pos', 'rapprochees', 'ecarts_a_verifier'],
                           ['Observations', 'Unités caisse', 'Rapprochées', 'À vérifier']):
    col.metric(label, report.get(key, 0))
st.info(report.get('avertissement', 'Résultats de démonstration.'))
for file, label in [('events.csv', 'Événements vidéo'),
                    ('pos.csv', 'Commandes de caisse'),
                    ('rapprochement.csv', 'Rapprochement à vérifier')]:
    path = base/file
    if path.exists():
        st.subheader(label)
        df = pd.read_csv(path, encoding='utf-8-sig')
        st.dataframe(df, use_container_width=True, hide_index=True)
        if file == 'events.csv' and not df.empty:
            st.bar_chart(df.groupby('beverage_type').size().rename('Nombre'))
