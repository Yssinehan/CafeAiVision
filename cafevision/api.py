"""HTTP API and web interface for CaféVision photo and live inference."""
from __future__ import annotations

import logging
import os
import threading
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pydantic import BaseModel, Field as PydanticField

from .activity import activity_log_from_env
from .pos.routes import build_routers
from .pos.service import pos_service_from_env
from .photo import MAX_PHOTO_BYTES, decode_uploaded_photo, predict_photo
from .video import default_yolo_model_path

logger = logging.getLogger(__name__)
app = FastAPI(title='CaféVision API', docs_url=None, redoc_url=None, openapi_url=None)
activity = activity_log_from_env()
pos_service = pos_service_from_env(activity)
WEB_DIR = Path(__file__).with_name('web')
MAX_UPLOAD_BODY_BYTES = MAX_PHOTO_BYTES + 64 * 1024  # Multipart framing and form fields.
UPLOAD_TOO_LARGE = 'La photo dépasse la limite de 15 Mo.'


class LimitPhotoUpload:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http' or scope['path'] != '/api/detect' or scope['method'] != 'POST':
            await self.app(scope, receive, send)
            return

        length = Headers(scope=scope).get('content-length', '')
        if length.isdecimal() and int(length) > MAX_UPLOAD_BODY_BYTES:
            await JSONResponse({'detail': UPLOAD_TOO_LARGE}, status_code=413)(scope, receive, send)
            return

        received = 0

        async def receive_upload() -> Message:
            nonlocal received
            message = await receive()
            if message['type'] == 'http.request':
                received += len(message.get('body', b''))
                if received > MAX_UPLOAD_BODY_BYTES:
                    # Abort inside the parser so it closes any temporary upload files.
                    raise MultiPartException(UPLOAD_TOO_LARGE)
            return message

        async def send_upload_response(message: Message) -> None:
            if received > MAX_UPLOAD_BODY_BYTES and message['type'] == 'http.response.start':
                message['status'] = 413
            await send(message)

        await self.app(scope, receive_upload, send_upload_response)


SECURITY_HEADERS = [
    (b'x-content-type-options', b'nosniff'),
    (b'referrer-policy', b'no-referrer'),
    (b'x-frame-options', b'DENY'),
    (b'permissions-policy', b'camera=(self), microphone=(), geolocation=()'),
    (
        b'content-security-policy',
        b"default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
        b"style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; "
        b"base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
    ),
]


class SecurityHeaders:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message['type'] == 'http.response.start':
                existing = {name for name, _ in message.get('headers', [])}
                message['headers'] = list(message.get('headers', [])) + [
                    header for header in SECURITY_HEADERS if header[0] not in existing
                ]
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(LimitPhotoUpload)
app.add_middleware(SecurityHeaders)


@lru_cache(maxsize=1)
def _load_model(weights_path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights_path)


_model_ready = threading.Event()


def warm_up_model() -> None:
    """Load the model and run one inference per input size so the first real frame is fast.

    Importing ultralytics and the first forward pass take ~15 s on a laptop CPU; without
    this, the first live frame looks like a frozen camera.
    """
    weights = Path(default_yolo_model_path()).expanduser()
    if not weights.is_file():
        return
    try:
        model = _load_model(str(weights))
        blank = Image.new('RGB', (640, 360))
        for size in (512, 640):  # Live frames and photos use different input sizes.
            predict_photo(model, blank, confidence=0.5, image_size=size)
    except Exception:  # The first request will retry and report the real error.
        logger.exception('Préchauffage du modèle CaféVision impossible')
        return
    _model_ready.set()


WARMUP_ENABLED = os.environ.get('CAFEVISION_WARMUP', '').strip() == '1'
if WARMUP_ENABLED:
    threading.Thread(target=warm_up_model, name='cafevision-warmup', daemon=True).start()


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names[class_id])
    return str(names[class_id])


def _serialize_detections(result: Any) -> list[dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    coordinates = boxes.xyxy.cpu().tolist()
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    names = result.names
    return [
        {
            'class_name': _class_name(names, int(class_id)),
            'confidence': float(confidence),
            'box': [float(value) for value in box],
        }
        for box, class_id, confidence in zip(coordinates, class_ids, confidences)
    ]


def _encode_annotated_image(result: Any) -> str:
    rendered = result.plot()
    output = BytesIO()
    Image.fromarray(rendered[:, :, ::-1]).save(output, format='JPEG', quality=85)
    return b64encode(output.getvalue()).decode('ascii')


@app.get('/api/health')
def health() -> dict[str, bool | str]:
    weights = Path(default_yolo_model_path()).expanduser()
    return {
        'status': 'ok' if weights.is_file() else 'model_missing',
        'model_available': weights.is_file(),
        # Without warm-up the model loads on the first request: nothing to wait for.
        'model_ready': _model_ready.is_set() or not WARMUP_ENABLED,
    }


@app.post('/api/detect')
def detect_photo(
    photo: UploadFile = File(...),
    confidence: float = Form(default=0.25),
    annotate: bool = Form(default=True),
    live: bool = False,
) -> dict[str, Any]:
    data = photo.file.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(status_code=413, detail=UPLOAD_TOO_LARGE)

    try:
        image = decode_uploaded_photo(data)
        if not 0 < confidence <= 1:
            raise ValueError('Le seuil de confiance doit être compris entre 0 et 1.')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    weights = Path(default_yolo_model_path()).expanduser()
    if not weights.is_file():
        raise HTTPException(
            status_code=503,
            detail='Checkpoint YOLO introuvable. Vérifiez CAFEVISION_MODEL_PATH.',
        )

    started = perf_counter()
    result = predict_photo(
        _load_model(str(weights)),
        image,
        confidence=confidence,
        image_size=512 if live else 640,
    )
    inference_ms = (perf_counter() - started) * 1000
    _model_ready.set()
    detections = _serialize_detections(result)
    activity.record('live' if live else 'photo', inference_ms, detections)
    response = {
        'detections': detections,
        'image_width': image.width,
        'image_height': image.height,
        'inference_ms': round(inference_ms, 1),
    }
    if annotate:
        response['annotated_image'] = _encode_annotated_image(result)
    return response


@app.get('/api/stats')
def stats() -> dict[str, Any]:
    return activity.stats()


VISION_CLASSES = {'cup', 'bottle', 'glass', 'wine glass'}


class Observation(BaseModel):
    class_name: str = PydanticField(max_length=40)
    confidence: float = PydanticField(default=0.0, ge=0, le=1)
    track: str = PydanticField(default='', max_length=60)


class ObservationBatch(BaseModel):
    observations: list[Observation] = PydanticField(max_length=50)


@app.post('/api/observations')
def record_observations(body: ObservationBatch) -> dict[str, int]:
    """Unique containers confirmed by the live tracker, for the register reconciliation."""
    accepted = [o.model_dump() for o in body.observations if o.class_name in VISION_CLASSES]
    return {'accepted': activity.record_observations(accepted)}


_pos_api, _pos_hooks = build_routers(lambda: pos_service)
app.include_router(_pos_api)
app.include_router(_pos_hooks)


if WEB_DIR.is_dir():
    app.mount('/', StaticFiles(directory=WEB_DIR, html=True), name='web')
