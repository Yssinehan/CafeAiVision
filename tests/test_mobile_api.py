from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from cafevision import api


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def int(self):
        return self

    def tolist(self):
        return self.value


class FakeBoxes:
    xyxy = FakeTensor([[1, 2, 20, 18]])
    cls = FakeTensor([0])
    conf = FakeTensor([0.91])

    def __len__(self):
        return 1


class FakeResult:
    boxes = FakeBoxes()
    names = {0: 'cup'}

    def plot(self):
        return np.zeros((24, 32, 3), dtype=np.uint8)


class FakeModel:
    names = {0: 'cup'}

    def predict(self, **kwargs):
        assert kwargs['conf'] == 0.4
        return [FakeResult()]


def image_bytes() -> bytes:
    output = BytesIO()
    Image.new('RGB', (32, 24), color=(30, 80, 120)).save(output, format='JPEG')
    return output.getvalue()


def test_mobile_detection_endpoint_returns_predictions_and_preview(monkeypatch, tmp_path):
    weights = tmp_path / 'best.pt'
    weights.touch()
    monkeypatch.setattr(api, 'default_yolo_model_path', lambda: str(weights))
    monkeypatch.setattr(api, '_load_model', lambda _: FakeModel())

    response = TestClient(api.app).post(
        '/api/detect',
        files={'photo': ('test.jpg', image_bytes(), 'image/jpeg')},
        data={'confidence': '0.4'},
    )

    assert response.status_code == 200
    result = response.json()
    assert result['detections'] == [
        {'class_name': 'cup', 'confidence': 0.91, 'box': [1, 2, 20, 18]}
    ]
    assert result['image_width'] == 32
    assert result['image_height'] == 24
    assert b64decode(result['annotated_image']).startswith(b'\xff\xd8')


def test_mobile_detection_endpoint_can_skip_preview_rendering(monkeypatch, tmp_path):
    weights = tmp_path / 'best.pt'
    weights.touch()
    monkeypatch.setattr(api, 'default_yolo_model_path', lambda: str(weights))
    model = FakeModel()
    model.predict = Mock(wraps=model.predict)
    monkeypatch.setattr(api, '_load_model', lambda _: model)
    render = Mock(wraps=api._encode_annotated_image)
    monkeypatch.setattr(api, '_encode_annotated_image', render)

    response = TestClient(api.app).post(
        '/api/detect?live=true',
        files={'photo': ('test.jpg', image_bytes(), 'image/jpeg')},
        data={'confidence': '0.4', 'annotate': 'false'},
    )

    assert response.status_code == 200
    render.assert_not_called()
    assert model.predict.call_args.kwargs['imgsz'] == 512
    body = response.json()
    assert isinstance(body.pop('inference_ms'), float)
    assert body == {
        'detections': [{'class_name': 'cup', 'confidence': 0.91, 'box': [1, 2, 20, 18]}],
        'image_width': 32,
        'image_height': 24,
    }


def test_mobile_detection_endpoint_rejects_invalid_image():
    response = TestClient(api.app).post(
        '/api/detect',
        files={'photo': ('test.jpg', b'not an image', 'image/jpeg')},
    )

    assert response.status_code == 400
    assert 'image lisible' in response.json()['detail']


def test_mobile_detection_rejects_large_request_with_content_length(monkeypatch):
    monkeypatch.setattr(api, 'MAX_UPLOAD_BODY_BYTES', 256)
    response = TestClient(api.app).post(
        '/api/detect', files={'photo': ('test.jpg', image_bytes(), 'image/jpeg')},
    )
    assert response.status_code == 413


def test_mobile_detection_rejects_large_streamed_request(monkeypatch):
    monkeypatch.setattr(api, 'MAX_UPLOAD_BODY_BYTES', 256)
    boundary = 'test-image'
    chunks = iter((
        b'--test-image\r\nContent-Disposition: form-data; name="photo"; filename="test.jpg"\r\n\r\n',
        image_bytes(),
        b'\r\n--test-image--\r\n',
    ))
    response = TestClient(api.app).post(
        '/api/detect', content=chunks, headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
    )
    assert response.status_code == 413
    assert response.json()['detail'] == api.UPLOAD_TOO_LARGE
