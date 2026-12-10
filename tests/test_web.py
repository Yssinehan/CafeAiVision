from __future__ import annotations

from fastapi.testclient import TestClient

from cafevision import api
from cafevision.activity import ActivityLog


def test_activity_log_aggregates_without_storing_images():
    log = ActivityLog()
    now = 1_800_000_050.0  # 50 s into a minute: all three records share the last bucket
    log.record('photo', 120.0, [{'class_name': 'cup', 'confidence': 0.9},
                                {'class_name': 'glass', 'confidence': 0.7}], now=now - 30)
    log.record('live', 80.0, [{'class_name': 'cup', 'confidence': 0.5}], now=now - 10)
    log.record('live', 100.0, [], now=now - 5)

    stats = log.stats(now=now)

    assert stats['totals']['analyses'] == 3
    assert stats['totals']['photo_analyses'] == 1
    assert stats['totals']['live_frames'] == 2
    assert stats['totals']['objects'] == 3
    assert abs(stats['totals']['mean_confidence'] - 0.7) < 1e-9
    assert stats['totals']['latency_p50_ms'] == 100.0
    assert [c['class_name'] for c in stats['classes']] == ['cup', 'glass']
    assert stats['classes'][0]['count'] == 2
    assert len(stats['timeline']) == 60
    assert sum(m['frames'] for m in stats['timeline']) == 3
    assert stats['timeline'][-1]['frames'] == 3
    assert [r['source'] for r in stats['recent']] == ['photo']
    assert stats['recent'][0]['detections'][0] == {'class_name': 'cup', 'confidence': 0.9}
    assert stats['persistent'] is False


def test_activity_log_persists_to_disk(tmp_path):
    path = tmp_path / 'activity.sqlite3'
    ActivityLog(path).record('photo', 50.0, [{'class_name': 'bottle', 'confidence': 0.8}])

    reopened = ActivityLog(path).stats()

    assert reopened['persistent'] is True
    assert reopened['totals']['objects'] == 1


def test_stats_endpoint_and_empty_state(monkeypatch):
    monkeypatch.setattr(api, 'activity', ActivityLog())
    response = TestClient(api.app).get('/api/stats')

    assert response.status_code == 200
    body = response.json()
    assert body['totals']['analyses'] == 0
    assert body['totals']['latency_p50_ms'] is None
    assert body['recent'] == []


def test_web_interface_is_served_with_security_headers():
    client = TestClient(api.app)

    page = client.get('/')
    script = client.get('/app.js')

    assert page.status_code == 200
    assert 'CaféVision' in page.text
    assert 'Live tracking' in page.text
    assert "script-src 'self'" in page.headers['content-security-policy']
    assert page.headers['x-content-type-options'] == 'nosniff'
    assert 'camera=(self)' in page.headers['permissions-policy']
    assert script.status_code == 200
    assert client.get('/app.css').status_code == 200
    assert client.get('/favicon.svg').status_code == 200


def test_web_interface_has_no_development_sections():
    page = TestClient(api.app).get('/').text
    for removed in ('Calibration', 'Annotation', 'Évaluation', 'Benchmark', 'DATASET STUDIO'):
        assert removed not in page


class _RecordingModel:
    names = {0: 'cup'}

    def __init__(self):
        self.sizes = []

    def predict(self, **kwargs):
        self.sizes.append(kwargs['imgsz'])
        return [object()]


def test_warm_up_runs_both_input_sizes_and_reports_ready(monkeypatch, tmp_path):
    weights = tmp_path / 'best.pt'
    weights.touch()
    model = _RecordingModel()
    monkeypatch.setattr(api, 'default_yolo_model_path', lambda: str(weights))
    monkeypatch.setattr(api, '_load_model', lambda _: model)
    ready = api.threading.Event()
    monkeypatch.setattr(api, '_model_ready', ready)
    monkeypatch.setattr(api, 'WARMUP_ENABLED', True)
    client = TestClient(api.app)

    assert client.get('/api/health').json()['model_ready'] is False
    api.warm_up_model()

    assert model.sizes == [512, 640]
    assert client.get('/api/health').json()['model_ready'] is True


def test_warm_up_failure_leaves_model_not_ready(monkeypatch, tmp_path):
    weights = tmp_path / 'best.pt'
    weights.touch()
    monkeypatch.setattr(api, 'default_yolo_model_path', lambda: str(weights))

    def broken(_):
        raise RuntimeError('checkpoint corrompu')

    monkeypatch.setattr(api, '_load_model', broken)
    ready = api.threading.Event()
    monkeypatch.setattr(api, '_model_ready', ready)

    api.warm_up_model()

    assert not ready.is_set()


def test_live_view_has_status_banner():
    page = TestClient(api.app).get('/').text
    assert 'id="live-status"' in page
    assert 'id="hud-frames"' in page
