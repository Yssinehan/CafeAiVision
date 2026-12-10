from __future__ import annotations

import importlib
import sys

import pytest
from fastapi.testclient import TestClient

TOKEN = 'a' * 64


def _load_secure_api(monkeypatch, token: str | None):
    if token is None:
        monkeypatch.delenv('CAFEVISION_API_TOKEN', raising=False)
    else:
        monkeypatch.setenv('CAFEVISION_API_TOKEN', token)
    sys.modules.pop('cafevision.secure_api', None)
    return importlib.import_module('cafevision.secure_api')


def test_refuses_to_start_without_strong_token(monkeypatch):
    with pytest.raises(RuntimeError):
        _load_secure_api(monkeypatch, None)
    with pytest.raises(RuntimeError):
        _load_secure_api(monkeypatch, 'short')


def test_rejects_missing_or_wrong_token(monkeypatch):
    client = TestClient(_load_secure_api(monkeypatch, TOKEN).app)

    assert client.get('/api/health').status_code == 401
    wrong = client.get('/api/health', headers={'Authorization': 'Bearer ' + 'b' * 64})
    assert wrong.status_code == 401
    assert wrong.headers['www-authenticate'] == 'Bearer'
    assert client.post('/api/detect').status_code == 401


def test_accepts_valid_token(monkeypatch):
    client = TestClient(_load_secure_api(monkeypatch, TOKEN).app)

    response = client.get('/api/health', headers={'Authorization': f'Bearer {TOKEN}'})

    assert response.status_code == 200
    assert 'model_available' in response.json()


def test_web_interface_is_public_but_api_stays_locked(monkeypatch):
    client = TestClient(_load_secure_api(monkeypatch, TOKEN).app)

    assert client.get('/').status_code == 200
    assert client.get('/app.js').status_code == 200
    assert client.get('/api/stats').status_code == 401
    assert client.get('/api/stats', headers={'Authorization': f'Bearer {TOKEN}'}).status_code == 200
