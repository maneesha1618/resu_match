"""
Tests written alongside the code, not bolted on after — this is what
gets wired into CI in a later step.
"""
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

client = TestClient(app)
settings = get_settings()


def test_health_returns_ok():
    response = client.get(f"{settings.api_v1_prefix}/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


def test_ready_requires_api_key():
    response = client.get(f"{settings.api_v1_prefix}/ready")
    assert response.status_code == 401


def test_ready_with_valid_api_key():
    response = client.get(
        f"{settings.api_v1_prefix}/ready",
        headers={"x-api-key": settings.api_key},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ready"