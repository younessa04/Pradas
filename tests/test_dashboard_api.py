"""
Unit tests for PRADAS Automotive Dashboard Endpoints.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient
from api.server import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_dashboard_page_returns_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "PRADAS" in response.text
    assert "Tableau de Bord" in response.text or "Cockpit" in response.text


def test_api_sources_returns_list(client):
    response = client.get("/api/sources")
    assert response.status_code == 200
    sources = response.json()
    assert isinstance(sources, list)
    assert any(s["id"] == "0" for s in sources)


def test_api_models_returns_list(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    models = response.json()
    assert isinstance(models, list)
    assert len(models) >= 1


def test_api_pipeline_status(client):
    response = client.get("/api/pipeline/status")
    assert response.status_code == 200
    data = response.json()
    assert "running" in data
    assert "fps" in data
    assert "speed_kmh" in data


def test_api_pipeline_stop(client):
    response = client.post("/api/pipeline/stop")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True


def test_api_danger_zones_update_and_reset(client, tmp_path, monkeypatch):
    import api.pipeline_service as ps_mod

    tmp_file = tmp_path / "danger_zones.json"
    monkeypatch.setattr(ps_mod, "DANGER_ZONES_FILE", tmp_file)
    monkeypatch.setattr(ps_mod.pipeline_service, "_danger_zones_by_source", {})

    # 1. Default zones map
    res_get = client.get("/api/danger_zones")
    assert res_get.status_code == 200
    body = res_get.json()
    assert len(body["default"]) == 4

    # 2. Save custom zone for a specific video source
    custom_poly = [[0.3, 0.55], [0.7, 0.55], [0.9, 1.0], [0.1, 1.0]]
    res_upd = client.post(
        "/api/pipeline/danger_zone",
        json={"source": "data/input/ouislane.mp4", "polygon_normalized": custom_poly},
    )
    assert res_upd.status_code == 200
    upd_data = res_upd.json()
    assert upd_data["success"] is True
    assert upd_data["polygon_normalized"] == custom_poly
    assert upd_data["danger_zone_range_m"]["far_m"] > upd_data["danger_zone_range_m"]["near_m"]
    assert tmp_file.exists()

    # 3. Reset restores default for that video
    res_rst = client.post(
        "/api/pipeline/danger_zone/reset",
        json={"source": "data/input/ouislane.mp4"},
    )
    assert res_rst.status_code == 200
    assert res_rst.json()["polygon_normalized"] == body["default"]

    # 4. Invalid polygon (< 3 points) rejected with 422
    res_bad = client.post(
        "/api/pipeline/danger_zone",
        json={"source": "0", "polygon_normalized": [[0.1, 0.1], [0.9, 0.9]]},
    )
    assert res_bad.status_code == 422


def test_ensure_widescreen_webcam_crops_4_3_to_16_9():
    import numpy as np
    from api.pipeline_service import PipelineService

    # 4:3 webcam frame (640x480) -> cropped vertically to 640x360 (16:9)
    frame_43 = np.zeros((480, 640, 3), dtype=np.uint8)
    cropped = PipelineService._ensure_widescreen_webcam(frame_43)
    assert cropped.shape == (360, 640, 3)

    # Already 16:9 (1280x720) -> left untouched
    frame_169 = np.zeros((720, 1280, 3), dtype=np.uint8)
    unchanged = PipelineService._ensure_widescreen_webcam(frame_169)
    assert unchanged.shape == (720, 1280, 3)

