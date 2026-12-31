"""End-to-end FastAPI endpoint & prediction schema tests."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


def test_audit_endpoint():
    r = client.get("/api/audit")
    assert r.status_code == 200
    assert len(r.json()["findings"]) >= 8


def test_predict_and_conformal_bounds():
    h = client.get("/api/health").json()
    if not h["models_loaded"]:
        pytest.skip("Models not loaded yet")
    r = client.post("/api/predict", json={
        "carrier": "DL", "origin": "ATL", "dest": "ORD",
        "prior_leg_delay_min": 45, "turnaround_min": 35,
        "use_live_weather": False, "origin_storm_override": True,
        "fn_cost_usd": 250, "fp_cost_usd": 40,
    })
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["prob_delay_15"] <= 1.0
    lo, hi = body["cqr_80_interval"]
    assert lo < hi
    assert body["model_consensus"]["catboost"] >= 0.0
    assert body["prob_delay_15"] > 0.35, "Storm + 45m late inbound + tight turn should yield elevated delay risk!"


def test_shockwave_endpoint():
    r = client.post("/api/shockwave", json={"hub": "ATL", "severity_min": 60, "horizon": "h+3h"})
    if r.status_code == 404:
        pytest.skip("Shockwave artifact not generated yet")
    assert r.status_code == 200
    body = r.json()
    assert body["hub"] == "ATL"
    assert len(body["impacts"]) > 0
