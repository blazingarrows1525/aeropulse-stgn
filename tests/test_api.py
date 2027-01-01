"""API behaviour, including regressions for bugs that once reached production."""
from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.inference import CALM as ENGINE_CALM, ENGINE, parse_metar_to_wx
from src.ops_agent import parse, ripple

client = TestClient(app)
needs_models = pytest.mark.skipif(not ENGINE.loaded, reason="serving models not installed")
FLIGHT = {"carrier": "DL", "origin": "ATL", "dest": "ORD", "departure_iso": "2026-06-10T21:00:00Z", "prior_leg_delay_min": 20, "turnaround_min": 55, "use_live_weather": False}


def forecast(**change) -> dict:
    r = client.post("/api/predict", json={**FLIGHT, **change})
    assert r.status_code == 200, r.text
    return r.json()


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_audit_endpoint():
    assert len(client.get("/api/audit").json()["findings"]) >= 8


@needs_models
def test_forecast_is_a_probability_with_an_ordered_interval():
    r = forecast()
    assert 0.0 <= r["prob_delay_15"] <= 1.0
    lo, hi = r["cqr_80_interval"]
    assert lo < r["expected_delay_min"] < hi


@needs_models
def test_risk_rises_with_inbound_delay_and_storms():
    calm = forecast(prior_leg_delay_min=0)["prob_delay_15"]
    assert forecast(prior_leg_delay_min=90)["prob_delay_15"] > calm + 0.3
    assert forecast(prior_leg_delay_min=0, origin_storm_override=True)["prob_delay_15"] > calm + 0.1


@needs_models
def test_inbound_not_landed_matches_what_training_saw():
    # 88% of such flights in the 2025 test set were late.
    assert forecast(inbound_landed=False)["prob_delay_15"] > 0.7


@needs_models
def test_departure_hour_is_local_to_the_origin():
    assert forecast()["route"]["departure_local"] == "2026-06-10T17:00-04:00"
    f = ENGINE._features("DL", "ATL", "ORD", datetime.fromisoformat("2026-06-10T21:00:00+00:00"), 0, 60, True, *[dict(ENGINE_CALM)] * 2)
    assert f["is_evening_bank"] == 1.0 and f["is_redeye"] == 0.0


@needs_models
@pytest.mark.parametrize("change", [{"origin": "XXX"}, {"dest": "ATL"}, {"carrier": "ZZ"}])
def test_impossible_flights_are_rejected(change):
    assert client.post("/api/predict", json={**FLIGHT, **change}).status_code == 422


def test_missing_lightning_sensor_is_not_a_thunderstorm():
    wx = parse_metar_to_wx({"icaoId": "KTYS", "rawOb": "METAR KTYS 311053Z 00000KT 10SM CLR M02/M04 A3027 RMK AO2 TSNO", "wxString": None, "visib": "10+"})
    assert wx["thunderstorm"] == 0.0


def test_ripple_interpolates_between_studied_delays():
    top = lambda m: next(x for x in ripple("ATL", m)["impacts"] if x["iata"] == "BHM")["delta_delay_min"]
    assert top(60) < top(90) < top(120)
    assert client.post("/api/shockwave", json={"hub": "ZZZ"}).status_code == 404


BASE = {"origin": "ATL", "dest": "ORD", "carrier": "DL", "prior_delay_min": 25.0, "turnaround_min": 45.0}


def test_agent_reads_the_question():
    a = parse("Should I hold UA DEN to JFK with 45m prior delay?", BASE)
    assert (a["carrier"], a["origin"], a["dest"], a["prior_delay_min"], a["severity_min"]) == ("UA", "DEN", "JFK", 45.0, 60)
    b = parse("Storm at ATL for 90 min. What happens to DL ATL to ORD?", BASE)
    assert b["storm_at"] == "ATL" and b["severity_min"] == 90
    assert parse("will the Southwest plane be late if the inbound has not landed", BASE)["inbound_landed"] is False


@needs_models
def test_agent_visits_only_the_nodes_it_needs():
    r = client.post("/api/agent/dispatch", json={"query": "How far does a 120 min delay at ORD spread?"}).json()
    assert [t["node"] for t in r["trace"]] == ["router", "ripple", "brief"]

@needs_models
def test_day_curve_scores_all_24_hours():
    r = client.post("/api/predict/day_curve", json=FLIGHT)
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["hours"]) == 24
    assert j["best_hour"]["prob_delay_15"] <= j["worst_hour"]["prob_delay_15"]
    assert j["swing_pp"] >= 0.0


@needs_models
def test_compare_carriers_returns_sorted_options():
    r = client.post("/api/predict/compare_carriers", json=FLIGHT)
    assert r.status_code == 200, r.text
    rows = r.json()["carriers"]
    assert len(rows) >= 8
    probs = [x["prob_delay_15"] for x in rows]
    assert probs == sorted(probs)


@needs_models
def test_agent_routes_best_hour_and_compare():
    r1 = client.post("/api/agent/dispatch", json={"query": "What is the best hour to fly DL ATL to ORD?"}).json()
    assert "best_hour" in [t["node"] for t in r1["trace"]]
    r2 = client.post("/api/agent/dispatch", json={"query": "Compare airline risk on DEN to LAX"}).json()
    assert "compare" in [t["node"] for t in r2["trace"]]
