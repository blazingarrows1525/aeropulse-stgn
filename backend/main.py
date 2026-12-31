"""AeroPulse ST-GNN Production FastAPI Server."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR
from src.inference import ENGINE, fetch_live_metars, fetch_live_opensky
from src.ops_agent import run_dispatch_agent

app = FastAPI(
    title="AeroPulse ST-GNN Aviation Delay Intelligence API",
    version="2.0.0",
    description="Multi-modal spatio-temporal flight delay prediction, CQR uncertainty intervals, live NOAA METAR + OpenSky telemetry, and Graph WaveNet counterfactual shockwaves.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _read_json(name: str):
    p = ARTIFACTS_DIR / name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Artifact {name} not generated yet")
    return json.loads(p.read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    carrier: str = Field("DL", max_length=4)
    origin: str = Field("ATL", max_length=4)
    dest: str = Field("ORD", max_length=4)
    departure_iso: Optional[str] = None
    prior_leg_delay_min: float = Field(0.0, ge=-40, le=300)
    turnaround_min: float = Field(65.0, ge=15, le=480)
    distance_miles: Optional[float] = Field(None, ge=30, le=6000)
    crs_elapsed_min: Optional[float] = Field(None, ge=20, le=750)
    origin_recent_del15_pct: Optional[float] = Field(None, ge=0, le=100)
    dest_recent_del15_pct: Optional[float] = Field(None, ge=0, le=100)
    use_live_weather: bool = True
    origin_storm_override: bool = False
    dest_storm_override: bool = False
    fn_cost_usd: float = Field(250.0, ge=10, le=5000)
    fp_cost_usd: float = Field(40.0, ge=5, le=2000)


class ShockwaveRequest(BaseModel):
    hub: str = "ATL"
    severity_min: int = 60
    horizon: str = "h+3h"


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": ENGINE.loaded, "num_airports": len(ENGINE.airports)}


@app.get("/api/overview")
def overview():
    return _read_json("lakehouse_analytics.json")


@app.get("/api/airports")
def airports():
    return _read_json("airports_top100.json")


@app.get("/api/routes")
def routes():
    return _read_json("routes_top260.json")


@app.get("/api/replays")
def replays():
    return _read_json("storm_replays_2025.json")


@app.get("/api/audit")
def audit():
    return _read_json("legacy_audit.json")


@app.get("/api/benchmark")
def benchmark():
    return {
        "benchmark": _read_json("full_benchmark.json"),
        "stgnn": _read_json("stgnn_metrics.json"),
        "conformal": _read_json("conformal_cqr.json"),
        "shap_global": _read_json("shap_global.json"),
        "ft_attention": _read_json("ft_transformer_attention.json"),
        "graph_stats": _read_json("graph_stats.json"),
        "learned_adj": _read_json("stgnn_learned_adj.json"),
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    try:
        return ENGINE.predict(req.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/api/shockwave")
def shockwave(req: ShockwaveRequest):
    sw = _read_json("stgnn_shockwave_matrix.json")
    sev = str(min([30, 60, 120], key=lambda s: abs(s - req.severity_min)))
    hub = req.hub.upper()
    if hub not in sw["shockwaves"][sev]:
        raise HTTPException(status_code=404, detail=f"Hub {hub} not in top-25 shockwave tensor")
    hz = req.horizon if req.horizon in sw["horizons"] else "h+3h"
    return {"hub": hub, "severity_min": int(sev), "horizon": hz, "impacts": sw["shockwaves"][sev][hub][hz]}


@app.get("/api/live/metar")
def live_metar(ids: str = "KATL,KORD,KDFW,KDEN,KJFK,KLAX,KSFO,KEWR,KMIA,KBOS"):
    icaos = [x.strip().upper() for x in ids.split(",") if x.strip()][:50]
    return {"count": len(icaos), "metars": fetch_live_metars(icaos)}


@app.get("/api/live/flights")
def live_flights(limit: int = 200):
    data = fetch_live_opensky(limit=min(max(limit, 10), 400))
    return {"count": len(data), "aircraft": data}


class AgentRequest(BaseModel):
    query: str = Field(..., max_length=600)
    origin: str = "ATL"
    dest: str = "ORD"
    carrier: str = "DL"
    prior_delay_min: float = 25.0
    turnaround_min: float = 45.0


@app.post("/api/agent/dispatch")
def agent_dispatch(req: AgentRequest):
    return run_dispatch_agent(
        query=req.query,
        origin=req.origin,
        dest=req.dest,
        carrier=req.carrier,
        prior_delay_min=req.prior_delay_min,
        turnaround_min=req.turnaround_min,
    )
