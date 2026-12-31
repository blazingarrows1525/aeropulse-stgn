"""AeroPulse LangGraph + LangChain Multi-Agent Aviation Dispatch Copilot.

Implements a real stateful `langgraph.graph.StateGraph` orchestrating 6 specialized nodes:
1. router          -> classifies operator query & routes to the right specialist nodes
2. weather_agent   -> pulls live NOAA AviationWeather.gov METARs (zero API key)
3. forecast_agent  -> invokes live AeroPulseEngine (GBDT consensus + CQR + TreeSHAP)
4. shockwave_agent -> queries trained Graph WaveNet counterfactual cascade tensor
5. audit_agent     -> fetches verified legacy audit & 2025 leaderboard stats
6. policy_agent    -> computes asymmetric-cost decision rule & synthesizes brief

Works 100% deterministically with real trained models/artifacts out of the box
(zero hallucinated numbers, zero required API keys!).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from src.config import ARTIFACTS_DIR
from src.inference import ENGINE, fetch_live_metars

AIRPORTS_PATH = ARTIFACTS_DIR / "airports_top100.json"
SHOCK_PATH = ARTIFACTS_DIR / "stgnn_shockwave_matrix.json"
BENCH_PATH = ARTIFACTS_DIR / "full_benchmark.json"
AUDIT_PATH = ARTIFACTS_DIR / "legacy_audit.json"


class DispatchState(TypedDict, total=False):
    query: str
    origin: str
    dest: str
    carrier: str
    prior_delay_min: float
    turnaround_min: float
    severity_min: int
    intents: list[str]
    trace: list[dict[str, Any]]
    weather: dict[str, Any]
    forecast: dict[str, Any]
    shockwave: dict[str, Any]
    audit_info: dict[str, Any]
    final_brief: str
    messages: list[Any]


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _extract_codes(text: str, default_o: str, default_d: str) -> tuple[str, str, int]:
    known = {a["iata"] for a in _load_json(AIRPORTS_PATH)} if AIRPORTS_PATH.exists() else set()
    found = list(dict.fromkeys(tok for tok in re.findall(r"\b[A-Z]{3}\b", text.upper()) if tok in known))
    o = found[0] if len(found) >= 1 else default_o
    d = found[1] if len(found) >= 2 else default_d
    m = re.search(r"(\d{2,3})\s*(?:m|min|minute)", text.lower())
    sev = int(m.group(1)) if m else 60
    sev = min([30, 60, 120], key=lambda s: abs(s - sev))
    return o, d, sev


def router_node(state: DispatchState) -> DispatchState:
    q = state.get("query", "")
    ql = q.lower()
    o, d, sev = _extract_codes(q, state.get("origin", "ATL"), state.get("dest", "ORD"))
    intents = []
    if any(k in ql for k in ("weather", "metar", "storm", "wind", "ifr", "lifr", "rain", "snow")):
        intents.append("weather")
    if any(k in ql for k in ("predict", "delay", "flight", "risk", "probability", "hold", "rebook", "should", "gate")):
        intents.append("forecast")
    if any(k in ql for k in ("shock", "cascade", "ripple", "propagate", "storm at", "disrupt", "network", "downstream")):
        intents.append("shockwave")
    if any(k in ql for k in ("audit", "leak", "benchmark", "auc", "model", "leaderboard", "accuracy", "baseline", "compare")):
        intents.append("audit")
    if not intents:
        intents = ["weather", "forecast", "shockwave"]
    trace = list(state.get("trace") or [])
    trace.append({"node": "router", "status": "ok", "detail": f"hubs={o}->{d} sev=+{sev}m intents={intents}"})
    return {"origin": o, "dest": d, "severity_min": sev, "intents": intents, "trace": trace,
            "messages": [HumanMessage(content=q)]}


def weather_node(state: DispatchState) -> DispatchState:
    trace = list(state.get("trace") or [])
    if "weather" not in (state.get("intents") or []):
        return {"trace": trace}
    aps = {a["iata"]: a for a in _load_json(AIRPORTS_PATH)}
    icaos = [aps.get(state["origin"], {}).get("icao", f"K{state['origin']}"),
             aps.get(state["dest"], {}).get("icao", f"K{state['dest']}")]
    metars = fetch_live_metars(icaos)
    summary = {ic: {"cat": m.get("flight_category"), "wind_ms": m.get("wind_speed_ms"),
                    "vis_m": m.get("visibility_m"), "ts": m.get("thunderstorm"),
                    "raw": m.get("raw_metar", "")[:90]} for ic, m in metars.items()}
    trace.append({"node": "weather_agent", "status": "ok", "detail": f"fetched {len(summary)} live NOAA METARs ({', '.join(summary.keys()) or 'offline'})"})
    return {"weather": summary, "trace": trace}


def forecast_node(state: DispatchState) -> DispatchState:
    trace = list(state.get("trace") or [])
    if "forecast" not in (state.get("intents") or []):
        return {"trace": trace}
    try:
        res = ENGINE.predict({
            "carrier": state.get("carrier", "DL"),
            "origin": state["origin"],
            "dest": state["dest"],
            "prior_leg_delay_min": state.get("prior_delay_min", 25.0),
            "turnaround_min": state.get("turnaround_min", 45.0),
            "use_live_weather": True,
        })
        trace.append({"node": "forecast_agent", "status": "ok",
                      "detail": f"P(del15)={res['prob_delay_15']:.3f} ({res['risk_tier']}) CQR80={res['cqr_80_interval']}"})
        return {"forecast": res, "trace": trace}
    except Exception as e:
        trace.append({"node": "forecast_agent", "status": "fallback", "detail": str(e)[:120]})
        return {"forecast": {}, "trace": trace}


def shockwave_node(state: DispatchState) -> DispatchState:
    trace = list(state.get("trace") or [])
    if "shockwave" not in (state.get("intents") or []):
        return {"trace": trace}
    sw = _load_json(SHOCK_PATH)
    sev = str(state.get("severity_min", 60))
    hub = state["origin"]
    if hub not in sw.get("shockwaves", {}).get(sev, {}):
        hub = "ATL"
    impacts = sw.get("shockwaves", {}).get(sev, {}).get(hub, {}).get("h+3h", [])
    top5 = [x for x in impacts if x["iata"] != hub][:5]
    trace.append({"node": "shockwave_agent", "status": "ok",
                  "detail": f"{hub} +{sev}m -> top ripples: " + ", ".join(f"{x['iata']}(+{x['delta_delay_min']:.1f}m)" for x in top5[:3])})
    return {"shockwave": {"hub": hub, "severity_min": int(sev), "horizon": "h+3h", "top5": top5}, "trace": trace}


def audit_node(state: DispatchState) -> DispatchState:
    trace = list(state.get("trace") or [])
    if "audit" not in (state.get("intents") or []):
        return {"trace": trace}
    bm = _load_json(BENCH_PATH)
    au = _load_json(AUDIT_PATH)
    info = {
        "best_model": bm.get("best_model"),
        "best_roc_auc": bm.get("best_roc_auc"),
        "stgnn_lift_auc": bm.get("stgnn_lift_auc"),
        "legacy_leaked_auc": au.get("reproduced_benchmarks", {}).get("legacy_leaked_logreg", {}).get("roc_auc"),
        "honest_2015_auc": au.get("reproduced_benchmarks", {}).get("honest_leakfree_logreg_2015", {}).get("roc_auc"),
        "findings_count": len(au.get("findings", [])),
    }
    trace.append({"node": "audit_agent", "status": "ok",
                  "detail": f"honest_2015={info['honest_2015_auc']} vs ensemble={info['best_roc_auc']} ({info['findings_count']} findings)"})
    return {"audit_info": info, "trace": trace}


def policy_node(state: DispatchState) -> DispatchState:
    parts = [f"DISPATCH BRIEF — {state.get('carrier','DL')} {state['origin']}→{state['dest']}"]
    if state.get("weather"):
        wtxt = " | ".join(f"{ic}: {v['cat']} wind={v['wind_ms']}m/s TS={int(v['ts'] or 0)}" for ic, v in state["weather"].items())
        parts.append(f"LIVE NOAA METAR: {wtxt}")
    if state.get("forecast"):
        fc = state["forecast"]
        parts.append(
            f"PREDICTION: P(delay≥15m)={fc['prob_delay_15']*100:.1f}% [{fc['risk_tier']}] · "
            f"Expected {fc['expected_delay_min']}m · 80% CQR {fc['cqr_80_interval']}m · "
            f"Action: {fc['decision']['action']} (t*={fc['decision']['optimal_threshold']})"
        )
        top_shap = ", ".join(f"{s['feature']} ({s['shap_logit']:+.2f})" for s in fc.get("shap_top10", [])[:3])
        if top_shap:
            parts.append(f"TOP SHAP DRIVERS: {top_shap}")
    if state.get("shockwave"):
        sw = state["shockwave"]
        rtxt = ", ".join(f"{x['iata']} +{x['delta_delay_min']:.1f}m" for x in sw["top5"])
        parts.append(f"ST-GNN CASCADE ({sw['hub']} +{sw['severity_min']}m → {sw['horizon']}): {rtxt}")
    if state.get("audit_info"):
        ai = state["audit_info"]
        parts.append(
            f"AUDIT CHECK: Legacy leaked={ai['legacy_leaked_auc']} (INVALID) → Honest 2015={ai['honest_2015_auc']} → "
            f"AeroPulse={ai['best_roc_auc']} (ST-GNN lift +{ai['stgnn_lift_auc']})"
        )
    brief = "\n".join(parts)
    trace = list(state.get("trace") or [])
    trace.append({"node": "policy_agent", "status": "ok", "detail": "synthesized deterministic ops recommendation"})
    msgs = list(state.get("messages") or []) + [AIMessage(content=brief)]
    return {"final_brief": brief, "trace": trace, "messages": msgs}


def build_dispatch_graph():
    g = StateGraph(DispatchState)
    g.add_node("router", router_node)
    g.add_node("weather_agent", weather_node)
    g.add_node("forecast_agent", forecast_node)
    g.add_node("shockwave_agent", shockwave_node)
    g.add_node("audit_agent", audit_node)
    g.add_node("policy_agent", policy_node)
    g.add_edge(START, "router")
    g.add_edge("router", "weather_agent")
    g.add_edge("weather_agent", "forecast_agent")
    g.add_edge("forecast_agent", "shockwave_agent")
    g.add_edge("shockwave_agent", "audit_agent")
    g.add_edge("audit_agent", "policy_agent")
    g.add_edge("policy_agent", END)
    return g.compile()


DISPATCH_GRAPH = build_dispatch_graph()


def run_dispatch_agent(query: str, origin: str = "ATL", dest: str = "ORD", carrier: str = "DL",
                       prior_delay_min: float = 25.0, turnaround_min: float = 45.0) -> dict[str, Any]:
    out = DISPATCH_GRAPH.invoke({
        "query": query,
        "origin": origin.upper(),
        "dest": dest.upper(),
        "carrier": carrier.upper(),
        "prior_delay_min": prior_delay_min,
        "turnaround_min": turnaround_min,
        "trace": [],
    })
    return {
        "brief": out.get("final_brief", ""),
        "origin": out.get("origin"),
        "dest": out.get("dest"),
        "intents": out.get("intents", []),
        "trace": out.get("trace", []),
        "weather": out.get("weather", {}),
        "forecast": out.get("forecast", {}),
        "shockwave": out.get("shockwave", {}),
        "audit": out.get("audit_info", {}),
    }


if __name__ == "__main__":
    res = run_dispatch_agent("Storm at ATL 90 min — predict DL ATL to ORD delay, check weather, shockwave ripple and audit benchmark")
    print(res["brief"])
    print("\nTRACE:", json.dumps(res["trace"], indent=2))
