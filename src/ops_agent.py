"""Dispatch agent: a LangGraph StateGraph over the project's own tools.

The router reads the question, then conditional edges visit only the specialists it
calls for. No language model writes the answer, so every figure in the brief is the
output of a model, a METAR or a saved evaluation file.
"""
from __future__ import annotations

import json
import operator
import re
from functools import lru_cache
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from src.config import ARTIFACTS_DIR
from src.inference import ENGINE, fetch_live_metars

SEVERITIES = (30, 60, 120)
CARRIERS = {
    "delta": "DL", "american": "AA", "united": "UA", "southwest": "WN", "alaska": "AS", "jetblue": "B6",
    "spirit": "NK", "frontier": "F9", "skywest": "OO", "hawaiian": "HA", "envoy": "MQ", "republic": "YX",
}
FEATURE_TEXT = {
    "prior_leg_slack_ratio": "ground time against inbound delay", "prior_leg_available": "whether the inbound aircraft has landed",
    "prior_leg_arr_delay_min": "inbound delay", "prior_leg_turnaround_min": "ground time", "prior_leg_is_late15": "inbound over 15 min late",
    "origin_iata": "departure airport", "dest_iata": "arrival airport", "operating_carrier": "airline",
}


class DispatchState(TypedDict, total=False):
    query: str
    carrier: str
    origin: str
    dest: str
    prior_delay_min: float
    turnaround_min: float
    inbound_landed: bool
    severity_min: int
    storm_at: str | None
    intents: list[str]
    weather: dict[str, Any]
    forecast: dict[str, Any]
    shockwave: dict[str, Any]
    audit_info: dict[str, Any]
    lines: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
    messages: Annotated[list[Any], operator.add]


def _plain(feature: str) -> str:
    if m := re.match(r"wx_(origin|dest)_(.+?)(?:_(?:c|ms|m|pct|hpa|oktas|ordinal))?$", feature):
        return f"{m.group(2).replace('_', ' ')} at the {'departure' if m.group(1) == 'origin' else 'arrival'} airport"
    if feature.startswith(("dep_hour", "arr_hour", "is_morning", "is_evening", "is_redeye", "te_carrier_hour")):
        return "time of day"
    return FEATURE_TEXT.get(feature, {"te": "past performance on this route", "do": "time of year", "sc": "slack in the schedule"}.get(feature[:2], feature.replace("_", " ")))


@lru_cache(maxsize=None)
def _artifact(name: str) -> Any:
    p = ARTIFACTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def ripple(hub: str, minutes: float, horizon: str = "h+3h") -> dict | None:
    """Graph WaveNet cascade for a hub delay, interpolated between the severities it was run at."""
    waves = _artifact("stgnn_shockwave_matrix.json").get("shockwaves", {})
    if hub not in waves.get(str(SEVERITIES[0]), {}):
        return None
    m = min(SEVERITIES[-1], max(SEVERITIES[0], float(minutes)))
    lo = max(s for s in SEVERITIES if s <= m)
    hi = min(s for s in SEVERITIES if s >= m)
    t = 0.0 if hi == lo else (m - lo) / (hi - lo)
    hz = horizon if horizon in waves[str(lo)][hub] else "h+3h"
    a, b = ({x["iata"]: x for x in waves[str(s)][hub][hz]} for s in (lo, hi))
    keys = ("delta_del15_pct", "delta_delay_min")
    rows = [{"iata": k, **{f: round(a.get(k, b.get(k))[f] * (1 - t) + b.get(k, a.get(k))[f] * t, 2) for f in keys}} for k in {**a, **b}]
    rows.sort(key=lambda r: -r["delta_delay_min"])
    return {"hub": hub, "severity_min": round(m), "horizon": hz, "impacts": rows}


def parse(query: str, base: dict[str, Any]) -> dict[str, Any]:
    known = {a["iata"] for a in _artifact("airports_top100.json")}
    # Airport codes must be typed in capitals; "den" or "las" in a sentence is not an airport.
    codes = list(dict.fromkeys(t for t in re.findall(r"\b[A-Z]{3}\b", query) if t in known))
    q = query.lower()
    out = dict(base)
    if codes:
        out["origin"] = codes[0]
        out["dest"] = codes[1] if len(codes) > 1 else (out["dest"] if out["dest"] != codes[0] else "ATL")
    code = re.search(r"\b(DL|AA|UA|WN|AS|B6|NK|F9|OO|HA|MQ|YX)\b", query)
    out["carrier"] = code.group(1) if code else next((c for n, c in CARRIERS.items() if n in q), out["carrier"])
    mins = r"(\d{1,3})\s*-?\s*(?:minutes?|mins?|m)\b"
    if m := re.search(mins + r"\s*(?:prior|inbound|late inbound)|(?:prior|inbound)[^.\d]{0,24}" + mins, q):
        out["prior_delay_min"] = float(m.group(1) or m.group(2))
        q = q.replace(m.group(0), " ")
    if m := re.search(mins + r"\s*(?:turn|ground|on the ground)|(?:turnaround|ground time)[^.\d]{0,12}" + mins, q):
        out["turnaround_min"] = float(m.group(1) or m.group(2))
        q = q.replace(m.group(0), " ")
    out["inbound_landed"] = not re.search(r"(inbound|aircraft|plane)[^.]{0,30}(not (?:yet )?(?:landed|arrived|here)|hasn.t (?:landed|arrived))", q)
    out["severity_min"] = int(m.group(1)) if (m := re.search(mins, q)) else 60
    storm = re.search(r"(?:storm|thunderstorm)s?\s+(?:at|over|in)\s+([a-z]{3})\b", q)
    out["storm_at"] = storm.group(1).upper() if storm and storm.group(1).upper() in known else None
    return out


def router(s: DispatchState) -> DispatchState:
    q = s["query"].lower()
    f = parse(s["query"], {k: s[k] for k in ("origin", "dest", "carrier", "prior_delay_min", "turnaround_min")})
    has = lambda *w: any(x in q for x in w)
    intents = [n for n, hit in (
        ("weather", has("weather", "metar", "storm", "wind", "rain", "snow", "fog", "visib")),
        ("forecast", has("predict", "forecast", "late", "delay", "risk", "chance", "hold", "rebook", "gate")),
        ("best_hour", has("best hour", "best time", "when should", "safest hour", "worst hour", "time to fly", "departure window")),
        ("compare", has("which airline", "best airline", "compare airline", "compare carrier", "vs ", "versus")),
        ("ripple", has("ripple", "shock", "cascade", "spread", "network", "downstream", "disrupt", "storm")),
        ("drift", has("drift", "2026", "europe", "extension", "holding up", "still accurate")),
        ("evidence", has("audit", "leak", "benchmark", "auc", "accura", "trust", "baseline", "how good")),
    ) if hit] or ["weather", "forecast", "ripple"]
    route = len({t for t in re.findall(r"\b[A-Z]{3}\b", s["query"]) if t in {f["origin"], f["dest"]}}) == 2
    if route and "forecast" not in intents:  # naming a flight always asks for its forecast
        intents.append("forecast")
    elif not route and "forecast" in intents and ("evidence" in intents or has("ripple", "spread")):
        intents.remove("forecast")
    d = f"{f['carrier']} {f['origin']} to {f['dest']}, inbound {f['prior_delay_min']:.0f} min late" + (f", storm at {f['storm_at']}" if f["storm_at"] else "")
    return {**f, "intents": intents, "trace": [{"node": "router", "status": "ok", "detail": d}], "messages": [HumanMessage(content=s["query"])]}


def weather(s: DispatchState) -> DispatchState:
    icao = {a["iata"]: a["icao"] for a in _artifact("airports_top100.json")}
    codes = [s["origin"], s["dest"]]
    live = fetch_live_metars([icao[c] for c in codes])
    got = {c: live[icao[c]] for c in codes if icao[c] in live}
    if not got:
        return {"weather": {}, "lines": ["No current METAR could be fetched, so the forecast assumes calm weather."], "trace": [{"node": "weather", "status": "unavailable", "detail": "aviationweather.gov did not answer"}]}
    text = [f"{c} is {m['flight_category']}, wind {m['wind_speed_ms'] * 1.944:.0f} kt, visibility {min(10, m['visibility_m'] / 1609):.0f} mi" for c, m in got.items()]
    return {"weather": {c: {k: m[k] for k in ("flight_category", "wind_speed_ms", "visibility_m", "thunderstorm", "raw_metar", "obs_time")} for c, m in got.items()},
            "lines": ["Now: " + "; ".join(text) + "."], "trace": [{"node": "weather", "status": "ok", "detail": f"read {len(got)} METARs"}]}


def forecast(s: DispatchState) -> DispatchState:
    try:
        r = ENGINE.predict({
            "carrier": s["carrier"], "origin": s["origin"], "dest": s["dest"], "inbound_landed": s["inbound_landed"],
            "prior_leg_delay_min": s["prior_delay_min"], "turnaround_min": s["turnaround_min"],
            "origin_storm_override": s.get("storm_at") == s["origin"], "dest_storm_override": s.get("storm_at") == s["dest"],
        })
    except (RuntimeError, ValueError) as e:
        return {"forecast": {}, "lines": [str(e)], "trace": [{"node": "forecast", "status": "unavailable", "detail": str(e)}]}
    act = {"PROACTIVE_REBOOK_OR_HOLD": "Plan for a late arrival: protect connections now.", "MONITOR_GATE_BUFFER": "Watch it: keep the gate buffer and recheck closer to departure.", "PROCEED_NOMINAL": "No action needed."}
    lo, hi = r["cqr_80_interval"]
    why = " and ".join(dict.fromkeys(_plain(x["feature"]) for x in r["shap_top10"][:3]))
    return {"forecast": r, "lines": [
        f"{s['carrier']} {s['origin']} to {s['dest']}: {r['prob_delay_15']:.0%} chance of arriving 15 or more minutes late.",
        f"Typical arrival is {r['expected_delay_min']:+.0f} min, and 8 in 10 land between {lo:+.0f} and {hi:+.0f} min. Biggest factors: {why}.",
        act[r["decision"]["action"]],
    ], "trace": [{"node": "forecast", "status": "ok", "detail": f"{r['prob_delay_15']:.1%} late" + (", simulated storm" if s.get("storm_at") else "")}]}


def ripple_node(s: DispatchState) -> DispatchState:
    hub = s.get("storm_at") or s["origin"]
    r = ripple(hub, s["severity_min"])
    if not r:
        return {"shockwave": {}, "lines": [f"No ripple study covers {hub}; it was run for the 25 busiest hubs."], "trace": [{"node": "ripple", "status": "unavailable", "detail": f"{hub} not covered"}]}
    top = [x for x in r["impacts"] if x["iata"] != hub][:5]
    return {"shockwave": {**r, "impacts": top}, "lines": [f"A {r['severity_min']} min delay at {hub} adds, three hours later: " + ", ".join(f"{x['iata']} {x['delta_delay_min']:.1f} min" for x in top) + "."],
            "trace": [{"node": "ripple", "status": "ok", "detail": f"{hub} +{r['severity_min']} min, three hours out"}]}


def evidence(s: DispatchState) -> DispatchState:
    m, old = _artifact("fullscale_metrics.json"), _artifact("legacy_audit.json").get("reproduced_benchmarks", {})
    if not m.get("stack_full"):
        return {"lines": ["Evaluation file is missing on this server."], "trace": [{"node": "evidence", "status": "unavailable", "detail": "fullscale_metrics.json"}]}
    a, live = m["stack_full"], m["serve"]
    return {"audit_info": {"stack": a, "live": live}, "lines": [
        f"On {m['data']['test_rows']:,} flights from 2025 that training never saw, the full stack scores {a['roc_auc']:.3f} ROC-AUC, or {a['roc_auc_inbound_landed']:.3f} once the inbound aircraft has landed.",
        f"This live forecast uses fewer inputs and scores {live['roc_auc']:.3f} ({live['roc_auc_inbound_landed']:.3f}).",
        f"The original 2015 notebook reported {old['legacy_leaked_logreg']['roc_auc']:.3f} by using information from after departure; without it, {old['honest_leakfree_logreg_2015']['roc_auc']:.3f}.",
    ], "trace": [{"node": "evidence", "status": "ok", "detail": "read saved 2025 evaluation"}]}


def best_hour_node(s: DispatchState) -> DispatchState:
    try:
        dc = ENGINE.day_curve({
            "carrier": s["carrier"], "origin": s["origin"], "dest": s["dest"], "inbound_landed": s["inbound_landed"],
            "prior_leg_delay_min": s["prior_delay_min"], "turnaround_min": s["turnaround_min"],
            "origin_storm_override": s.get("storm_at") == s["origin"], "dest_storm_override": s.get("storm_at") == s["dest"],
        })
    except (RuntimeError, ValueError) as e:
        return {"lines": [str(e)], "trace": [{"node": "best_hour", "status": "unavailable", "detail": str(e)}]}
    b, w = dc["best_hour"], dc["worst_hour"]
    return {
        "lines": [f"Best departure window for {s['carrier']} {s['origin']} to {s['dest']}: {b['label']} local ({b['prob_delay_15']:.0%} late) vs worst {w['label']} ({w['prob_delay_15']:.0%}, {dc['swing_pp']:.1f} pp swing)."],
        "trace": [{"node": "best_hour", "status": "ok", "detail": f"best {b['label']} ({b['prob_delay_15']:.0%}), worst {w['label']} ({w['prob_delay_15']:.0%})"}],
    }


def compare_node(s: DispatchState) -> DispatchState:
    try:
        cc = ENGINE.compare_carriers({
            "origin": s["origin"], "dest": s["dest"], "inbound_landed": s["inbound_landed"],
            "prior_leg_delay_min": s["prior_delay_min"], "turnaround_min": s["turnaround_min"],
            "origin_storm_override": s.get("storm_at") == s["origin"], "dest_storm_override": s.get("storm_at") == s["dest"],
        })
    except (RuntimeError, ValueError) as e:
        return {"lines": [str(e)], "trace": [{"node": "compare", "status": "unavailable", "detail": str(e)}]}
    top3 = ", ".join(f"{r['carrier']} {r['prob_delay_15']:.0%}" for r in cc["carriers"][:3])
    bot = cc["worst_carrier"]
    return {
        "lines": [f"Lowest modeled delay risk on {s['origin']} to {s['dest']} right now: {top3} (highest: {bot['carrier']} {bot['prob_delay_15']:.0%})."],
        "trace": [{"node": "compare", "status": "ok", "detail": f"ranked {len(cc['carriers'])} carriers"}],
    }


def drift_node(s: DispatchState) -> DispatchState:
    ext = _artifact("extensions_report.json")
    rw = ext.get("rwcitek_drift_2025_2026", {})
    eu = ext.get("europe_2023_2025", {})
    if not rw:
        return {"lines": ["Drift evaluation file not built yet."], "trace": [{"node": "drift", "status": "unavailable", "detail": "extensions_report.json"}]}
    ref = rw.get("ref_2025_test", {})
    em = eu.get("model_2025_test", {})
    lines = [
        f"2025-2026 drift check ({rw['operated_rows']:,} US BTS flights): schedule-only probe scored {rw['overall_drift_roc_auc_weighted']:.3f} weighted ROC-AUC vs {ref.get('roc_auc', 0):.3f} on Jan-Jul 2025."
    ]
    if em:
        lines.append(f"Europe OpenSky 2025 enroute excess benchmark ({em['test_rows']:,} test flights): {em['roc_auc']:.3f} ROC-AUC (base rate {em['test_base_rate']:.1%}).")
    return {"lines": lines, "trace": [{"node": "drift", "status": "ok", "detail": f"read {rw['operated_rows']:,} post-train US flights"}]}


def brief(s: DispatchState) -> DispatchState:
    return {"messages": [AIMessage(content="\n".join(s["lines"]))], "trace": [{"node": "brief", "status": "ok", "detail": f"{len(s['lines'])} findings"}]}


ORDER = ["weather", "forecast", "best_hour", "compare", "ripple", "drift", "evidence"]


def build_dispatch_graph():
    g = StateGraph(DispatchState)
    for name, fn in (("router", router), ("weather", weather), ("forecast", forecast), ("best_hour", best_hour_node), ("compare", compare_node), ("ripple", ripple_node), ("drift", drift_node), ("evidence", evidence), ("brief", brief)):
        g.add_node(name if name not in DispatchState.__annotations__ else f"{name}_step", fn)
    step = lambda n: f"{n}_step" if n in DispatchState.__annotations__ else n

    def after(i: int):
        return lambda s: next((step(n) for n in ORDER[i:] if n in s["intents"]), "brief")

    g.add_edge(START, "router")
    g.add_conditional_edges("router", after(0), [*map(step, ORDER), "brief"])
    for i, n in enumerate(ORDER):
        g.add_conditional_edges(step(n), after(i + 1), [*map(step, ORDER[i + 1:]), "brief"])
    g.add_edge("brief", END)
    return g.compile()


GRAPH = build_dispatch_graph()


def run_dispatch_agent(query: str, origin: str = "ATL", dest: str = "ORD", carrier: str = "DL", prior_delay_min: float = 25.0, turnaround_min: float = 45.0) -> dict[str, Any]:
    out = GRAPH.invoke({"query": query, "origin": origin.upper(), "dest": dest.upper(), "carrier": carrier.upper(), "prior_delay_min": prior_delay_min, "turnaround_min": turnaround_min, "lines": [], "trace": [], "messages": []})
    return {"brief": "\n".join(out["lines"]), "lines": out["lines"], "route": {k: out[k] for k in ("carrier", "origin", "dest")}, "intents": out["intents"], "trace": out["trace"],
            "weather": out.get("weather", {}), "forecast": out.get("forecast", {}), "shockwave": out.get("shockwave", {}), "evidence": out.get("audit_info", {})}
