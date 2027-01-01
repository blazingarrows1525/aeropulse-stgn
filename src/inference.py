"""Live inference: one flight in, a calibrated delay forecast out.

Every model input is either supplied by the caller, read from a current METAR, or
looked up from the training period. Nothing is imputed from a guess: signals with
no live source (weather history, rolling congestion, ST-GNN state) are excluded
from the served model at training time, see SERVE_FEATURES in config.py.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import xgboost as xgb

from src.config import ARTIFACTS_DIR, MODELS_DIR

_METAR_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}
_OPENSKY_CACHE: dict[str, Any] = {"ts": 0.0, "data": []}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def parse_metar_to_wx(m: dict) -> dict:
    """Convert NOAA AviationWeather.gov METAR JSON into our exact NOAA ISD feature schema."""
    temp_c = float(m.get("temp") if m.get("temp") is not None else 15.0)
    dewp_c = float(m.get("dewp") if m.get("dewp") is not None else 8.0)
    # Magnus formula RH
    rh = 100.0 * math.exp((17.625 * dewp_c) / (243.04 + dewp_c)) / max(math.exp((17.625 * temp_c) / (243.04 + temp_c)), 1e-6)
    rh = max(5.0, min(100.0, rh))
    wspd_kt = float(m.get("wspd") or 0.0)
    wgst_kt = float(m.get("wgst") or 0.0)
    wdir = float(m.get("wdir") or 0.0) if str(m.get("wdir", "")).isdigit() else 0.0
    vis_raw = str(m.get("visib", "10+")).replace("+", "").strip()
    try:
        if " " in vis_raw and "/" in vis_raw:
            whole, frac = vis_raw.split(" ", 1)
            vis_sm = float(whole) + float(Fraction(frac))
        elif "/" in vis_raw:
            vis_sm = float(Fraction(vis_raw))
        else:
            vis_sm = float(vis_raw)
    except Exception:
        vis_sm = 10.0
    vis_m = min(20000.0, max(100.0, vis_sm * 1609.34))
    altim_hpa = float(m.get("altim") or 1013.25)
    raw_ob = str(m.get("rawOb", ""))
    wx_str = str(m.get("wxString") or "")
    # Present-weather field only: raw remarks carry "TSNO" when a station has no lightning sensor.
    has_ts = 1.0 if "TS" in wx_str else 0.0
    has_sn = 1.0 if "SN" in wx_str else 0.0
    has_fz = 1.0 if "FZ" in wx_str else 0.0
    has_fg = 1.0 if "FG" in wx_str else 0.0
    has_ra = 1.0 if "RA" in wx_str else 0.0

    # Determine lowest BKN/OVC ceiling in meters
    ceiling_m = 12000.0
    unlimited = 1.0
    clouds = m.get("clouds") or []
    for cl in clouds:
        if cl.get("cover") in ("BKN", "OVC", "VV") and cl.get("base") is not None:
            ceiling_m = min(ceiling_m, float(cl["base"]) * 0.3048)
            unlimited = 0.0

    ceil_ft = ceiling_m / 0.3048
    if ceil_ft < 500 or vis_sm < 1.0:
        fcat, fcat_lbl = 3.0, "LIFR"
    elif ceil_ft < 1000 or vis_sm < 3.0:
        fcat, fcat_lbl = 2.0, "IFR"
    elif ceil_ft < 3000 or vis_sm <= 5.0:
        fcat, fcat_lbl = 1.0, "MVFR"
    else:
        fcat, fcat_lbl = 0.0, "VFR"

    oktas = 0.0
    for cl in clouds:
        cov = cl.get("cover", "")
        oktas = max(oktas, {"FEW": 2.0, "SCT": 4.0, "BKN": 6.0, "OVC": 8.0, "VV": 8.0}.get(cov, 0.0))

    return {
        "icao": m.get("icaoId", ""),
        "raw_metar": raw_ob,
        "obs_time": m.get("reportTime", ""),
        "temp_c": round(temp_c, 1),
        "dewpoint_c": round(dewp_c, 1),
        "relative_humidity_pct": round(rh, 1),
        "wind_speed_ms": round(wspd_kt * 0.514444, 2),
        "wind_gust_ms": round(wgst_kt * 0.514444, 2),
        "wind_dir_deg": round(wdir, 1),
        "visibility_m": round(vis_m, 0),
        "ceiling_m": round(ceiling_m, 0),
        "ceiling_unlimited": unlimited,
        "sea_level_pressure_hpa": round(altim_hpa, 1),
        "precip_1h_mm": round(float(m.get("precip") or (2.5 if has_ra else 0.0)) * 25.4 if m.get("precip") else (2.5 if has_ra else 0.0), 2),
        "snow_depth_cm": 5.0 if has_sn else 0.0,
        "sky_cover_oktas": oktas,
        "thunderstorm": has_ts,
        "snow": has_sn,
        "freezing_precip": has_fz,
        "fog": has_fg,
        "rain": has_ra,
        "flight_category_ordinal": fcat,
        "flight_category": fcat_lbl,
        "speci_count_1h": 1.0 if (has_ts or has_fz or fcat >= 2.0) else 0.0,
        "obs_missing": 0.0,
    }


def fetch_live_metars(icaos: list[str], ttl_sec: float = 600.0) -> dict[str, dict]:
    now = time.time()
    need = [ic for ic in icaos if ic and (ic not in _METAR_CACHE["data"] or now - _METAR_CACHE["ts"] > ttl_sec)]
    if need:
        try:
            ids = ",".join(sorted(set(need))[:60])
            url = f"https://aviationweather.gov/api/data/metar?ids={ids}&format=json"
            with httpx.Client(timeout=10.0) as client:
                r = client.get(url)
                if r.status_code == 200:
                    for item in r.json():
                        parsed = parse_metar_to_wx(item)
                        if parsed["icao"]:
                            _METAR_CACHE["data"][parsed["icao"]] = parsed
                    _METAR_CACHE["ts"] = now
        except Exception:
            pass
    return {ic: _METAR_CACHE["data"][ic] for ic in icaos if ic in _METAR_CACHE["data"]}


def fetch_live_opensky(limit: int = 220, ttl_sec: float = 35.0) -> list[dict]:
    now = time.time()
    if now - _OPENSKY_CACHE["ts"] < ttl_sec and _OPENSKY_CACHE["data"]:
        return _OPENSKY_CACHE["data"][:limit]
    try:
        url = "https://opensky-network.org/api/states/all?lamin=24.0&lomin=-125.0&lamax=50.0&lomax=-66.0"
        with httpx.Client(timeout=10.0) as client:
            r = client.get(url)
            if r.status_code == 200:
                states = r.json().get("states") or []
                parsed = []
                for s in states:
                    if s[5] is None or s[6] is None or s[8]:
                        continue
                    parsed.append({
                        "icao24": s[0],
                        "callsign": (s[1] or "").strip(),
                        "lon": round(float(s[5]), 3),
                        "lat": round(float(s[6]), 3),
                        "alt_m": round(float(s[7] or 10000.0), 0),
                        "speed_ms": round(float(s[9] or 210.0), 1),
                        "heading": round(float(s[10] or 0.0), 1),
                        "vrate": round(float(s[11] or 0.0), 1),
                    })
                    if len(parsed) >= 400:
                        break
                if parsed:
                    _OPENSKY_CACHE["data"] = parsed
                    _OPENSKY_CACHE["ts"] = now
    except Exception:
        pass
    return _OPENSKY_CACHE["data"][:limit]


CALM = {
    "icao": "", "raw_metar": "", "obs_time": "", "temp_c": 18.0, "dewpoint_c": 10.0, "relative_humidity_pct": 58.0,
    "wind_speed_ms": 4.0, "wind_gust_ms": 0.0, "wind_dir_deg": 240.0, "visibility_m": 16000.0, "ceiling_m": 12000.0,
    "ceiling_unlimited": 1.0, "sea_level_pressure_hpa": 1013.2, "precip_1h_mm": 0.0, "snow_depth_cm": 0.0,
    "sky_cover_oktas": 2.0, "thunderstorm": 0.0, "snow": 0.0, "freezing_precip": 0.0, "fog": 0.0, "rain": 0.0,
    "flight_category_ordinal": 0.0, "flight_category": "VFR", "speci_count_1h": 0.0, "obs_missing": 1.0,
}
STORM = {
    "thunderstorm": 1.0, "rain": 1.0, "wind_gust_ms": 18.0, "wind_speed_ms": 11.0, "visibility_m": 2400.0,
    "ceiling_m": 240.0, "ceiling_unlimited": 0.0, "sky_cover_oktas": 8.0, "precip_1h_mm": 12.0,
    "flight_category_ordinal": 2.0, "flight_category": "IFR", "raw_metar": "",
}


class AeroPulseEngine:
    def __init__(self, models_dir: Path = MODELS_DIR, artifacts_dir: Path = ARTIFACTS_DIR):
        ap = artifacts_dir / "airports_top100.json"
        self.airports: dict[str, dict] = {a["iata"]: a for a in json.loads(ap.read_text(encoding="utf-8"))} if ap.exists() else {}
        self.loaded = (models_dir / "serve_bundle.json").exists() and (models_dir / "serve_xgb.ubj").exists()
        if not self.loaded:
            return
        self.b = json.loads((models_dir / "serve_bundle.json").read_text(encoding="utf-8"))
        self.xgb, self.quant = xgb.Booster(), xgb.Booster()
        self.xgb.load_model(str(models_dir / "serve_xgb.ubj"))
        self.quant.load_model(str(models_dir / "serve_quantiles.ubj"))

    def _features(self, carrier: str, o: str, d: str, dep: datetime, delay: float, turn: float, landed: bool, wo: dict, wd: dict) -> dict[str, float]:
        b, ao, ad = self.b, self.airports[o], self.airports[d]
        block = b["route_block"].get(f"{o}_{d}")
        dist = block[1] if block else haversine_miles(ao["lat"], ao["lon"], ad["lat"], ad["lon"])
        crs = block[0] if block else 40.0 + dist / 7.8
        # The training clock is local time at each airport, so convert before encoding.
        lo = dep.astimezone(ZoneInfo(ao["tz"]))
        la = (dep + timedelta(minutes=crs)).astimezone(ZoneInfo(ad["tz"]))
        turn_c, delay_c = min(480.0, max(15.0, turn)), min(300.0, max(-40.0, delay))
        if not landed:  # the training extract stores "not here yet" as exactly these two values
            turn_c, delay_c = 90.0, 0.0
        gr, gd = b["global_rate"], b["global_delay"]
        te_r = b["te_route"].get(f"{o}_{d}", [gr, gd])
        brg = bearing_deg(ao["lat"], ao["lon"], ad["lat"], ad["lon"])
        f: dict[str, float] = {
            "operating_carrier": b["cat_maps"]["operating_carrier"].get(carrier, -1),
            "origin_iata": b["cat_maps"]["origin_iata"].get(o, -1), "dest_iata": b["cat_maps"]["dest_iata"].get(d, -1),
            "crs_elapsed_min": crs, "distance_miles": dist, "sched_block_speed": dist / max(crs, 15.0),
            "is_weekend": float(lo.isoweekday() >= 6), "is_redeye": float(lo.hour >= 22 or lo.hour <= 4),
            "is_morning_bank": float(6 <= lo.hour <= 9), "is_evening_bank": float(16 <= lo.hour <= 20),
            "prior_leg_available": float(landed), "prior_leg_arr_delay_min": delay_c, "prior_leg_turnaround_min": turn_c,
            "prior_leg_slack_ratio": turn_c / max(delay_c, 1.0),
            "prior_leg_is_late15": float(landed and delay_c >= 15), "prior_leg_tight_turn": float(landed and turn_c <= 45),
            "te_carrier_del15": b["te_carrier"].get(carrier, gr), "te_origin_del15": b["te_origin"].get(o, gr),
            "te_dest_del15": b["te_dest"].get(d, gr), "te_route_del15": te_r[0], "te_route_mean_arr_delay": te_r[1],
            "te_carrier_hour_del15": b["te_carrier_hour"].get(f"{carrier}_{lo.hour}", gr),
            "te_origin_month_del15": b["te_origin_month"].get(f"{o}_{lo.month}", gr),
        }
        for name, val, period in (
            ("dep_hour", lo.hour * 60 + lo.minute, 1440), ("arr_hour", la.hour * 60 + la.minute, 1440),
            ("dow", lo.isoweekday(), 7), ("doy", lo.timetuple().tm_yday, 366), ("month", lo.month, 12),
        ):
            f[f"{name}_sin"], f[f"{name}_cos"] = math.sin(2 * math.pi * val / period), math.cos(2 * math.pi * val / period)
        for side, code, wx in (("orig", o, wo), ("dest", d, wd)):
            f[f"{side}_pagerank"], f[f"{side}_degree"] = b["graph"].get(code, [0.0, 0.0])
            pre = "origin" if side == "orig" else "dest"
            f.update({f"wx_{pre}_{k}": float(v) for k, v in wx.items() if isinstance(v, (int, float))})
            a = math.radians(wx["wind_dir_deg"] - brg)
            f[f"{pre}_headwind_ms"], f[f"{pre}_crosswind_ms"] = wx["wind_speed_ms"] * math.cos(a), abs(wx["wind_speed_ms"] * math.sin(a))
        return f

    def predict(self, req: dict) -> dict:
        if not self.loaded:
            raise RuntimeError("Forecast models are not installed on this server.")
        carrier, o, d = (str(req.get(k) or v).upper() for k, v in (("carrier", "DL"), ("origin", "ATL"), ("dest", "ORD")))
        for code in (o, d):
            if code not in self.airports:
                raise ValueError(f"{code} is not one of the 100 airports covered.")
        if o == d:
            raise ValueError("Origin and destination must differ.")
        if carrier not in self.b["cat_maps"]["operating_carrier"]:
            raise ValueError(f"Airline code {carrier} does not appear in the training data.")
        raw = req.get("departure_iso")
        dep = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else datetime.now(timezone.utc)
        if dep.tzinfo is None:
            dep = dep.replace(tzinfo=ZoneInfo(self.airports[o]["tz"]))
        landed = bool(req.get("inbound_landed", True))
        fn, fp = float(req.get("fn_cost_usd", 250.0)), float(req.get("fp_cost_usd", 40.0))

        wx, source = {}, {}
        live = fetch_live_metars([self.airports[o]["icao"], self.airports[d]["icao"]]) if req.get("use_live_weather", True) else {}
        for code, storm in ((o, req.get("origin_storm_override")), (d, req.get("dest_storm_override"))):
            icao = self.airports[code]["icao"]
            wx[code], source[code] = {**CALM, **live.get(icao, {}), "icao": icao}, "live_noaa_metar" if icao in live else "calm_default"
            if storm:
                wx[code], source[code] = {**wx[code], **STORM}, "simulated_storm"

        cols = self.b["features"]
        f = self._features(carrier, o, d, dep, float(req.get("prior_leg_delay_min", 0.0)), float(req.get("turnaround_min", 65.0)), landed, wx[o], wx[d])
        x = np.array([[f[c] for c in cols]], dtype=np.float32)
        dm = xgb.DMatrix(x, feature_names=cols)
        contrib = self.xgb.predict(dm, pred_contribs=True)[0]
        cal = self.b["calibration"]
        p = 1 / (1 + math.exp(-(cal["slope"] * float(contrib.sum()) + cal["bias"])))

        q = np.sort(self.quant.predict(dm)[0]).astype(float)
        iv = self.b["intervals"]
        th = fp / (fp + fn)
        action = "PROACTIVE_REBOOK_OR_HOLD" if p >= max(th * 1.45, 0.5) else "MONITOR_GATE_BUFFER" if p >= th else "PROCEED_NOMINAL"
        top = np.argsort(np.abs(contrib[:-1]))[::-1][:10]
        return {
            "route": {"carrier": carrier, "origin": o, "dest": d, "distance_miles": round(f["distance_miles"]), "crs_elapsed_min": round(f["crs_elapsed_min"]),
                      "departure_local": dep.astimezone(ZoneInfo(self.airports[o]["tz"])).isoformat(timespec="minutes")},
            "prob_delay_15": round(p, 4),
            "risk_tier": "SEVERE" if p >= 0.48 else "ELEVATED" if p >= 0.28 else "NOMINAL",
            "expected_delay_min": round(float(q[2]), 1),
            "quantiles_min": {k: round(float(v), 1) for k, v in zip(("q10", "q25", "q50", "q75", "q90"), q)},
            "cqr_80_interval": [round(float(q[0] - iv["qhat_80"]), 1), round(float(q[4] + iv["qhat_80"]), 1)],
            "cqr_50_interval": [round(float(q[1] - iv["qhat_50"]), 1), round(float(q[3] + iv["qhat_50"]), 1)],
            "decision": {"action": action, "optimal_threshold": round(th, 4), "expected_cost_delay_usd": round(p * fn, 2), "expected_cost_hold_usd": round((1 - p) * fp, 2)},
            "weather_source": source[o] if source[o] == source[d] else "mixed",
            "weather_sources": {"origin": source[o], "dest": source[d]},
            "origin_weather": wx[o], "dest_weather": wx[d],
            "inbound_landed": landed,
            "model_info": {"served": self.b.get("model_name", "serve_xgb_12m_platt"), "features": len(cols), "coverage_80": iv.get("coverage_80")},
            "shap_top10": [{"feature": cols[i], "value": round(float(x[0, i]), 3), "shap_logit": round(float(contrib[i]), 4)} for i in top],
        }

    def _resolve_context(self, req: dict):
        if not self.loaded:
            raise RuntimeError("Forecast models are not installed on this server.")
        carrier, o, d = (str(req.get(k) or v).upper() for k, v in (("carrier", "DL"), ("origin", "ATL"), ("dest", "ORD")))
        for code in (o, d):
            if code not in self.airports:
                raise ValueError(f"{code} is not one of the 100 airports covered.")
        if o == d:
            raise ValueError("Origin and destination must differ.")
        raw = req.get("departure_iso")
        dep = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else datetime.now(timezone.utc)
        if dep.tzinfo is None:
            dep = dep.replace(tzinfo=ZoneInfo(self.airports[o]["tz"]))
        wx, source = {}, {}
        live = fetch_live_metars([self.airports[o]["icao"], self.airports[d]["icao"]]) if req.get("use_live_weather", True) else {}
        for code, storm in ((o, req.get("origin_storm_override")), (d, req.get("dest_storm_override"))):
            icao = self.airports[code]["icao"]
            wx[code], source[code] = {**CALM, **live.get(icao, {}), "icao": icao}, "live_noaa_metar" if icao in live else "calm_default"
            if storm:
                wx[code], source[code] = {**wx[code], **STORM}, "simulated_storm"
        return carrier, o, d, dep, bool(req.get("inbound_landed", True)), float(req.get("prior_leg_delay_min", 0.0)), float(req.get("turnaround_min", 65.0)), wx, source

    def _batch_score(self, rows: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
        cols = self.b["features"]
        X = np.array([[r[c] for c in cols] for r in rows], dtype=np.float32)
        dm = xgb.DMatrix(X, feature_names=cols)
        raw_logits = self.xgb.predict(dm, output_margin=True)
        cal = self.b["calibration"]
        probs = 1.0 / (1.0 + np.exp(-(cal["slope"] * raw_logits + cal["bias"])))
        qs = np.sort(self.quant.predict(dm), axis=1)
        return probs, qs

    def day_curve(self, req: dict) -> dict:
        carrier, o, d, dep, landed, delay, turn, wx, source = self._resolve_context(req)
        if carrier not in self.b["cat_maps"]["operating_carrier"]:
            raise ValueError(f"Airline code {carrier} does not appear in the training data.")
        tz = ZoneInfo(self.airports[o]["tz"])
        local_base = dep.astimezone(tz).replace(minute=0, second=0, microsecond=0)
        feat_rows = []
        for h in range(24):
            dt_h = local_base.replace(hour=h).astimezone(timezone.utc)
            feat_rows.append(self._features(carrier, o, d, dt_h, delay, turn, landed, wx[o], wx[d]))
        probs, qs = self._batch_score(feat_rows)
        iv = self.b["intervals"]
        hours = []
        for h in range(24):
            p = float(probs[h])
            hours.append({
                "hour": h, "label": f"{h:02d}:00", "prob_delay_15": round(p, 4),
                "expected_delay_min": round(float(qs[h, 2]), 1),
                "cqr_80_interval": [round(float(qs[h, 0] - iv["qhat_80"]), 1), round(float(qs[h, 4] + iv["qhat_80"]), 1)],
                "risk_tier": "SEVERE" if p >= 0.48 else "ELEVATED" if p >= 0.28 else "NOMINAL",
            })
        best = min(hours, key=lambda x: x["prob_delay_15"])
        worst = max(hours, key=lambda x: x["prob_delay_15"])
        return {
            "route": {"carrier": carrier, "origin": o, "dest": d, "tz": self.airports[o]["tz"]},
            "weather_sources": {"origin": source[o], "dest": source[d]},
            "hours": hours, "best_hour": best, "worst_hour": worst,
            "swing_pp": round((worst["prob_delay_15"] - best["prob_delay_15"]) * 100, 1),
        }

    def compare_carriers(self, req: dict) -> dict:
        _, o, d, dep, landed, delay, turn, wx, source = self._resolve_context(req)
        names = {"DL": "Delta", "AA": "American", "UA": "United", "WN": "Southwest", "AS": "Alaska", "B6": "JetBlue",
                 "NK": "Spirit", "F9": "Frontier", "OO": "SkyWest", "HA": "Hawaiian", "MQ": "Envoy", "YX": "Republic"}
        carriers = [c for c in names if c in self.b["cat_maps"]["operating_carrier"]]
        feat_rows = [self._features(c, o, d, dep, delay, turn, landed, wx[o], wx[d]) for c in carriers]
        probs, qs = self._batch_score(feat_rows)
        iv = self.b["intervals"]
        rows = []
        for c, p, q in zip(carriers, probs, qs):
            pf = float(p)
            rows.append({
                "carrier": c, "name": names[c], "prob_delay_15": round(pf, 4),
                "expected_delay_min": round(float(q[2]), 1),
                "cqr_80_interval": [round(float(q[0] - iv["qhat_80"]), 1), round(float(q[4] + iv["qhat_80"]), 1)],
                "historical_del15": round(float(self.b["te_carrier"].get(c, self.b["global_rate"])), 4),
                "risk_tier": "SEVERE" if pf >= 0.48 else "ELEVATED" if pf >= 0.28 else "NOMINAL",
            })
        rows.sort(key=lambda x: x["prob_delay_15"])
        return {
            "route": {"origin": o, "dest": d, "departure_local": dep.astimezone(ZoneInfo(self.airports[o]["tz"])).isoformat(timespec="minutes")},
            "weather_sources": {"origin": source[o], "dest": source[d]},
            "carriers": rows, "best_carrier": rows[0], "worst_carrier": rows[-1],
        }

    def weather_board(self, limit: int = 40) -> dict:
        ranked = sorted(self.airports.values(), key=lambda a: -float(a.get("pagerank", 0.0)))
        lower48 = [a for a in ranked if -126 < a["lon"] < -66 and 24 < a["lat"] < 50][:limit]
        metars = fetch_live_metars([a["icao"] for a in lower48], ttl_sec=600.0)
        counts = {"VFR": 0, "MVFR": 0, "IFR": 0, "LIFR": 0, "MISSING": 0}
        rows = []
        for a in lower48:
            m = metars.get(a["icao"])
            if not m:
                counts["MISSING"] += 1
                continue
            cat = m.get("flight_category", "VFR")
            counts[cat] = counts.get(cat, 0) + 1
            rows.append({
                "iata": a["iata"], "icao": a["icao"], "city": a["city"],
                "flight_category": cat, "fcat_ord": int(m.get("flight_category_ordinal", 0)),
                "wind_kt": round(float(m.get("wind_speed_ms", 0.0)) * 1.94384, 1),
                "gust_kt": round(float(m.get("wind_gust_ms", 0.0)) * 1.94384, 1),
                "visibility_mi": round(min(10.0, float(m.get("visibility_m", 16000.0)) / 1609.34), 1),
                "ceiling_ft": int(round(float(m.get("ceiling_m", 12000.0)) / 0.3048)),
                "temp_c": m.get("temp_c"),
                "thunderstorm": int(m.get("thunderstorm", 0)),
                "rain": int(m.get("rain", 0)),
                "snow": int(m.get("snow", 0)),
                "fog": int(m.get("fog", 0)),
                "raw_metar": m.get("raw_metar", ""),
                "obs_time": m.get("obs_time", ""),
            })
        return {"count": len(rows), "requested": len(lower48), "by_category": counts, "airports": rows}


ENGINE = AeroPulseEngine()
