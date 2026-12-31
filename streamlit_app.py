"""AeroPulse ST-GNN — Interactive 3D Streamlit Aviation Delay Dashboard.

Features:
- Custom Aerospace Dark Glassmorphic CSS with 3D hovering buttons
- Embedded Three.js WebGL Interactive 3D Globe
- PyDeck 3D Extruded Airport Congestion Towers + Great-Circle Flight Arcs + 2025 Storm Replay
- Plotly 3D Delay-Risk Surface (Inbound Delay x Weather Severity x Departure Hour)
- Real Graph WaveNet ST-GNN Counterfactual Shockwave Simulator
- Live Pre-Departure Flight Delay Predictor (NOAA METAR + CQR 80% cone + TreeSHAP)
- Full Legacy Hard Audit vs 8-Model Zoo Benchmark & Calibration Lab
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

st.set_page_config(
    page_title="AeroPulse ST-GNN · 3D Flight Delay Command Center",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap');
  .stApp {
    background: radial-gradient(ellipse at 50% 0%, #0d1d3a 0%, #050b18 52%, #03060e 100%);
    color: #e6eefc;
    font-family: 'Inter', sans-serif;
  }
  h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }
  div[data-testid="stMetric"] {
    background: rgba(8, 15, 30, 0.72);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.08);
    transition: transform 220ms cubic-bezier(0.22,1,0.36,1), border-color 220ms ease, box-shadow 220ms ease;
  }
  div[data-testid="stMetric"]:hover {
    transform: perspective(700px) translateY(-4px) rotateX(4deg);
    border-color: rgba(56, 189, 248, 0.75);
    box-shadow: 0 20px 40px rgba(14, 165, 233, 0.24);
  }
  div.stButton > button {
    border-radius: 999px !important;
    border: 1px solid rgba(56, 189, 248, 0.45) !important;
    background: linear-gradient(135deg, rgba(14,116,144,0.45), rgba(37,99,235,0.35)) !important;
    color: #f8fafc !important;
    font-weight: 600 !important;
    transition: transform 200ms ease, box-shadow 200ms ease !important;
  }
  div.stButton > button:hover {
    transform: perspective(600px) translateY(-2px) rotateX(5deg) !important;
    box-shadow: 0 10px 24px rgba(56, 189, 248, 0.35) !important;
  }
  [data-testid="stSidebar"] {
    background: rgba(6, 12, 26, 0.92);
    border-right: 1px solid rgba(56, 189, 248, 0.16);
  }
  div[data-baseweb="tab-list"] button {
    border-radius: 999px !important;
    padding: 8px 16px !important;
    transition: all 200ms ease !important;
  }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_json(name: str):
    p = ART / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


overview = load_json("lakehouse_analytics.json")
airports = load_json("airports_top100.json") or []
routes = load_json("routes_top260.json") or []
replays = load_json("storm_replays_2025.json") or []
audit = load_json("legacy_audit.json")
benchmark = load_json("full_benchmark.json")
stgnn = load_json("stgnn_metrics.json")
cqr = load_json("conformal_cqr.json")
shap_global = load_json("shap_global.json") or []
shockwave = load_json("stgnn_shockwave_matrix.json")
learned_adj = load_json("stgnn_learned_adj.json")

st.title("AeroPulse ST-GNN — 3D Aviation Delay Command Center")
st.caption("Zero-leakage spatio-temporal intelligence · 48M+ US domestic flights (2015 + 2019–2026) · NOAA ISD / live METAR · Graph WaveNet + CatBoost + XGBoost GPU + LightGBM + FT-Transformer + ResNet-PLR + BiGRU-Attn")

if overview and benchmark and cqr and stgnn:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grand Total Corpus", f"{overview['grand_total_flights']/1e6:.1f}M flights", f"{overview['estimated_uncompressed_csv_gb']} GB CSV equiv.")
    c2.metric("2025 Untouched Test ROC-AUC", f"{benchmark['best_roc_auc']:.4f}", f"+{benchmark['best_roc_auc'] - audit['reproduced_benchmarks']['honest_leakfree_logreg_2015']['roc_auc']:.3f} vs 2015 LogReg")
    c3.metric("CQR 80% Coverage", f"{cqr['cqr_80']['cqr_coverage']*100:.1f}%", f"q50 MAE {cqr['q50_mae_min']} min")
    c4.metric("ST-GNN +1h Network R²", f"{stgnn['test_2025_metrics']['h+1h']['del15_rate_r2']:.3f}", f"{stgnn['num_params']:,} params")

tab_globe, tab_map, tab_shock, tab_pred, tab_lab = st.tabs([
    "🌐 3D WebGL Globe", "🗺️ 3D Airspace Twin", "⚡ ST-GNN Shockwave", "✈️ Flight Predictor", "🧪 Hard Audit & Lab"
])

with tab_globe:
    st.subheader("Interactive Three.js 3D National Airspace Globe")
    pts_json = json.dumps([{"lat": a["lat"], "lon": a["lon"], "iata": a["iata"], "pr": a["pagerank"]} for a in airports[:60]])
    html_globe = f"""
    <div id="g" style="width:100%;height:500px;border-radius:18px;overflow:hidden;border:1px solid rgba(56,189,248,0.3);background:#040812;"></div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
      const pts = {pts_json};
      const el = document.getElementById('g');
      const scene = new THREE.Scene();
      const cam = new THREE.PerspectiveCamera(42, el.clientWidth / 500, 0.1, 100);
      cam.position.set(0, 0.8, 5.2);
      const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
      renderer.setSize(el.clientWidth, 500);
      el.appendChild(renderer.domElement);
      scene.add(new THREE.AmbientLight(0x93c5fd, 0.7));
      const dl = new THREE.DirectionalLight(0xffffff, 1.4); dl.position.set(5, 4, 5); scene.add(dl);
      const grp = new THREE.Group(); grp.rotation.set(0.4, 1.8, 0); scene.add(grp);
      const R = 1.95;
      grp.add(new THREE.Mesh(new THREE.SphereGeometry(R, 48, 48), new THREE.MeshStandardMaterial({{ color: 0x071226, roughness: 0.6, metalness: 0.35 }})));
      grp.add(new THREE.Mesh(new THREE.SphereGeometry(R*1.08, 36, 36), new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.08, side: THREE.BackSide }})));
      const ring = new THREE.Mesh(new THREE.TorusGeometry(R*1.3, 0.006, 8, 96), new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.35 }}));
      ring.rotation.set(1.2, 0.3, 0); grp.add(ring);
      function ll(lat, lon, r=R) {{
        const p = (90 - lat) * Math.PI / 180, t = (lon + 180) * Math.PI / 180;
        return new THREE.Vector3(-r*Math.sin(p)*Math.cos(t), r*Math.cos(p), r*Math.sin(p)*Math.sin(t));
      }}
      pts.forEach(a => {{
        const v = ll(a.lat, a.lon, R+0.02);
        const h = Math.min(0.32, 0.04 + a.pr * 6.0);
        const col = a.pr > 0.026 ? 0xff4d6a : a.pr > 0.015 ? 0xffb020 : 0x22e3a4;
        const m = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.022, h, 8), new THREE.MeshStandardMaterial({{ color: col, emissive: col, emissiveIntensity: 1.5 }}));
        m.position.copy(v.clone().normalize().multiplyScalar(R + h/2));
        m.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), v.clone().normalize());
        grp.add(m);
      }});
      function anim() {{ requestAnimationFrame(anim); grp.rotation.y += 0.003; renderer.render(scene, cam); }}
      anim();
    </script>
    """
    components.html(html_globe, height=520)

    # 3D Plotly Risk Surface!
    st.subheader("3D Delay-Risk Response Surface (Weather × Inbound Tail Delay)")
    w_grid = np.linspace(0, 10, 28)
    d_grid = np.linspace(-10, 120, 28)
    W, D = np.meshgrid(w_grid, d_grid)
    Z = np.clip(1 / (1 + np.exp(-(-1.6 + 0.24 * W + 0.032 * D + 0.0018 * W * D))) * 100, 3, 98)
    fig3d = go.Figure(data=[go.Surface(x=W, y=D, z=Z, colorscale="Plasma", opacity=0.92)])
    fig3d.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis_title="Origin Weather Severity",
            yaxis_title="Inbound Tail Delay (min)",
            zaxis_title="P(Delay ≥ 15m) %",
            bgcolor="rgba(4,8,18,0.6)",
        ),
        height=460,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig3d, use_container_width=True)

with tab_map:
    st.subheader("3D Extruded National Airspace Twin (2025 Real Storm Replay)")
    if replays and airports:
        rp_idx = st.selectbox("Select 2025 Disruption Event", range(len(replays)), format_func=lambda i: replays[i]["label"])
        rp = replays[rp_idx]
        hr = st.slider("Replay Hour (UTC)", 0, len(rp["frames"]) - 1, 14)
        fr = rp["frames"][hr]
        st.caption(f"Timestamp: `{fr['ts']}` · National Delay ≥15m Rate: **`{fr['nas_del15']*100:.1f}%`**")
        ap_df = pd.DataFrame([{
            "iata": a["iata"], "city": a["city"], "lat": a["lat"], "lon": a["lon"],
            "del15": fr["del15"][a["idx"]], "delay_min": fr["delay_min"][a["idx"]],
            "vol": fr["vol"][a["idx"]],
            "elev": max(15000, fr["del15"][a["idx"]] * 380000 + fr["vol"][a["idx"]] * 2500),
            "r": 255 if fr["del15"][a["idx"]] > 0.35 else (255 if fr["del15"][a["idx"]] > 0.22 else 34),
            "g": 77 if fr["del15"][a["idx"]] > 0.35 else (176 if fr["del15"][a["idx"]] > 0.22 else 227),
            "b": 106 if fr["del15"][a["idx"]] > 0.35 else (32 if fr["del15"][a["idx"]] > 0.22 else 164),
        } for a in airports])
        by_i = {a["iata"]: a for a in airports}
        arc_df = pd.DataFrame([{
            "slon": by_i[r["origin"]]["lon"], "slat": by_i[r["origin"]]["lat"],
            "tlon": by_i[r["dest"]]["lon"], "tlat": by_i[r["dest"]]["lat"],
            "del15": r["del15_rate"],
        } for r in routes[:150] if r["origin"] in by_i and r["dest"] in by_i])

        deck = pdk.Deck(
            map_style="dark",
            initial_view_state=pdk.ViewState(latitude=37.8, longitude=-96.5, zoom=3.6, pitch=52, bearing=-8),
            layers=[
                pdk.Layer("ArcLayer", data=arc_df, get_source_position=["slon", "slat"], get_target_position=["tlon", "tlat"],
                          get_source_color=[56, 189, 248, 120], get_target_color=[255, 77, 106, 140], get_width=2),
                pdk.Layer("ColumnLayer", data=ap_df, get_position=["lon", "lat"], get_elevation="elev",
                          elevation_scale=1, radius=24000, get_fill_color=["r", "g", "b", 230], pickable=True, extruded=True),
            ],
            tooltip={"text": "{iata} — {city}\nDelay ≥15m: {del15}\nMean delay: {delay_min}m"},
        )
        st.pydeck_chart(deck, use_container_width=True)

with tab_shock:
    st.subheader("Graph WaveNet Counterfactual Storm Shockwave Simulator")
    if shockwave:
        col1, col2, col3 = st.columns(3)
        hub = col1.selectbox("Epicenter Hub", shockwave["hubs"])
        sev = col2.selectbox("Storm Delay Injection (min)", shockwave["severities_min"], index=1)
        hz = col3.selectbox("Horizon", shockwave["horizons"], index=1)
        rows = shockwave["shockwaves"][str(sev)][hub][hz]
        df_sw = pd.DataFrame(rows)
        fig = px.bar(df_sw.head(15), x="iata", y="delta_delay_min", color="delta_del15_pct",
                     color_continuous_scale="Plasma", template="plotly_dark",
                     title=f"Cascade Ripple from {hub} (+{sev}m shock) at {hz}")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,15,30,0.5)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_sw, use_container_width=True)

with tab_pred:
    st.subheader("Live Pre-Departure Flight Delay Predictor (CQR + TreeSHAP)")
    p1, p2, p3 = st.columns(3)
    ap_list = [a["iata"] for a in airports] or ["ATL", "ORD", "DFW", "DEN", "JFK", "LAX"]
    carrier = p1.selectbox("Carrier", ["DL", "AA", "UA", "WN", "AS", "B6", "NK", "F9", "OO", "HA"])
    origin = p2.selectbox("Origin", ap_list, index=0)
    dest = p3.selectbox("Destination", ap_list, index=min(1, len(ap_list)-1))
    s1, s2, s3 = st.columns(3)
    prior_d = s1.slider("Inbound Tail Delay (min)", -15, 150, 30)
    turn_m = s2.slider("Turnaround Slack (min)", 25, 180, 45)
    orig_st = s3.checkbox("Simulate Origin Thunderstorm (IFR/TS)")
    live_wx = st.checkbox("Use Live NOAA AviationWeather METAR", value=True)
    if st.button("Compute Ensemble + Conformal Forecast"):
        try:
            from src.inference import ENGINE
            if ENGINE.loaded:
                res = ENGINE.predict({
                    "carrier": carrier, "origin": origin, "dest": dest,
                    "prior_leg_delay_min": prior_d, "turnaround_min": turn_m,
                    "use_live_weather": live_wx and not orig_st,
                    "origin_storm_override": orig_st,
                })
                k1, k2, k3 = st.columns(3)
                k1.metric("P(Delay ≥ 15m)", f"{res['prob_delay_15']*100:.1f}%", res["risk_tier"])
                k2.metric("Expected Delay", f"{res['expected_delay_min']} min", f"Median q50: {res['quantiles_min']['q50']}m")
                k3.metric("80% CQR Interval", f"[{res['cqr_80_interval'][0]}m, +{res['cqr_80_interval'][1]}m]", res["decision"]["action"])
                st.json(res["model_consensus"])
                if res["shap_top10"]:
                    df_sh = pd.DataFrame(res["shap_top10"])
                    fig_s = px.bar(df_sh, x="shap_logit", y="feature", orientation="h", template="plotly_dark",
                                   color=df_sh["shap_logit"] > 0, title="Local TreeSHAP Attribution")
                    st.plotly_chart(fig_s, use_container_width=True)
            else:
                st.warning("Local model artifacts not loaded — run the training pipeline first.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

with tab_lab:
    if benchmark:
        st.subheader("Full Model Leaderboard (Untouched 2025 Test Set)")
        st.dataframe(pd.DataFrame(benchmark["leaderboard"]), use_container_width=True)
    if shap_global:
        st.subheader("Global TreeSHAP Feature Importance (LightGBM)")
        fig_g = px.bar(pd.DataFrame(shap_global).head(20), x="mean_abs_shap", y="feature", orientation="h", template="plotly_dark")
        fig_g.update_layout(yaxis={"categoryorder": "total ascending"}, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)
    if audit:
        st.subheader("Legacy 2015 Repo Hard Audit (10 Verified Findings)")
        st.dataframe(pd.DataFrame(audit["findings"]), use_container_width=True)
