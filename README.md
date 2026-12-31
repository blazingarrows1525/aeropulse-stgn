<p align="center">
  <img src="docs/assets/hero_banner.png" alt="AeroPulse ST-GNN — Spatio-Temporal Flight Delay Intelligence" width="100%" />
</p>

<p align="center">
  <a href="https://aeropulse-stgnn.vercel.app"><strong>Launch Live 3D Dashboard</strong></a> &nbsp;|&nbsp;
  <a href="#live-3d-studio-tour">3D Views</a> &nbsp;|&nbsp;
  <a href="#graphify-codebase--dependency-network">Graphify Network</a> &nbsp;|&nbsp;
  <a href="#hard-audit--2025-test-leaderboard">Hard Audit &amp; Benchmarks</a> &nbsp;|&nbsp;
  <a href="#graph-wavenet-st-gnn--counterfactual-shockwaves">Shockwave Lab</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Flights_Indexed-54.46M-111922?style=flat-square" alt="54.46M flights" />
  <img src="https://img.shields.io/badge/2025_Test_ROC--AUC-0.8638-D9481E?style=flat-square" alt="ROC-AUC 0.8638" />
  <img src="https://img.shields.io/badge/ST--GNN_Lift-%2B0.0080_AUC-1F6E52?style=flat-square" alt="ST-GNN Lift" />
  <img src="https://img.shields.io/badge/Graphify_Index-317_nodes_/_483_edges-1B4D7A?style=flat-square" alt="Graphify" />
  <img src="https://img.shields.io/badge/Tests-9%2F9_Passed-1F6E52?style=flat-square" alt="Tests" />
  <img src="https://img.shields.io/badge/Deploy-Vercel_Live-111922?style=flat-square" alt="Vercel" />
</p>

---

**AeroPulse ST-GNN** is a complete Staff/Principal Data Scientist rebuild of the legacy 2015 `LogisticRegression` notebook (`flights.csv`). It replaces a post-departure-leaked single-year baseline with a **zero-leakage 54.46M-flight aviation lakehouse (`~56.85 GB` uncompressed CSV equiv.)**, a **212,889-param Graph WaveNet ST-GNN**, a **6-model GBDT + Deep Learning meta-stacking ensemble**, **Conformalized Quantile Regression (CQR)** uncertainty bounds, **TreeSHAP** attribution, a **FastAPI + live NOAA METAR / OpenSky ADS-B** backend, and a **Strato Studio 3D WebGL frontend** (React 19 + Three.js / R3F + Deck.gl + Streamlit).

---

## Live 3D Studio Tour

Built with **Strato Studio** — a daylight architectural aerospace aesthetic (*machined aluminum `#E9EDF1` + Pan-Am cobalt `#1B4D7A` + black-box signal orange `#D9481E`*, plus an optional **Night Flight-Deck** mode) featuring procedural **3D commercial jetliners**, **sculpted continental US relief**, a **live vertex-deforming 3D shockwave membrane**, **tactile cockpit switch feedback**, **expanding 3D touch ripples**, and optional **Web Audio mechanical switch clicks**.

> **Live production URL:** **https://aeropulse-stgnn.vercel.app** *(supports deep links: `?tab=airspace`, `?tab=shockwave`, `?tab=predict`, `?tab=lab`, `?theme=night`)*

| 3D Studio Globe (`/?tab=overview`) | 3D Sculpted US Relief Table (`/?tab=airspace`) |
| :---: | :---: |
| <img src="docs/assets/live_3d_globe.png" alt="AeroPulse 3D Studio Globe" width="100%" /> | <img src="docs/assets/live_3d_table.png" alt="3D US Relief Airspace Table" width="100%" /> |
| *Procedural ceramic Earth, 75 tappable US hub towers, 18 flying 3D airliners, drifting cloud clusters, and touch ripples.* | *Real 2025 storm replays (`2025-02-16`, `2025-01-06`, `2025-03-31`), 3D storm cells, OpenSky ADS-B overlay, and Deck.gl Geo toggle.* |

| 3D Wave Membrane Shockwave (`/?tab=shockwave`) | 3D Gate & Weather Diorama (`/?tab=predict`) |
| :---: | :---: |
| <img src="docs/assets/live_3d_shockwave.png" alt="3D ST-GNN Shockwave Membrane" width="100%" /> | <img src="docs/assets/live_3d_predictor.png" alt="3D Gate Predictor Diorama" width="100%" /> |
| *Live vertex-deforming elastic membrane + Graph WaveNet counterfactual forward-pass ripple pylons & arched tubes.* | *Interactive tarmac jetliner, rotating radar tower, storm clouds/rain particles reacting live to risk sliders + CQR + SHAP.* |

| 3D Model Arena (`/?tab=lab`) | Night Flight-Deck Mode (`/?theme=night`) |
| :---: | :---: |
| <img src="docs/assets/live_3d_arena.png" alt="3D Model Arena" width="100%" /> | <img src="docs/assets/live_3d_night.png" alt="Night Flight-Deck Theme" width="100%" /> |
| *Rotatable 3D benchmark pedestals (wireframe ghost = INVALID leak), plus 3D extruded `A_adp` adjacency city.* | *Matte carbon anodized aluminum cockpit mode with high-contrast rescue orange & chart blue instruments.* |

---

## Graphify Codebase & Dependency Network

Indexed directly with **Graphify MCP** on `blazingarrows1525/aeropulse-stgn` (**commit `405581b`**: **`317` nodes · `483` edges · `18` communities**). Every solid arrow below represents a verified AST import/export edge returned by `graphify_imports_exports`.

<p align="center">
  <img src="docs/assets/graphify_network.png" alt="Graphify Codebase and Dependency Network" width="100%" />
</p>

| Hub Module | Graphify Role | Symbols | In / Out Edges |
| :--- | :--- | :---: | :---: |
| [`src/config.py`](src/config.py) | Central schema, paths & causal quarantine (`is_forbidden_column`, `get_t2h_features`) | `4` | **`13 in` / `0 out`** |
| [`frontend/src/lib/api.ts`](frontend/src/lib/api.ts) | Typed client bridging live FastAPI + static `/data/*.json` + OpenSky ADS-B | `10` | **`10 in` / `0 out`** |
| [`frontend/src/App.tsx`](frontend/src/App.tsx) | Strato Studio shell routing 5 interactive 3D R3F/Deck.gl views + theme/audio | `3` | `1 in` / **`14 out`** |
| [`backend/main.py`](backend/main.py) | Production FastAPI server (`/api/predict`, `/api/shockwave`, `/api/live/*`) | `16` | `1 in` / `4 out` |
| [`src/inference.py`](src/inference.py) | GBDT consensus + CQR + TreeSHAP + live NOAA METAR & OpenSky cache | `12` | `3 in` / `1 out` |
| [`src/train_deep_learning.py`](src/train_deep_learning.py) | PyTorch AMP `FTTransformer`, `ResNetPLRMultiTask`, `BiGRU-Attention` | `21` | `0 in` / `3 out` |
| [`src/train_stgnn.py`](src/train_stgnn.py) | `GraphWaveNet` (diffusion + adaptive adjacency + dilated causal TCN) | `17` | `0 in` / `1 out` |

---

## Hard Audit & 2025 Test Leaderboard

<p align="center">
  <img src="docs/assets/model_audit_board.png" alt="Hard Audit and Untouched 2025 Test Leaderboard" width="100%" />
</p>

| Model | Family | Horizon | ROC-AUC | PR-AUC | LogLoss | Brier | ECE | F1* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AeroPulse Stacking Ensemble (Logit-Stack)** | 6-Model GBDT + DL Meta-Stack | T-0 | **`0.8638`** | **`0.7493`** | **`0.3440`** | **`0.1033`** | **`0.0023`** | **`0.6662`** |
| **AeroPulse Stacking Ensemble (Isotonic Cal.)** | Logit-Stack + Isotonic | T-0 | `0.8637` | `0.7451` | `0.3441` | `0.1033` | `0.0026` | `0.6661` |
| XGBoost GPU (CUDA Hist + ST-GNN) | GBDT GPU | T-0 | `0.8615` | `0.7456` | `0.3466` | `0.1041` | `0.0045` | `0.6642` |
| CatBoost GPU (Oblivious Trees + ST-GNN) | GBDT GPU | T-0 | `0.8607` | `0.7446` | `0.3474` | `0.1044` | `0.0037` | `0.6637` |
| **FT-Transformer** (`373,538` params) | Deep Learning (Transformer) | T-0 | `0.8603` | `0.7434` | `0.3483` | `0.1046` | `0.0091` | `0.6626` |
| LightGBM (GOSS/Hist + ST-GNN) | GBDT | T-0 | `0.8600` | `0.7430` | `0.3485` | `0.1047` | `0.0062` | `0.6624` |
| **ResNet-PLR Multi-Task** (`2.08M` params) | Deep Learning (Multi-Task) | T-0 | `0.8580` | `0.7389` | `0.3531` | `0.1059` | `0.0171` | `0.6587` |
| **BiGRU-Attention Weather Seq** (`223,299` params) | Deep Learning (Sequence) | T-0 | `0.8566` | `0.7363` | `0.3528` | `0.1062` | `0.0060` | `0.6560` |
| LightGBM *(Ablation: NO ST-GNN)* | GBDT Ablation | T-0 | `0.8520` | `0.7300` | `0.3580` | `0.1080` | `0.0152` | `0.6484` |
| Logistic Regression (Clean T-0 Rich) | Linear Baseline | T-0 | `0.8267` | `0.6839` | `0.3858` | `0.1176` | `0.0042` | `0.6184` |
| LightGBM (T-2h Early Planning, 65 feats) | Horizon Ablation | T-2h | `0.7981` | `0.6453` | `0.4083` | `0.1262` | `0.0160` | `0.5638` |
| Legacy 2015 LogReg (Leak-Free Audit) | Legacy Baseline | T-0 (2015) | `0.5870` | `0.2177` | `0.4695` | — | — | `0.0000` |
| *Legacy 2015 LogReg (LEAKED — INVALID)* | *Post-Dep Leakage* | *INVALID* | *`0.8936`* | *`0.8646`* | *`0.4612`* | — | — | *`0.7478`* |
| *XGBoost Task-B (+Known DepDelay)* | *Gate-Hold Operational* | *T-0 Hold* | *`0.9497`* | *`0.9088`* | *`0.2001`* | *`0.0569`* | *`0.0036`* | *`0.8263`* |

<details>
<summary><strong>Expand all 10 Verified Legacy Audit Findings (<code>artifacts/legacy_audit.json</code>)</strong></summary>

1. **`AUDIT-01` (CRITICAL):** Post-departure leakage (`DEPARTURE_TIME`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `DIVERTED`, `CANCELLED`) reconstructed `ARRIVAL_DELAY`, inflating AUC to `0.8936`.
2. **`AUDIT-02` (CRITICAL):** Cell 49 called `scaler.fit_transform(X_test)` instead of `scaler.transform(X_test)`.
3. **`AUDIT-03` (HIGH):** `105,071` missing `ARRIVAL_DELAY` rows (`89,884` cancelled + `15,187` diverted) were median-imputed to `-5.0` min and labeled On-Time (`0`).
4. **`AUDIT-04` (HIGH):** Used `ARRIVAL_DELAY > 0` instead of official DOT/FAA `ArrDel15 (>= 15 min)`.
5. **`AUDIT-05` (HIGH):** Oct 2015 DOT mixed-type corruption: `486,165` rows used 5-digit numeric AirportIDs (`486,151` resolved cleanly via `airports_reference.parquet`).
6. **`AUDIT-06` (HIGH):** Random 80/20 split leaked same-hour storms across train and test.
7. **`AUDIT-07` (HIGH):** Dropped `TAIL_NUMBER`, destroying aircraft-rotation / turnaround cascades.
8. **`AUDIT-08` (CRITICAL):** Final cell (`cell 109`) trained `RandomForestClassifier` on synthetic `make_classification(n_samples=1000, n_features=20)` — producing the meaningless `feature_importance.png`.
9. **`AUDIT-09` (MEDIUM):** README claimed `84%` vs `78.8%` actual undersampled output; omitted ROC-AUC, PR-AUC, Brier, ECE.
10. **`AUDIT-10` (MEDIUM):** Single-year 2015 snapshot with zero NOAA weather or graph topology.

</details>

---

## Graph WaveNet ST-GNN & Counterfactual Shockwaves

<p align="center">
  <img src="docs/assets/stgnn_shockwave_map.png" alt="Graph WaveNet Learned Adjacency and ATL +120m Shockwave Ripple" width="100%" />
</p>

| Horizon | ST-GNN `del15` Rate MAE | ST-GNN `del15` Rate R² | ST-GNN Delay MAE (min) | Persistence MAE | Persistence R² |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **h+1h** | **`0.1288`** | **`0.4700`** | **`11.15 m`** | `0.1662` (`16.43 m`) | `-0.1668` |
| **h+3h** | **`0.1388`** | **`0.3837`** | **`12.00 m`** | `0.2059` (`21.40 m`) | `-0.7789` |
| **h+6h** | **`0.1445`** | **`0.3335`** | **`12.57 m`** | `0.2608` (`26.39 m`) | `-1.4999` |

- **Balanced Meta-Stack Diversity:** `50.7%` GBDT (`XGBoost GPU 24.0%`, `LightGBM 20.9%`, `CatBoost GPU 5.8%`) + `49.3%` Deep Learning (`ResNet-PLR MT 21.3%`, `FT-Transformer 20.4%`, `BiGRU-Attention 7.6%`).
- **ST-GNN Fusion Lift:** Adding strictly lagged Graph WaveNet forecasts raises LightGBM from `0.8520 -> 0.8600` (**`+0.0080` ROC-AUC**, **`+0.0131` PR-AUC**, ECE cut **`59%`** from `0.0152 -> 0.0062`).
- **ResNet-PLR Auxiliary Head (`Severe >= 60 min`):** Test ROC-AUC = **`0.8969`**.

---

## Uncertainty Quantification, TreeSHAP & 54.46M Lakehouse

<p align="center">
  <img src="docs/assets/cqr_shap_lakehouse.png" alt="CQR Weather Intervals, Global TreeSHAP Drivers, and 54.46M Monthly Trend" width="100%" />
</p>

| Dataset | Period | Rows | Storage | CSV Equiv. | Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Arimancy/bts-flights-weather`** (CC-BY-4.0) | 2019-01..2025-07 | `42,839,977` | `4.32 GB` ZSTD Parquet (211 cols) | **`~56.85 GB`** | Graph, target encodings, ST-GNN tensor, ML/DL splits |
| **NOAA ISD Hourly Weather** | 2019–2025 | `22,285,324` | `257.8 MB` Parquet (386 airports) | — | Atmospheric obs (`T0`, `T-1h`, `T-3h`, `T-6h`), `SPECI` |
| **`rwcitek/bts` Extension** | 2025-08..2026-05 | `5,804,311` | Parquet | — | Post-training monitoring (`del15=21.38%`) |
| **Legacy `flights.csv`** | 2015 | `5,819,079` | `565.0 MB` CSV | `0.55 GB` | Hard audit reproduction |
| **Grand Total** | **2015 + 2019–2026** | **`54,463,367`** | **`~5.1 GB` compressed** | **`~56.85 GB+`** | **Full aviation corpus** |

> **Honest Compute Accounting:** DuckDB analytics, graph topology (`91.0%` origin coverage), Empirical-Bayes train-only target encodings, rolling congestion, and the `57,696 × 100 × 20` ST-GNN tensor ran across **all 42.84M primary flights**. Tabular GBDTs trained on `1.6M` train / `350k` val / `450k` test temporal rows; tabular DL models trained on `1.0M` train rows (CUDA AMP). Raw causal gates verified **0** `prior_leg_actual_arr_utc >= info_cutoff_utc` and **0** `wx_origin_obs_time_utc > info_cutoff_utc` violations.

---

## Quickstart & Verification

```powershell
# 1. Run full leakage + API test suite (9/9 passed)
.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Launch FastAPI production backend (live NOAA METAR + OpenSky + CQR + TreeSHAP)
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# 3. Launch Strato Studio 3D Web Frontend
Push-Location frontend; npm install; npm run dev; Pop-Location

# 4. Launch Streamlit 3D Studio
.venv\Scripts\python.exe -m streamlit run streamlit_app.py

# 5. Regenerate README data graphics (uses artifacts/*.json + Graphify MCP facts)
.venv\Scripts\python.exe scripts/generate_readme_visuals.py
```

### Deploy Backend API (Docker / Railway)

```bash
docker build -f backend/Dockerfile -t aeropulse-api .
docker run -p 8000:8000 aeropulse-api
```

Set `VITE_API_URL=https://<your-api-url>` on Vercel to upgrade the Gate Predictor from edge preview mode to real-time server-side GBDT + TreeSHAP + live NOAA METAR inference.
