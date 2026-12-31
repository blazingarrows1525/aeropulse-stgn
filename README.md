<p align="center">
  <img src="docs/assets/v3_orbit.png" alt="AeroPulse ST-GNN — Photorealistic NASA Satellite 3D Earth" width="100%" />
</p>

<p align="center">
  <a href="https://aeropulse-stgnn.vercel.app"><strong>Launch Live 3D Operations Studio</strong></a> &nbsp;|&nbsp;
  <a href="https://aeropulse-api-two.vercel.app/docs"><strong>Live FastAPI Docs</strong></a> &nbsp;|&nbsp;
  <a href="#3d-operations-suite-real-webgl-captures">3D Views</a> &nbsp;|&nbsp;
  <a href="#8-model-ensemble--sota-dl-benchmarks">0.8639 Leaderboard</a> &nbsp;|&nbsp;
  <a href="#graphify-codebase--dependency-network">Graphify Network</a> &nbsp;|&nbsp;
  <a href="#langgraph--langchain-multi-agent-copilot">LangGraph Copilot</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Corpus-115.7M_Records_(US%2BEU)-0e1014?style=flat-square" alt="115.7M" />
  <img src="https://img.shields.io/badge/CSV_Equivalent-71.5%2B_GB-e5be67?style=flat-square" alt="71.5GB" />
  <img src="https://img.shields.io/badge/2025_Test_ROC--AUC-0.8639-ff5722?style=flat-square" alt="AUC 0.8639" />
  <img src="https://img.shields.io/badge/Models-8--Model_Stack_%2B_ST--GATv2-58b98e?style=flat-square" alt="8 models" />
  <img src="https://img.shields.io/badge/Copilot-LangGraph_6--Node-9cb3c9?style=flat-square" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Graphify-317_Nodes_%2F_483_Edges-0e1014?style=flat-square" alt="Graphify" />
</p>

---

**AeroPulse** is a zero-leakage spatio-temporal aviation delay intelligence platform rebuilt from a leaked 2015 `LogisticRegression` baseline (`flights.csv`). Powered by **NASA Blue Marble + Night City Lights GLSL shaders**, **custom GLSL wave-contour fields**, **Graph WaveNet + ST-GATv2**, **TabM (ICLR 2025)**, **DCNv2**, **FT-Transformer**, **ResNet-PLR Multi-Task**, **BiGRU-Attention**, **GPU GBDTs**, **Conformalized Quantile Regression (CQR)**, **TreeSHAP**, and a **6-node LangGraph + LangChain Dispatch Copilot**.

> **Live Frontend:** **https://aeropulse-stgnn.vercel.app** &nbsp;·&nbsp; **Live Backend API (Vercel OCI Container):** **https://aeropulse-api-two.vercel.app** (`/api/health` · `/api/predict` · `/api/agent/dispatch` · `/docs`)
>
> Deep links: `?tab=airspace` · `?tab=shockwave` · `?tab=predict` · `?tab=arena` · `?tab=agent` &nbsp;·&nbsp; Model weights: [Release `v2.0-models`](https://github.com/blazingarrows1525/aeropulse-stgn/releases/tag/v2.0-models)

---

## 3D Operations Suite (Real WebGL Captures)

Styled in **Obsidian Titanium & Tungsten Gold** (`#07080A` neutral carbon, `#E5BE67` tungsten champagne gold, `#FF5722` flight-test alert, `#58B98E` radar sage) with **real cursor-tracking magnetic buttons**, **expanding touch ripples**, **live UTC clock**, and optional **Web Audio mechanical click feedback**.

| Satellite US Airspace Twin (`?tab=airspace`) | GLSL Counterfactual Shockwave (`?tab=shockwave`) |
| :---: | :---: |
| <img src="docs/assets/v3_airspace.png" alt="NASA Satellite US Airspace Operations Twin" width="100%" /> | <img src="docs/assets/v3_shockwave.png" alt="GLSL Contour Shockwave Wave Field" width="100%" /> |
| *Cropped NASA night lights + daylight shaders, flowing GLSL route pulses, 2025 storm replay, pulsing storm radar rings, and OpenSky ADS-B.* | *Real-time `128×84` GPU vertex-displaced contour field + Graph WaveNet forward-pass cascade spires & glowing laser tubes.* |

| Orbital Risk Gyroscope & Predictor (`?tab=predict`) | 3D Model Monoliths & Leaderboard (`?tab=arena`) |
| :---: | :---: |
| <img src="docs/assets/v3_predictor.png" alt="3D Orbital Gyroscope Predictor" width="100%" /> | <img src="docs/assets/v3_arena.png" alt="3D Model Monoliths" width="100%" /> |
| *Machined titanium gimbal rings, geodesic wireframe risk core, weather particle field, CQR intervals, Consensus & local TreeSHAP.* | *17 evaluated models & ablations as metallic 3D monoliths (wireframe = INVALID leaked baseline) + 3D `A_adp` adjacency city.* |

| LangGraph 6-Node Dispatch Copilot (`?tab=agent`) | Graphify Codebase & Dependency Network |
| :---: | :---: |
| <img src="docs/assets/v3_copilot.png" alt="LangGraph 6-Node Copilot" width="100%" /> | <img src="docs/assets/graphify_network.png" alt="Graphify Dependency Network" width="100%" /> |
| *Stateful `StateGraph` (`src/ops_agent.py`) orchestrating live NOAA METAR, GBDT/CQR, shockwave cascades, audit, and policy.* | *Indexed live via **Graphify MCP** (**`317` nodes · `483` edges · `18` communities**, AST import/export verified).* |

---

## 8-Model Ensemble & SOTA DL Benchmarks

Untouched 2025 temporal test split (**`n = 450,000` flights**, base rate `22.89%`, **Train** `2019–2024-06` → **Val/CQR** `2024-07..12` → **Test** `2025-01..07`).

<p align="center">
  <img src="docs/assets/model_audit_board.png" alt="Hard Audit and Untouched 2025 Test Leaderboard" width="100%" />
</p>

| Model | Family | Horizon | ROC-AUC | PR-AUC | LogLoss | Brier | ECE | F1* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AeroPulse 8-Model Meta-Stack** | GBDT + DL + ST-GNN Stack | T-0 | **`0.8639`** | **`0.7496`** | **`0.3438`** | **`0.1032`** | `0.0028` | **`0.6665`** |
| **AeroPulse 6-Model Logit-Stack** | GBDT + DL + ST-GNN Stack | T-0 | `0.8638` | `0.7493` | `0.3440` | `0.1033` | **`0.0023`** | `0.6662` |
| XGBoost GPU (`CUDA hist` + ST-GNN) | GBDT GPU | T-0 | `0.8615` | `0.7456` | `0.3466` | `0.1041` | `0.0045` | `0.6642` |
| CatBoost GPU (Oblivious + ST-GNN) | GBDT GPU | T-0 | `0.8607` | `0.7446` | `0.3474` | `0.1044` | `0.0037` | `0.6637` |
| **FT-Transformer** (`373,538` params) | Deep Learning (Transformer) | T-0 | `0.8603` | `0.7434` | `0.3483` | `0.1046` | `0.0091` | `0.6626` |
| LightGBM (GOSS/Hist + ST-GNN) | GBDT | T-0 | `0.8600` | `0.7430` | `0.3485` | `0.1047` | `0.0062` | `0.6624` |
| **ResNet-PLR Multi-Task** (`2.08M` params) | Deep Learning (Multi-Task) | T-0 | `0.8580` | `0.7389` | `0.3531` | `0.1059` | `0.0171` | `0.6587` |
| **TabM** *(ICLR 2025, `k=24`, `820,680` params)* | Deep Learning (BatchEnsemble) | T-0 | `0.8567` | `0.7373` | `0.3526` | `0.1060` | `0.0100` | `0.6581` |
| **BiGRU-Attention Seq** (`223,299` params) | Deep Learning (Sequence) | T-0 | `0.8566` | `0.7363` | `0.3528` | `0.1062` | `0.0060` | `0.6560` |
| **DCNv2** (`346,858` params) | Deep Learning (Cross Net) | T-0 | `0.8523` | `0.7284` | `0.3576` | `0.1078` | `0.0051` | `0.6519` |
| LightGBM *(Ablation: NO ST-GNN)* | GBDT Ablation | T-0 | `0.8520` | `0.7300` | `0.3580` | `0.1080` | `0.0152` | `0.6484` |
| Logistic Regression (Clean T-0 Rich) | Linear Baseline | T-0 | `0.8267` | `0.6839` | `0.3858` | `0.1176` | `0.0042` | `0.6184` |
| LightGBM (T-2h Early Planning, 65 feats) | Horizon Ablation | T-2h | `0.7981` | `0.6453` | `0.4083` | `0.1262` | `0.0160` | `0.5638` |
| Legacy 2015 LogReg (Leak-Free Audit) | Legacy Baseline | T-0 (2015) | `0.5870` | `0.2177` | `0.4695` | — | — | `0.0000` |
| *Legacy 2015 LogReg (LEAKED — INVALID)* | *Post-Dep Leakage* | *INVALID* | *`0.8936`* | *`0.8646`* | *`0.4612`* | — | — | *`0.7478`* |
| *XGBoost Task-B (+Known DepDelay)* | *Gate-Hold Operational* | *T-0 Hold* | *`0.9497`* | *`0.9088`* | *`0.2001`* | *`0.0569`* | *`0.0036`* | *`0.8263`* |

### Spatio-Temporal Architecture Head-to-Head (`100` US Airports × `57,696` Hours)

| Architecture | Params | Test `h+1h` `del15` MAE | Test `h+1h` `R²` | Test `h+3h` `R²` | Test `h+6h` `R²` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Graph WaveNet** (Multi-Support Diffusion + Dilated TCN) | `212,889` | `0.1288` | **`0.4700`** | **`0.3837`** | **`0.3335`** |
| **ST-GATv2** (Dynamic Multi-Head Graph Attention v2) | `29,622` | **`0.1286`** | `0.3113` | `0.2151` | `0.1406` |
| Persistence Baseline | — | `0.1662` | `-0.1668` | `-0.7789` | `-1.4999` |

- **ST-GNN Fusion Lift:** Adding strictly lagged Graph WaveNet forecasts lifts LightGBM **`+0.0080` ROC-AUC / `+0.0131` PR-AUC**, cutting ECE by **`59%`**.
- **8-Model Meta-Stack Weights:** `XGBoost GPU 25.3%`, `FT-Transformer 20.5%`, `LightGBM 18.0%`, `ResNet-PLR MT 17.7%`, `CatBoost GPU 10.6%`, `BiGRU-Attn 7.9%` (`53.9%` GBDT / `46.1%` DL).

<p align="center">
  <img src="docs/assets/stgnn_shockwave_map.png" alt="Graph WaveNet Learned Adjacency and ATL +120m Shockwave" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/cqr_shap_lakehouse.png" alt="CQR Weather Intervals, Global TreeSHAP Drivers, and Monthly Delay Trend" width="100%" />
</p>

---

## Global Lakehouse Expansion (`115.7M` Total Records · `~71.5+ GB` CSV Equiv.)

| Corpus | Period | Records | Compressed | CSV Equiv. | Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`Arimancy/bts-flights-weather`** (US, 211 cols) | 2019–2025-07 | `42,839,977` | `4.32 GB` ZSTD Parquet | **`~56.85 GB`** | Primary lakehouse, graph, ST-GNN tensor, ML/DL splits |
| **NOAA ISD Hourly Weather** (386 airports) | 2019–2025 | `22,285,324` | `257.8 MB` Parquet | — | Atmospheric features (`T0`, `T-1h`, `T-3h`, `T-6h`) |
| **`Zenodo-ML` US Flights + Weather** (54 cols) | 2018–2024 | `45,968,068` | `1.30 GB` Parquet | **`~11.01 GB`** | Historical 2018 expansion & cross-check *(overlaps 2019–2024)* |
| **`flight-delays-europe-2023-2025`** (24 cols) | 2023–2025 | `15,300,770` | `750.6 MB` Parquet | **`~3.06 GB`** | Cross-continent European generalization corpus |
| **`rwcitek/bts` Extension** | 2025-08..2026-05 | `5,804,311` | Parquet | — | Post-training monitoring (`del15=21.38%`) |
| **Legacy `flights.csv`** | 2015 | `5,819,079` | `565.0 MB` CSV | `0.55 GB` | Hard audit reproduction (`AUDIT-01`–`AUDIT-10`) |

> **Honest Compute Accounting:** DuckDB analytics, airport graph topology (`91.0%` origin coverage), Empirical-Bayes train-only target encodings, lagged congestion, and the `57,696×100×20` ST-GNN tensor ran over all **42.84M** primary flights. GBDTs trained on `1.6M` train / `350k` val / `450k` test temporal rows; tabular DL models (`FT-Transformer`, `ResNet-PLR MT`, `BiGRU-Attn`, `TabM`, `DCNv2`) trained on `1.0M` train rows (CUDA AMP).

---

## LangGraph + LangChain Multi-Agent Copilot

[`src/ops_agent.py`](src/ops_agent.py) compiles a real 6-node `langgraph.graph.StateGraph` exposed at `POST /api/agent/dispatch`:

`router` → `weather_agent` *(live NOAA METAR)* → `forecast_agent` *(GBDT/CQR/TreeSHAP)* → `shockwave_agent` *(Graph WaveNet tensor)* → `audit_agent` *(legacy audit & leaderboard)* → `policy_agent` *(asymmetric-cost recommendation)*

Live in production at `POST https://aeropulse-api-two.vercel.app/api/agent/dispatch` — verified HTTP `200` returning live NOAA METAR, GBDT/CQR/TreeSHAP inference, Graph WaveNet cascades, audit stats, and deterministic briefs with full per-node execution trace.

---

## Quickstart & Verification

```powershell
# 1. Run leakage + API test suite (9/9 passed)
.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Launch FastAPI backend (includes POST /api/agent/dispatch + live NOAA METAR + OpenSky)
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# 3. Launch Obsidian Titanium 3D Web Frontend (1.6 MB bundle, 6.8s Vite build)
Push-Location frontend; npm install; npm run dev; Pop-Location

# 4. Launch Streamlit 3D Studio
.venv\Scripts\python.exe -m streamlit run streamlit_app.py

# 5. Reproduce Next-Gen DL Zoo (TabM + DCNv2 + ST-GATv2)
.venv\Scripts\python.exe -m src.train_nextgen_dl
```
