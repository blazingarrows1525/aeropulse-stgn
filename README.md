<p align="center"><a href="https://aeropulse-stgnn.vercel.app"><img src="docs/assets/home.jpg" alt="AeroPulse: an airliner above a morning cloud deck, with the headline Know it's late before it leaves" width="100%"></a></p>

<h1 align="center">AeroPulse</h1>

<p align="center">Forecasts US flight delays before departure, and shows you why.<br>
<a href="https://aeropulse-stgnn.vercel.app"><b>Open the site</b></a> &nbsp;|&nbsp; <a href="https://aeropulse-api-two.vercel.app/docs"><b>API docs</b></a></p>

## The weather you see is the weather the model gets

<img src="docs/assets/storm.webp" alt="A thunderstorm arriving at the gate while the split-flap board turns from 86 percent to 96 percent chance of delay" width="100%">

Pick a flight and the aircraft at the gate sits in the conditions used for its forecast: live airport weather, or a storm you switch on. Every change asks the model again — including live **24-hour departure window** scoring (`POST /api/predict/day_curve`), **12-carrier ranking** (`POST /api/predict/compare_carriers`), **dual origin/dest METAR gate weather**, a **5-quantile arrival delay fan (`q10..q90`)**, **live `FN`/`FP` cost levers**, and copy/`.md` brief export. If the server cannot answer, the board goes blank and says so. Nothing on the page is estimated in the browser.

## See delay move

<img src="docs/assets/network.jpg" alt="Relief map of the United States on 16 February 2025, with tall red pins over the northeast and Florida" width="100%">

Replay three real storm days from 2025 hour by hour, hold departures at a hub to watch Graph WaveNet ripples propagate, or switch to **Live weather** for real-time NOAA METARs across 40 US hubs with optional **OpenSky ADS-B aircraft** and **learned `A_adp` corridors**. Tap any pin for its airport dossier and jump straight to Forecast.

## How good is it?

<img src="docs/assets/evidence.jpg" alt="A runway used as an accuracy scale. The full research stack stands at 0.867; a leaked score stands past a yellow closed-runway cross" width="100%">

The runway is the scale. Everything was trained on flights up to June 2024 and scored once on 450,000 flights from January to July 2025.

| Model | Trained on | ROC-AUC | PR-AUC | ROC-AUC, inbound landed |
| :--- | ---: | ---: | ---: | ---: |
| **GPU Zoo Stack v5** *(5 active 12M models: 55% GBDT / 46% DL)* | 12M | **0.868** | **0.756** | **0.826** |
| Full research stack v4 | 12M | 0.867 | 0.755 | 0.826 |
| XGBoost lossguide (`max_leaves=511`, `max_bin=512`) | 12M | 0.866 | 0.754 | 0.825 |
| XGBoost deep trees (`depth=11`) | 12M | 0.866 | 0.754 | 0.824 |
| DCNv2-MoE PLR (`3.79M` params, 4 experts) | 12M | 0.865 | 0.753 | 0.823 |
| ResNet-PLR Multi-Task (`5.17M` params) | 12M | 0.865 | 0.753 | 0.823 |
| FT-Transformer (`d_token=128`, 8 heads, 4 layers) | 12M | 0.864 | 0.751 | 0.822 |
| CatBoost GPU (`depth=8`, oblivious trees, ECE `0.0044`) | 4.8M | 0.864 | 0.750 | 0.821 |
| TabM ICLR 2025 (`k=32` BatchEnsemble) | 12M | 0.861 | 0.746 | 0.818 |
| **Live forecast on the site** (`serve_xgb_deep`, `depth=10`) | 12M | **0.850** | **0.728** | **0.803** |
| Two hours before departure (leak-free) | 12M | 0.700 | 0.419 | 0.684 |
| Original 2015 notebook, corrected | 0.3M | 0.587 | 0.218 | |

**Read the last column.** On 7% of flights the inbound aircraft has not landed by departure time, and 88% of those run late. They are easy calls that flatter any overall score, so the harder number is shown beside it.

**Why the live forecast scores lower.** The research models also read the last few hours of congestion at every airport. There is no live feed for that, so the served model is trained without it rather than fed invented values. Its 8-in-10 range held for 79% of 2025 flights.

### What the audits caught

- **The original notebook scored 0.894 by cheating.** It used the actual departure delay, which nobody knows before departure. Without it: 0.587.
- **Our own two-hour model leaked too.** It could see whether the inbound aircraft had landed. It was published at 0.798; the honest figure is 0.700.
- **The live API used to score the wrong hour.** It passed UTC to models trained on local time.
- **Missing readings were stored as extremes.** A station with no snow report was recorded as having 100 cm. Seventeen columns were affected. Every model that reads them was retrained. Accuracy hardly moved (the full stack stayed at 0.867), because the models had learned to read those extremes as "missing".

Each of these now has a test in [`tests/`](tests).

## Ask dispatch

<img src="docs/assets/dispatch.jpg" alt="The dispatch assistant answering a question about a storm in Atlanta, with the steps it took" width="100%">

A LangGraph agent reads the question and visits only the tools it needs: weather, forecast, **24h window (`best_hour`)**, **airline ranking (`compare`)**, ripple, **2026 drift & Europe (`drift`)**, or evidence — with multi-turn history, cross-view jump buttons, and `.md` export. No language model writes the answer, so every figure comes from a model, a weather report, or a saved evaluation.

## The code, as an enroute chart

<img src="docs/assets/code_chart.png" alt="The codebase drawn as an aeronautical chart: files are navigation fixes and imports are airways" width="100%">

Mapped with Graphify and drawn by [`scripts/draw_code_chart.py`](scripts/draw_code_chart.py). Triangles are files, sized by what they contain. Airways are imports and calls.

## Data

| Source | Period | Rows | Used for |
| :--- | :--- | ---: | :--- |
| US flights joined to hourly weather | 2019 to Jul 2025 | 42,839,977 | Training, validation, test, airport graph |
| NOAA hourly airport weather | 2019 to 2025 | 22,285,324 | Weather features |
| US flights (`rwcitek/bts`) | Aug 2025 to May 2026 | 5,804,311 | Forward drift probe (`0.646` weighted AUC vs `0.669` Jan–Jul 2025) |
| US flights | 2018 to 2024 | 45,968,068 | Downloaded, not yet trained on |
| European flights (OpenSky ADS-B) | 2023 to 2025 | 15,300,770 | Enroute excess ≥15m benchmark (`0.719` AUC on 2025, `2.43M → 837k`) |
| 2015 Kaggle file | 2015 | 5,819,079 | Reproducing the original notebook |

The airport graph, congestion history and lookups use all 42.8 million flights. The largest models train on a 12 million sample of them. The data stays out of this repository; `scripts/01_download_lakehouse.py` and `scripts/02_expand_global_lakehouse.py` fetch it.

## Run it

```bash
# API, on :8000
pip install -r backend/requirements.txt
mkdir -p models && curl -L https://github.com/blazingarrows1525/aeropulse-stgn/releases/download/v4.0-models/aeropulse-serve-models.tar.gz | tar -xz -C models
uvicorn backend.main:app --port 8000

# Site, on :5173
cd frontend && npm install && npm run dev

# Tests
pip install duckdb pytest && python -m pytest tests
```

To retrain from raw data: `python -m src.run_pipeline`, then `python -m src.extract_fullscale`, `python -m src.train_fullscale` and `python -m src.export_serving`. The full-scale models took about 35 minutes on a laptop RTX 3060.

The 3D scenes are Three.js. The aircraft, clouds, terrain model and airfield are generated in [`frontend/src/world`](frontend/src/world), with no stock models. State outlines come from [us-atlas](https://github.com/topojson/us-atlas), elevation from NASA, and type is [B612](https://b612-font.com), drawn for Airbus cockpits, with Overpass.
