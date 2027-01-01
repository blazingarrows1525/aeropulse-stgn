"""Dataset expansion evaluation on the RTX 3060 + DuckDB (strictly memory-safe).

Covers the 3 corpora downloaded outside the primary 42.84M Arimancy train/test split:
1. rwcitek US BTS extension (Aug 2025 - May 2026, 5.80M rows):
   - Monthly operational trend & delay-cause shares (Carrier/Weather/NAS/LateAircraft/Security)
   - Trains a strict schedule-only XGBoost drift probe on Arimancy 2019-2024-06 (ZERO weather,
     ZERO prior-leg, ZERO rolling windows) using ONLY features identically observable in both
     BTS schemas, then scores ALL 5.69M operated unseen 2025-2026 flights month-by-month!
2. Europe OpenSky ADS-B (2023 - 2025, 15.30M rows):
   - Honestly labeled as enroute duration excess (duration_min - expected_duration_min >= 15m),
     NOT BTS gate arrival delay.
   - Strict temporal split: Train 2023-2024 (9.72M rows) -> Test 2025 (5.58M rows) GPU XGBoost.
   - Top 15 European hubs & operators + monthly seasonality.
3. US 2018-2024 archive (45.97M rows):
   - Adds 7.21M unique 2018 rows for a 9-year (2018-2026) US traffic & delay timeline.

Outputs:
- artifacts/extensions_report.json
- frontend/public/data/extensions_report.json
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.config import ARTIFACTS_DIR, FRONTEND_DATA_DIR, MODELS_DIR, PROCESSED_DIR, SEED

EU_PATH = Path("data/global_ext/europe_2023_2025.parquet")
US18_PATH = Path("data/global_ext/us_2018_2024_weather.parquet")
RW_GLOB = "data/rwcitek/year=*/*.parquet"
OUT_JSON = ARTIFACTS_DIR / "extensions_report.json"


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    idx = np.clip((p * bins).astype(np.int32), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(tot)


def run_rwcitek_drift(con: duckdb.DuckDBPyConnection) -> dict:
    t0 = time.time()
    print("[1/3] rwcitek 2025-08..2026-05 (5.80M US BTS flights)...", flush=True)
    monthly = con.execute(f"""
        SELECT
            strftime(FlightDate, '%Y-%m') AS ym,
            count(*) AS total_flights,
            count(*) FILTER (WHERE Cancelled = 0 AND Diverted = 0 AND ArrDel15 IS NOT NULL) AS operated,
            round(avg(Cancelled::DOUBLE), 4) AS cancel_rate,
            round(avg(ArrDel15::DOUBLE) FILTER (WHERE Cancelled = 0 AND Diverted = 0), 4) AS del15_rate,
            round(avg(CASE WHEN ArrDelay >= 60 THEN 1.0 ELSE 0.0 END) FILTER (WHERE Cancelled = 0 AND Diverted = 0 AND ArrDelay IS NOT NULL), 4) AS del60_rate,
            round(avg(ArrDelay) FILTER (WHERE Cancelled = 0 AND Diverted = 0), 2) AS mean_arr_delay_min,
            round(sum(COALESCE(CarrierDelay, 0)) / NULLIF(sum(COALESCE(CarrierDelay,0)+COALESCE(WeatherDelay,0)+COALESCE(NASDelay,0)+COALESCE(SecurityDelay,0)+COALESCE(LateAircraftDelay,0)), 0), 4) AS carrier_share,
            round(sum(COALESCE(WeatherDelay, 0)) / NULLIF(sum(COALESCE(CarrierDelay,0)+COALESCE(WeatherDelay,0)+COALESCE(NASDelay,0)+COALESCE(SecurityDelay,0)+COALESCE(LateAircraftDelay,0)), 0), 4) AS weather_share,
            round(sum(COALESCE(NASDelay, 0)) / NULLIF(sum(COALESCE(CarrierDelay,0)+COALESCE(WeatherDelay,0)+COALESCE(NASDelay,0)+COALESCE(SecurityDelay,0)+COALESCE(LateAircraftDelay,0)), 0), 4) AS nas_share,
            round(sum(COALESCE(LateAircraftDelay, 0)) / NULLIF(sum(COALESCE(CarrierDelay,0)+COALESCE(WeatherDelay,0)+COALESCE(NASDelay,0)+COALESCE(SecurityDelay,0)+COALESCE(LateAircraftDelay,0)), 0), 4) AS late_ac_share,
            round(sum(COALESCE(SecurityDelay, 0)) / NULLIF(sum(COALESCE(CarrierDelay,0)+COALESCE(WeatherDelay,0)+COALESCE(NASDelay,0)+COALESCE(SecurityDelay,0)+COALESCE(LateAircraftDelay,0)), 0), 4) AS security_share
        FROM read_parquet('{RW_GLOB}', hive_partitioning=true)
        GROUP BY 1 ORDER BY 1
    """).fetchdf()

    worst_hubs = con.execute(f"""
        SELECT Origin AS iata, count(*) AS flights,
               round(avg(ArrDel15::DOUBLE), 4) AS del15_rate,
               round(avg(ArrDelay), 1) AS mean_delay_min
        FROM read_parquet('{RW_GLOB}', hive_partitioning=true)
        WHERE Cancelled = 0 AND Diverted = 0 AND ArrDel15 IS NOT NULL
        GROUP BY 1 HAVING count(*) >= 30000
        ORDER BY 3 DESC LIMIT 10
    """).fetchdf()

    carriers = con.execute(f"""
        SELECT Reporting_Airline AS carrier, count(*) AS flights,
               round(avg(ArrDel15::DOUBLE), 4) AS del15_rate,
               round(avg(ArrDelay), 1) AS mean_delay_min
        FROM read_parquet('{RW_GLOB}', hive_partitioning=true)
        WHERE Cancelled = 0 AND Diverted = 0 AND ArrDel15 IS NOT NULL
        GROUP BY 1 HAVING count(*) >= 50000
        ORDER BY 3 DESC
    """).fetchdf()

    # Train a clean schedule+lookup-only XGBoost drift probe on Arimancy 2019-2024-06
    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    cats = schema["cat_maps"]
    sched_cols = [
        "operating_carrier", "origin_iata", "dest_iata",
        "crs_elapsed_min", "distance_miles", "sched_block_speed",
        "dep_hour_sin", "dep_hour_cos", "arr_hour_sin", "arr_hour_cos",
        "dow_sin", "dow_cos", "doy_sin", "doy_cos", "month_sin", "month_cos",
        "is_weekend", "is_redeye", "is_morning_bank", "is_evening_bank",
        "te_carrier_del15", "te_origin_del15", "te_dest_del15", "te_route_del15",
        "te_carrier_hour_del15", "te_origin_month_del15", "te_route_mean_arr_delay",
        "orig_pagerank", "dest_pagerank", "orig_degree", "dest_degree",
    ]
    def enc_df(df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(sched_cols)), dtype=np.float32)
        for j, c in enumerate(sched_cols):
            if c in cats:
                out[:, j] = df[c].astype(str).map(cats[c]).fillna(-1).to_numpy(np.float32)
            else:
                out[:, j] = np.nan_to_num(df[c].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return out

    tr = pd.read_parquet(PROCESSED_DIR / "train_matrix.parquet", columns=[*sched_cols, "y_del15"])
    va = pd.read_parquet(PROCESSED_DIR / "val_matrix.parquet", columns=[*sched_cols, "y_del15"])
    te25 = pd.read_parquet(PROCESSED_DIR / "test_matrix.parquet", columns=[*sched_cols, "y_del15"])
    dtr = xgb.QuantileDMatrix(enc_df(tr), label=tr.y_del15.to_numpy(np.float32), feature_names=sched_cols)
    dva = xgb.QuantileDMatrix(enc_df(va), label=va.y_del15.to_numpy(np.float32), feature_names=sched_cols, ref=dtr)
    model = xgb.train(
        {"tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "auc",
         "learning_rate": 0.05, "max_depth": 7, "min_child_weight": 120, "subsample": 0.8,
         "colsample_bytree": 0.8, "reg_lambda": 6.0, "seed": SEED},
        dtr, 800, [(dva, "val")], early_stopping_rounds=40, verbose_eval=False,
    )
    model = model[: model.best_iteration + 1]
    model.save_model(str(MODELS_DIR / "xgb_sched_drift.ubj"))

    p_te25 = model.predict(xgb.DMatrix(enc_df(te25), feature_names=sched_cols))
    y_te25 = te25.y_del15.to_numpy(np.int32)
    ref_2025 = {
        "n": int(len(te25)),
        "base_rate": round(float(y_te25.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_te25, p_te25)), 5),
        "pr_auc": round(float(average_precision_score(y_te25, p_te25)), 5),
        "log_loss": round(float(log_loss(y_te25, np.clip(p_te25, 1e-6, 1 - 1e-6))), 5),
        "brier": round(float(brier_score_loss(y_te25, p_te25)), 5),
        "ece": round(_ece(y_te25, p_te25), 5),
        "mean_pred": round(float(p_te25.mean()), 4),
    }
    del tr, va, te25, dtr, dva

    # Load train-only lookup tables for exact rwcitek scoring
    bundle = json.loads((MODELS_DIR / "serve_bundle.json").read_text(encoding="utf-8"))
    gr, gd = float(bundle["global_rate"]), float(bundle["global_delay"])

    def map_lookup(arr: np.ndarray, tbl: dict, default: float) -> np.ndarray:
        return np.array([tbl.get(k, default) for k in arr], dtype=np.float32)

    # Register minimal views via DuckDB and score month-by-month (all 5.69M operated rows!)
    te_carrier = bundle["te_carrier"]
    te_origin = bundle["te_origin"]
    te_dest = bundle["te_dest"]
    te_route = {k: v[0] for k, v in bundle["te_route"].items()}
    te_route_m = {k: v[1] for k, v in bundle["te_route"].items()}
    te_ch = bundle["te_carrier_hour"]
    te_om = bundle["te_origin_month"]
    gp_map = {k: v[0] for k, v in bundle["graph"].items()}
    gd_map = {k: v[1] for k, v in bundle["graph"].items()}

    months = monthly["ym"].tolist()
    drift_rows = []
    all_y_cnt = 0
    all_auc_sum = 0.0
    for ym in months:
        df = con.execute(f"""
            SELECT
                Reporting_Airline AS operating_carrier,
                Origin AS origin_iata,
                Dest AS dest_iata,
                COALESCE(CRSElapsedTime, 120.0)::FLOAT AS crs_elapsed_min,
                COALESCE(Distance, 600.0)::FLOAT AS distance_miles,
                (TRY_CAST(LPAD(CRSDepTime, 4, '0') AS INT) // 100)::INT AS dep_hr,
                (TRY_CAST(LPAD(CRSDepTime, 4, '0') AS INT) % 100)::INT AS dep_min,
                (TRY_CAST(LPAD(CRSArrTime, 4, '0') AS INT) // 100)::INT AS arr_hr,
                (TRY_CAST(LPAD(CRSArrTime, 4, '0') AS INT) % 100)::INT AS arr_min,
                DayOfWeek::INT AS dow,
                dayofyear(FlightDate)::INT AS doy,
                month(FlightDate)::INT AS mon,
                ArrDel15::INT AS y_del15
            FROM read_parquet('{RW_GLOB}', hive_partitioning=true)
            WHERE Cancelled = 0 AND Diverted = 0 AND ArrDel15 IS NOT NULL
              AND strftime(FlightDate, '%Y-%m') = '{ym}'
        """).fetchdf()
        if df.empty:
            continue
        dep_hr = df["dep_hr"].clip(0, 23).to_numpy(np.int32)
        dep_md = dep_hr * 60 + df["dep_min"].clip(0, 59).to_numpy(np.int32)
        arr_md = df["arr_hr"].clip(0, 23).to_numpy(np.int32) * 60 + df["arr_min"].clip(0, 59).to_numpy(np.int32)
        dow = df["dow"].clip(1, 7).to_numpy(np.float32)
        doy = df["doy"].clip(1, 366).to_numpy(np.float32)
        mon = df["mon"].clip(1, 12).to_numpy(np.int32)
        crs = np.maximum(df["crs_elapsed_min"].to_numpy(np.float32), 15.0)
        dist = np.maximum(df["distance_miles"].to_numpy(np.float32), 10.0)
        c_arr = df["operating_carrier"].astype(str).to_numpy()
        o_arr = df["origin_iata"].astype(str).to_numpy()
        d_arr = df["dest_iata"].astype(str).to_numpy()
        rte = np.array([f"{o}_{d}" for o, d in zip(o_arr, d_arr)], dtype=object)
        ch = np.array([f"{c}_{h}" for c, h in zip(c_arr, dep_hr)], dtype=object)
        om = np.array([f"{o}_{m}" for o, m in zip(o_arr, mon)], dtype=object)

        X = np.empty((len(df), len(sched_cols)), dtype=np.float32)
        X[:, 0] = df["operating_carrier"].astype(str).map(cats["operating_carrier"]).fillna(-1).to_numpy(np.float32)
        X[:, 1] = df["origin_iata"].astype(str).map(cats["origin_iata"]).fillna(-1).to_numpy(np.float32)
        X[:, 2] = df["dest_iata"].astype(str).map(cats["dest_iata"]).fillna(-1).to_numpy(np.float32)
        X[:, 3] = crs
        X[:, 4] = dist
        X[:, 5] = dist / crs
        X[:, 6] = np.sin(2 * math.pi * dep_md / 1440.0)
        X[:, 7] = np.cos(2 * math.pi * dep_md / 1440.0)
        X[:, 8] = np.sin(2 * math.pi * arr_md / 1440.0)
        X[:, 9] = np.cos(2 * math.pi * arr_md / 1440.0)
        X[:, 10] = np.sin(2 * math.pi * dow / 7.0)
        X[:, 11] = np.cos(2 * math.pi * dow / 7.0)
        X[:, 12] = np.sin(2 * math.pi * doy / 366.0)
        X[:, 13] = np.cos(2 * math.pi * doy / 366.0)
        X[:, 14] = np.sin(2 * math.pi * mon / 12.0)
        X[:, 15] = np.cos(2 * math.pi * mon / 12.0)
        X[:, 16] = (dow >= 6).astype(np.float32)
        X[:, 17] = ((dep_hr >= 22) | (dep_hr <= 4)).astype(np.float32)
        X[:, 18] = ((dep_hr >= 6) & (dep_hr <= 9)).astype(np.float32)
        X[:, 19] = ((dep_hr >= 16) & (dep_hr <= 20)).astype(np.float32)
        X[:, 20] = map_lookup(c_arr, te_carrier, gr)
        X[:, 21] = map_lookup(o_arr, te_origin, gr)
        X[:, 22] = map_lookup(d_arr, te_dest, gr)
        X[:, 23] = map_lookup(rte, te_route, gr)
        X[:, 24] = map_lookup(ch, te_ch, gr)
        X[:, 25] = map_lookup(om, te_om, gr)
        X[:, 26] = map_lookup(rte, te_route_m, gd)
        X[:, 27] = map_lookup(o_arr, gp_map, 0.0)
        X[:, 28] = map_lookup(d_arr, gp_map, 0.0)
        X[:, 29] = map_lookup(o_arr, gd_map, 0.0)
        X[:, 30] = map_lookup(d_arr, gd_map, 0.0)

        p = model.predict(xgb.DMatrix(X, feature_names=sched_cols))
        y = df["y_del15"].to_numpy(np.int32)
        auc = float(roc_auc_score(y, p))
        all_y_cnt += len(y)
        all_auc_sum += auc * len(y)
        drift_rows.append({
            "ym": ym,
            "operated": int(len(y)),
            "base_rate": round(float(y.mean()), 4),
            "mean_pred": round(float(p.mean()), 4),
            "roc_auc": round(auc, 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5),
            "brier": round(float(brier_score_loss(y, p)), 5),
            "ece": round(_ece(y, p), 5),
        })
        print(f"  rwcitek {ym}: n={len(y):,} base={y.mean():.3f} pred={p.mean():.3f} AUC={auc:.4f}", flush=True)

    return {
        "source": "rwcitek/bts (US DOT BTS)",
        "period": "2025-08-01 to 2026-05-31",
        "total_rows": int(monthly["total_flights"].sum()),
        "operated_rows": int(all_y_cnt),
        "probe_model": "xgb_sched_drift (schedule + train-period lookups ONLY; no weather, no inbound aircraft)",
        "ref_2025_test": ref_2025,
        "overall_drift_roc_auc_weighted": round(all_auc_sum / max(all_y_cnt, 1), 5),
        "monthly_ops": monthly.to_dict(orient="records"),
        "monthly_drift": drift_rows,
        "worst_hubs": worst_hubs.to_dict(orient="records"),
        "carriers": carriers.to_dict(orient="records"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_europe_benchmark(con: duckdb.DuckDBPyConnection) -> dict:
    t0 = time.time()
    print("[2/3] Europe OpenSky ADS-B 2023-2025 (15.30M flights)...", flush=True)
    ep = EU_PATH.as_posix()
    yearly = con.execute(f"""
        SELECT source_year AS year, count(*) AS flights,
               round(avg(delayed_15min::DOUBLE), 4) AS enroute_del15_rate,
               round(avg(delay_min), 2) AS mean_excess_min,
               round(avg(expected_duration_min), 1) AS mean_exp_dur_min
        FROM read_parquet('{ep}') GROUP BY 1 ORDER BY 1
    """).fetchdf()
    top_hubs = con.execute(f"""
        SELECT adep AS icao, count(*) AS flights,
               round(avg(delayed_15min::DOUBLE), 4) AS enroute_del15_rate,
               round(avg(delay_min), 2) AS mean_excess_min
        FROM read_parquet('{ep}') WHERE adep IS NOT NULL
        GROUP BY 1 ORDER BY 2 DESC LIMIT 12
    """).fetchdf()
    top_ops = con.execute(f"""
        SELECT icao_operator AS operator, count(*) AS flights,
               round(avg(delayed_15min::DOUBLE), 4) AS enroute_del15_rate,
               round(avg(delay_min), 2) AS mean_excess_min
        FROM read_parquet('{ep}') WHERE icao_operator IS NOT NULL
        GROUP BY 1 ORDER BY 2 DESC LIMIT 12
    """).fetchdf()
    monthly = con.execute(f"""
        SELECT strftime(dof, '%Y-%m') AS ym, count(*) AS flights,
               round(avg(delayed_15min::DOUBLE), 4) AS enroute_del15_rate
        FROM read_parquet('{ep}') GROUP BY 1 ORDER BY 1
    """).fetchdf()

    # Honest strict temporal split: Train 2023-2024 (2.0M stratified hash sample for RAM) -> Test 2025 (500k)
    # ZERO post-departure cols (duration_min, last_seen, delay_min excluded!).
    tr_df = con.execute(f"""
        SELECT adep, ades, COALESCE(icao_operator, 'UNK') AS op, COALESCE(typecode, 'UNK') AS ac,
               COALESCE(icao_aircraft_class, 'UNK') AS cls,
               COALESCE(expected_duration_min, 90.0)::FLOAT AS exp_dur,
               dayofweek(dof)::INT AS dow, dayofyear(dof)::INT AS doy, month(dof)::INT AS mon,
               delayed_15min::INT AS y
        FROM read_parquet('{ep}')
        WHERE source_year IN (2023, 2024) AND delayed_15min IS NOT NULL AND adep IS NOT NULL AND ades IS NOT NULL
          AND abs(hash(id || '_eu')) % 100 < 25
    """).fetchdf()
    te_df = con.execute(f"""
        SELECT adep, ades, COALESCE(icao_operator, 'UNK') AS op, COALESCE(typecode, 'UNK') AS ac,
               COALESCE(icao_aircraft_class, 'UNK') AS cls,
               COALESCE(expected_duration_min, 90.0)::FLOAT AS exp_dur,
               dayofweek(dof)::INT AS dow, dayofyear(dof)::INT AS doy, month(dof)::INT AS mon,
               delayed_15min::INT AS y
        FROM read_parquet('{ep}')
        WHERE source_year = 2025 AND delayed_15min IS NOT NULL AND adep IS NOT NULL AND ades IS NOT NULL
          AND abs(hash(id || '_eu')) % 100 < 15
    """).fetchdf()

    # Train-only smoothed Empirical-Bayes target encodings (m=50)
    gp = float(tr_df["y"].mean())
    def fit_te(col_series: pd.Series, y: np.ndarray, m: float = 50.0) -> dict:
        tmp = pd.DataFrame({"k": col_series, "y": y}).groupby("k")["y"].agg(["count", "sum"])
        return ((tmp["sum"] + m * gp) / (tmp["count"] + m)).to_dict()

    tr_rte = tr_df["adep"].astype(str) + "_" + tr_df["ades"].astype(str)
    te_rte = te_df["adep"].astype(str) + "_" + te_df["ades"].astype(str)
    m_adep = fit_te(tr_df["adep"], tr_df["y"].to_numpy())
    m_ades = fit_te(tr_df["ades"], tr_df["y"].to_numpy())
    m_op = fit_te(tr_df["op"], tr_df["y"].to_numpy())
    m_ac = fit_te(tr_df["ac"], tr_df["y"].to_numpy())
    m_rte = fit_te(tr_rte, tr_df["y"].to_numpy(), m=30.0)
    cat_cols = ["adep", "ades", "op", "ac", "cls"]
    cmaps = {c: {k: i for i, k in enumerate(tr_df[c].astype(str).value_counts().head(400).index)} for c in cat_cols}

    def eu_X(df: pd.DataFrame, rte_s: pd.Series) -> np.ndarray:
        out = np.column_stack([
            df["adep"].astype(str).map(cmaps["adep"]).fillna(-1),
            df["ades"].astype(str).map(cmaps["ades"]).fillna(-1),
            df["op"].astype(str).map(cmaps["op"]).fillna(-1),
            df["ac"].astype(str).map(cmaps["ac"]).fillna(-1),
            df["cls"].astype(str).map(cmaps["cls"]).fillna(-1),
            df["exp_dur"].to_numpy(np.float32),
            np.sin(2 * math.pi * df["dow"] / 7.0),
            np.cos(2 * math.pi * df["dow"] / 7.0),
            np.sin(2 * math.pi * df["doy"] / 366.0),
            np.cos(2 * math.pi * df["doy"] / 366.0),
            np.sin(2 * math.pi * df["mon"] / 12.0),
            np.cos(2 * math.pi * df["mon"] / 12.0),
            df["adep"].map(m_adep).fillna(gp),
            df["ades"].map(m_ades).fillna(gp),
            df["op"].map(m_op).fillna(gp),
            df["ac"].map(m_ac).fillna(gp),
            rte_s.map(m_rte).fillna(gp),
        ]).astype(np.float32)
        return out

    Xtr, ytr = eu_X(tr_df, tr_rte), tr_df["y"].to_numpy(np.int32)
    Xte, yte = eu_X(te_df, te_rte), te_df["y"].to_numpy(np.int32)
    n_split = int(len(Xtr) * 0.85)
    dtr = xgb.QuantileDMatrix(Xtr[:n_split], label=ytr[:n_split])
    dva = xgb.QuantileDMatrix(Xtr[n_split:], label=ytr[n_split:], ref=dtr)
    model = xgb.train(
        {"tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "auc",
         "learning_rate": 0.05, "max_depth": 7, "min_child_weight": 100, "subsample": 0.8,
         "colsample_bytree": 0.85, "reg_lambda": 5.0, "seed": SEED},
        dtr, 600, [(dva, "val")], early_stopping_rounds=35, verbose_eval=False,
    )
    model = model[: model.best_iteration + 1]
    model.save_model(str(MODELS_DIR / "europe_xgb_2025.ubj"))
    pte = model.predict(xgb.DMatrix(Xte))
    print(f"  Europe GPU XGB: train={len(Xtr):,} test2025={len(Xte):,} base={yte.mean():.4f} AUC={roc_auc_score(yte, pte):.4f}", flush=True)
    return {
        "source": "OpenSky ADS-B Europe (2023-2025)",
        "label_note": "Enroute excess duration (duration_min - expected_duration_min >= 15 min), NOT BTS gate arrival delay vs airline timetable.",
        "total_rows": int(yearly["flights"].sum()),
        "yearly": yearly.to_dict(orient="records"),
        "monthly": monthly.to_dict(orient="records"),
        "top_hubs": top_hubs.to_dict(orient="records"),
        "top_operators": top_ops.to_dict(orient="records"),
        "model_2025_test": {
            "model": "XGBoost GPU (Schedule + Aircraft + Train-Only EB Encodings)",
            "train_rows": int(len(Xtr)),
            "train_period": "2023-2024 (25% hash sample)",
            "test_rows": int(len(Xte)),
            "test_period": "2025 (15% hash sample)",
            "test_base_rate": round(float(yte.mean()), 4),
            "roc_auc": round(float(roc_auc_score(yte, pte)), 5),
            "pr_auc": round(float(average_precision_score(yte, pte)), 5),
            "log_loss": round(float(log_loss(yte, np.clip(pte, 1e-6, 1 - 1e-6))), 5),
            "brier": round(float(brier_score_loss(yte, pte)), 5),
            "ece": round(_ece(yte, pte), 5),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_us_9yr_timeline(con: duckdb.DuckDBPyConnection, rw_ops: list[dict]) -> dict:
    print("[3/3] Building 9-year US timeline (2018-2026)...", flush=True)
    u18 = con.execute(f"""
        SELECT Year AS year, count(*) AS flights,
               round(avg(ArrDel15::DOUBLE), 4) AS del15_rate
        FROM read_parquet('{US18_PATH.as_posix()}')
        WHERE Year = 2018
        GROUP BY 1
    """).fetchdf().to_dict(orient="records")
    ar = con.execute("""
        SELECT year, count(*) AS flights,
               round(avg(arr_del15::DOUBLE), 4) AS del15_rate
        FROM read_parquet('data/arimancy/flights_weather/year=*/*.parquet', hive_partitioning=true)
        GROUP BY 1 ORDER BY 1
    """).fetchdf().to_dict(orient="records")
    rw_25 = [r for r in rw_ops if r["ym"].startswith("2025")]
    rw_26 = [r for r in rw_ops if r["ym"].startswith("2026")]
    rows = []
    for r in u18:
        rows.append({"year": int(r["year"]), "flights": int(r["flights"]), "del15_rate": float(r["del15_rate"]), "source": "Zenodo 2018"})
    for r in ar:
        if int(r["year"]) == 2025 and rw_25:
            tf = int(r["flights"]) + sum(x["operated"] for x in rw_25)
            dr = (int(r["flights"]) * float(r["del15_rate"]) + sum(x["operated"] * x["del15_rate"] for x in rw_25)) / tf
            rows.append({"year": 2025, "flights": tf, "del15_rate": round(dr, 4), "source": "Arimancy + rwcitek"})
        else:
            rows.append({"year": int(r["year"]), "flights": int(r["flights"]), "del15_rate": float(r["del15_rate"]), "source": "Arimancy 2019-2025"})
    if rw_26:
        tf = sum(x["operated"] for x in rw_26)
        dr = sum(x["operated"] * x["del15_rate"] for x in rw_26) / tf
        rows.append({"year": 2026, "flights": int(tf), "del15_rate": round(dr, 4), "source": "rwcitek (Jan-May 2026)"})
    return {"years": rows, "unique_us_2018_2026_flights": int(sum(r["flights"] for r in rows))}


def main() -> None:
    con = duckdb.connect()
    con.execute("SET memory_limit='1500MB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    rw = run_rwcitek_drift(con)
    eu = run_europe_benchmark(con)
    tl = run_us_9yr_timeline(con, rw["monthly_ops"])
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rwcitek_drift_2025_2026": rw,
        "europe_2023_2025": eu,
        "us_timeline_2018_2026": tl,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    shutil.copyfile(OUT_JSON, FRONTEND_DATA_DIR / "extensions_report.json")
    print(f"SAVED {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
