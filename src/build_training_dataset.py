"""Out-of-core DuckDB feature engineering & lakehouse analytics builder (Part 1+2)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    FLIGHTS_WEATHER_DIR,
    LEGACY_FLIGHTS_CSV,
    PROCESSED_DIR,
    RWCITEK_DIR,
    SEED,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    is_forbidden_column,
)

TRAIN_SAMPLE_N = 1_600_000
VAL_SAMPLE_N = 350_000
TEST_SAMPLE_N = 450_000


def clamp(col: str, missing: float, *, lo: float | None = None, hi: float | None = None) -> str:
    """SQL that fills a missing value first and clips second.

    DuckDB's LEAST and GREATEST skip NULLs, so clipping first turns a missing
    reading into the clip limit: no snow report became 100 cm of snow.
    """
    x = f"COALESCE({col}, {float(missing)})"
    if lo is not None:
        x = f"GREATEST({x}, {float(lo)})"
    return x if hi is None else f"LEAST({x}, {float(hi)})"


def compute_rolling_congestion_table() -> pd.DataFrame:
    """Strictly causal rolling congestion [t-w..t-1], 1-hop graph mass, and lagged ST-GNN fusion."""
    print("2/6 Building strictly causal rolling congestion & 1-hop graph diffusion table...", flush=True)
    data = np.load(PROCESSED_DIR / "stgnn_tensor.npz", allow_pickle=True)
    X_raw = data["X"].astype(np.float32)
    A_bwd = data["A_bwd"].astype(np.float32)
    nodes = data["nodes"].tolist()
    t0_h = int(data["t0_epoch_hour"])
    T, N, _ = X_raw.shape

    stgnn_path = PROCESSED_DIR / "stgnn_node_preds.npz"
    if stgnn_path.exists():
        st = np.load(stgnn_path, allow_pickle=True)
        st_del = st["pred_del"].astype(np.float32)
        st_min = st["pred_min"].astype(np.float32)
        print("   Fusing real Graph WaveNet ST-GNN +1h/+3h/+6h predictions!", flush=True)
    else:
        st_del = np.zeros((T, N, 3), dtype=np.float32)
        st_min = np.zeros((T, N, 3), dtype=np.float32)

    dep_n = np.expm1(X_raw[:, :, 0])
    dep_del_cnt = X_raw[:, :, 1] * dep_n
    dep_dsum = X_raw[:, :, 2] * dep_n

    def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr.astype(np.float64), axis=0)])
        out = np.zeros_like(arr, dtype=np.float32)
        out[w:] = (cs[w:-1] - cs[:-w - 1]).astype(np.float32)
        for k in range(1, min(w, len(arr))):
            out[k] = cs[k].astype(np.float32)
        return out

    n1, d1 = rolling_sum(dep_n, 1), rolling_sum(dep_del_cnt, 1)
    n3, d3, s3 = rolling_sum(dep_n, 3), rolling_sum(dep_del_cnt, 3), rolling_sum(dep_dsum, 3)
    n6, d6 = rolling_sum(dep_n, 6), rolling_sum(dep_del_cnt, 6)

    prior_rate, m = 0.20, 8.0
    roll_1h_rate = (d1 + m * prior_rate) / (n1 + m)
    roll_3h_rate = (d3 + m * prior_rate) / (n3 + m)
    roll_6h_rate = (d6 + m * prior_rate) / (n6 + m)
    roll_3h_mean = s3 / (n3 + m)

    nas_n3 = n3.sum(axis=1, keepdims=True)
    nas_3h_rate = (d3.sum(axis=1, keepdims=True) / np.maximum(nas_n3, 1.0)).astype(np.float32)
    nas_3h_mean = (s3.sum(axis=1, keepdims=True) / np.maximum(nas_n3, 1.0)).astype(np.float32)

    upstream_3h = (roll_3h_rate @ A_bwd.T).astype(np.float32)

    st_del_lag = np.zeros_like(st_del)
    st_min_lag = np.zeros_like(st_min)
    st_del_lag[1:] = st_del[:-1]
    st_min_lag[1:] = st_min[:-1]

    tidx_grid = np.repeat(np.arange(T, dtype=np.int32) + t0_h, N)
    iata_grid = np.tile(np.array(nodes), T)
    df = pd.DataFrame({
        "epoch_hour": tidx_grid,
        "iata": iata_grid,
        "roll_1h_del15": roll_1h_rate.reshape(-1).astype(np.float32),
        "roll_3h_del15": roll_3h_rate.reshape(-1).astype(np.float32),
        "roll_6h_del15": roll_6h_rate.reshape(-1).astype(np.float32),
        "roll_3h_mean_delay": roll_3h_mean.reshape(-1).astype(np.float32),
        "roll_3h_dep_vol": np.log1p(n3.reshape(-1)).astype(np.float32),
        "upstream_neighbor_del15_3h": upstream_3h.reshape(-1).astype(np.float32),
        "stgnn_del15_h1": st_del_lag[:, :, 0].reshape(-1).astype(np.float32),
        "stgnn_del15_h3": st_del_lag[:, :, 1].reshape(-1).astype(np.float32),
        "stgnn_del15_h6": st_del_lag[:, :, 2].reshape(-1).astype(np.float32),
        "stgnn_min_h1": st_min_lag[:, :, 0].reshape(-1).astype(np.float32),
        "stgnn_min_h3": st_min_lag[:, :, 1].reshape(-1).astype(np.float32),
    })
    df.to_parquet(PROCESSED_DIR / "causal_congestion_stgnn.parquet", index=False, compression="zstd")

    nas_df = pd.DataFrame({
        "epoch_hour": np.arange(T, dtype=np.int32) + t0_h,
        "nas_roll_3h_del15": nas_3h_rate.reshape(-1).astype(np.float32),
        "nas_roll_3h_mean_delay": nas_3h_mean.reshape(-1).astype(np.float32),
    })
    nas_df.to_parquet(PROCESSED_DIR / "nas_stress_hourly.parquet", index=False, compression="zstd")
    return nas_df


def build_lakehouse_analytics(con: duckdb.Connection, fw_glob: str) -> dict:
    """Exact 100%-corpus KPIs across ALL 42.84M+ weather-joined flights + 2025-08..2026-05 extension."""
    print("1/6 Computing 100%-corpus lakehouse analytics across ALL 42.84M flights...", flush=True)
    yearly = con.execute(f"""
        SELECT CAST(year AS INTEGER) AS year, COUNT(*)::BIGINT AS total_flights,
               SUM(CASE WHEN cancelled THEN 1 ELSE 0 END)::BIGINT AS cancelled,
               SUM(CASE WHEN diverted THEN 1 ELSE 0 END)::BIGINT AS diverted,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_del15 IS NOT NULL THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN dep_delay_min END) AS mean_dep_delay,
               SUM(CASE WHEN wx_origin_thunderstorm THEN 1 ELSE 0 END)::BIGINT AS ts_flights,
               SUM(CASE WHEN wx_origin_flight_category_ordinal >= 2 THEN 1 ELSE 0 END)::BIGINT AS ifr_lifr_flights
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        GROUP BY year ORDER BY year
    """).fetchdf()

    monthly = con.execute(f"""
        SELECT strftime(flight_date_local_origin, '%Y-%m') AS ym, COUNT(*)::BIGINT AS flights,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_del15 IS NOT NULL THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay,
               AVG(CASE WHEN cancelled THEN 1.0 ELSE 0.0 END) AS cancel_rate
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        GROUP BY ym ORDER BY ym
    """).fetchdf()

    carriers = con.execute(f"""
        SELECT operating_carrier AS carrier, ANY_VALUE(operating_carrier_name) AS name, COUNT(*)::BIGINT AS flights,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_del15 IS NOT NULL THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay,
               AVG(CASE WHEN cancelled THEN 1.0 ELSE 0.0 END) AS cancel_rate
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        GROUP BY operating_carrier HAVING COUNT(*) >= 100000 ORDER BY flights DESC
    """).fetchdf()

    by_fcat = con.execute(f"""
        SELECT CASE COALESCE(CAST(wx_origin_flight_category_ordinal AS INTEGER), -1)
                   WHEN 0 THEN 'VFR' WHEN 1 THEN 'MVFR' WHEN 2 THEN 'IFR' WHEN 3 THEN 'LIFR' ELSE 'Unknown' END AS flight_cat,
               COUNT(*)::BIGINT AS flights,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_del15 IS NOT NULL THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay,
               AVG(CASE WHEN cancelled THEN 1.0 ELSE 0.0 END) AS cancel_rate
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        GROUP BY 1 ORDER BY del15_rate
    """).fetchdf()

    by_hour = con.execute(f"""
        SELECT EXTRACT(HOUR FROM sched_dep_local)::INTEGER AS dep_hour, COUNT(*)::BIGINT AS flights,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_del15 IS NOT NULL THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        GROUP BY 1 ORDER BY 1
    """).fetchdf()

    ext_glob = str(RWCITEK_DIR / "year=*" / "*.parquet").replace("\\", "/")
    ext_info = {"available": False, "rows": 0}
    if any(RWCITEK_DIR.rglob("*.parquet")):
        try:
            es = con.execute(f"""
                SELECT COUNT(*)::BIGINT AS rows, MIN(FlightDate) AS min_date, MAX(FlightDate) AS max_date,
                       AVG(CASE WHEN Cancelled=0 AND Diverted=0 AND ArrDel15 IS NOT NULL THEN CAST(ArrDel15 AS DOUBLE) END) AS del15_rate
                FROM read_parquet('{ext_glob}', union_by_name=true)
                WHERE FlightDate >= DATE '2025-08-01'
            """).fetchdf().iloc[0].to_dict()
            ext_info = {"available": True, "rows": int(es["rows"]), "min_date": str(es["min_date"]),
                        "max_date": str(es["max_date"]), "del15_rate": round(float(es["del15_rate"] or 0.0), 4)}
        except Exception as e:
            print(f"   [WARN] rwcitek ext stats: {e}", flush=True)

    fw_bytes = sum(p.stat().st_size for p in FLIGHTS_WEATHER_DIR.rglob("*.parquet"))
    wx_bytes = (FLIGHTS_WEATHER_DIR.parent / "airport_hourly_weather.parquet").stat().st_size
    rw_bytes = sum(p.stat().st_size for p in RWCITEK_DIR.rglob("*.parquet")) if RWCITEK_DIR.exists() else 0
    leg_bytes = LEGACY_FLIGHTS_CSV.stat().st_size if LEGACY_FLIGHTS_CSV.exists() else 0
    total_fw_rows = int(yearly["total_flights"].sum())
    sample_csv_bytes = len(con.execute(f"SELECT * FROM read_parquet('{fw_glob}', hive_partitioning=true) LIMIT 10000").fetchdf().to_csv(index=False).encode("utf-8"))
    est_csv_gb = round((sample_csv_bytes / 10000) * total_fw_rows / (1024**3), 2)

    analytics = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_arimancy_flights": total_fw_rows,
        "total_ext_2025_2026_flights": int(ext_info["rows"]),
        "total_legacy_2015_flights": 5_819_079,
        "grand_total_flights": total_fw_rows + int(ext_info["rows"]) + 5_819_079,
        "num_columns": 211,
        "weather_observations": 22_285_324,
        "parquet_flights_gb": round(fw_bytes / (1024**3), 2),
        "parquet_weather_gb": round(wx_bytes / (1024**3), 2),
        "parquet_ext_2025_2026_gb": round(rw_bytes / (1024**3), 2),
        "legacy_csv_gb": round(leg_bytes / (1024**3), 2),
        "estimated_uncompressed_csv_gb": est_csv_gb,
        "extension_2025_2026": ext_info,
        "yearly": yearly.to_dict(orient="records"),
        "monthly": monthly.to_dict(orient="records"),
        "carriers": carriers.to_dict(orient="records"),
        "by_flight_category": by_fcat.to_dict(orient="records"),
        "by_dep_hour": by_hour.to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "lakehouse_analytics.json").write_text(json.dumps(analytics, indent=2, default=str), encoding="utf-8")
    print(f"   Total Arimancy={total_fw_rows:,} ({analytics['parquet_flights_gb']} GB Parquet ≈ {est_csv_gb} GB uncompressed CSV!) | Ext 2025-26={ext_info['rows']:,}", flush=True)
    return analytics


def compute_train_target_encodings(con: duckdb.Connection, fw_glob: str) -> None:
    print("3/6 Computing Empirical-Bayes target encodings strictly on TRAIN (2019-2024-06)...", flush=True)
    bw = f"flight_date_local_origin BETWEEN DATE '{TRAIN_START}' AND DATE '{TRAIN_END}' AND cancelled=false AND diverted=false AND arr_del15 IS NOT NULL AND arr_delay_min IS NOT NULL"
    gp, gmu = [float(x) for x in con.execute(f"SELECT AVG(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END), AVG(LEAST(GREATEST(arr_delay_min,-30.0),240.0)) FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw}").fetchone()]
    M = 100.0
    mp = f"CAST({M * gp:.8f} AS DOUBLE)"
    mmu = f"CAST({M * gmu:.8f} AS DOUBLE)"
    p = lambda name: str(PROCESSED_DIR / name).replace("\\", "/")
    con.execute(f"COPY (SELECT operating_carrier, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_carrier_del15 FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1) TO '{p('te_carrier.parquet')}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT origin_iata, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_origin_del15 FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1) TO '{p('te_origin.parquet')}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT dest_iata, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_dest_del15 FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1) TO '{p('te_dest.parquet')}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT origin_iata, dest_iata, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_route_del15, ((SUM(LEAST(GREATEST(arr_delay_min,-30.0),240.0))+{mmu})/(COUNT(*)+{M}))::FLOAT AS te_route_mean_arr_delay FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1,2) TO '{p('te_route.parquet')}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT operating_carrier, EXTRACT(HOUR FROM sched_dep_local)::INTEGER AS dep_hr, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_carrier_hour_del15 FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1,2) TO '{p('te_carrier_hour.parquet')}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT origin_iata, month::INTEGER AS month_i, ((SUM(CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END)+{mp})/(COUNT(*)+{M}))::FLOAT AS te_origin_month_del15 FROM read_parquet('{fw_glob}', hive_partitioning=true) WHERE {bw} GROUP BY 1,2) TO '{p('te_origin_month.parquet')}' (FORMAT PARQUET)")
    (ARTIFACTS_DIR / "train_priors.json").write_text(json.dumps({"global_del15_rate": gp, "global_mean_arr_delay": gmu, "smoothing_m": M}), encoding="utf-8")

def extract_split(con: duckdb.Connection, fw_glob: str, start_date: str, end_date: str, sample_n: int, out_name: str, seed: int) -> dict:
    print(f"   Extracting {out_name} ({start_date}..{end_date}, target n={sample_n:,})...", flush=True)
    priors = json.loads((ARTIFACTS_DIR / "train_priors.json").read_text(encoding="utf-8"))
    gp, gmu = priors["global_del15_rate"], priors["global_mean_arr_delay"]
    p = lambda name: str(PROCESSED_DIR / name).replace("\\", "/")

    n_total = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{fw_glob}', hive_partitioning=true)
        WHERE flight_date_local_origin BETWEEN DATE '{start_date}' AND DATE '{end_date}'
          AND cancelled=false AND diverted=false AND arr_del15 IS NOT NULL AND arr_delay_min IS NOT NULL
    """).fetchone()[0]
    frac = min(1.0, (sample_n * 1.04) / max(n_total, 1))
    thresh = int(frac * 1_000_000)
    out_path = p(f"{out_name}.parquet")

    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT
                    f.flight_date_local_origin, f.operating_carrier, f.origin_iata, f.dest_iata,
                    EXTRACT(HOUR FROM f.sched_dep_local)::INTEGER AS dep_hr,
                    (EXTRACT(HOUR FROM f.sched_dep_local)*60 + EXTRACT(MINUTE FROM f.sched_dep_local))::DOUBLE AS dep_min_day,
                    (EXTRACT(HOUR FROM f.sched_arr_local)*60 + EXTRACT(MINUTE FROM f.sched_arr_local))::DOUBLE AS arr_min_day,
                    f.day_of_week::DOUBLE AS dow, f.day_of_year::DOUBLE AS doy,
                    f.month::INTEGER AS month_i, CAST(f.year AS INTEGER) AS year_i,
                    (EPOCH(date_trunc('hour', f.sched_dep_utc))::BIGINT // 3600)::INTEGER AS epoch_hour,
                    COALESCE(f.crs_elapsed_min, 120.0)::FLOAT AS crs_elapsed_min,
                    COALESCE(f.distance_miles, 800.0)::FLOAT AS distance_miles,
                    CASE WHEN f.is_us_federal_holiday THEN 1.0 ELSE 0.0 END::FLOAT AS is_us_federal_holiday,
                    COALESCE(f.days_to_nearest_holiday, 14.0)::FLOAT AS days_to_nearest_holiday,
                    CASE WHEN f.is_holiday_travel_window THEN 1.0 ELSE 0.0 END::FLOAT AS is_holiday_travel_window,
                    COALESCE(f.origin_sched_departures_this_hour, 0)::FLOAT AS origin_sched_departures_this_hour,
                    COALESCE(f.dest_sched_arrivals_this_hour, 0)::FLOAT AS dest_sched_arrivals_this_hour,
                    COALESCE(f.origin_sched_departures_this_day, 0)::FLOAT AS origin_sched_departures_this_day,
                    CASE WHEN f.prior_leg_available THEN 1.0 ELSE 0.0 END::FLOAT AS prior_leg_available,
                    {clamp("f.prior_leg_arr_delay_min", 0, lo=-40, hi=300)}::FLOAT AS prior_leg_arr_delay_min,
                    {clamp("f.prior_leg_turnaround_min", 90, lo=15, hi=480)}::FLOAT AS prior_leg_turnaround_min,
                    COALESCE(f.wx_origin_temp_c, 15.0)::FLOAT AS wx_origin_temp_c,
                    COALESCE(f.wx_origin_dewpoint_c, 8.0)::FLOAT AS wx_origin_dewpoint_c,
                    COALESCE(f.wx_origin_relative_humidity_pct, 60.0)::FLOAT AS wx_origin_relative_humidity_pct,
                    COALESCE(f.wx_origin_wind_speed_ms, 3.0)::FLOAT AS wx_origin_wind_speed_ms,
                    COALESCE(f.wx_origin_wind_gust_ms, 0.0)::FLOAT AS wx_origin_wind_gust_ms,
                    f.wx_origin_wind_dir_deg::FLOAT AS wx_origin_wind_dir_deg,
                    {clamp("f.wx_origin_visibility_m", 16000, hi=20000)}::FLOAT AS wx_origin_visibility_m,
                    {clamp("f.wx_origin_ceiling_m", 12000, hi=12000)}::FLOAT AS wx_origin_ceiling_m,
                    CASE WHEN f.wx_origin_ceiling_unlimited THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_ceiling_unlimited,
                    COALESCE(f.wx_origin_sea_level_pressure_hpa, 1013.25)::FLOAT AS wx_origin_sea_level_pressure_hpa,
                    {clamp("f.wx_origin_precip_1h_mm", 0, hi=80)}::FLOAT AS wx_origin_precip_1h_mm,
                    {clamp("f.wx_origin_snow_depth_cm", 0, hi=100)}::FLOAT AS wx_origin_snow_depth_cm,
                    COALESCE(f.wx_origin_sky_cover_oktas, 4.0)::FLOAT AS wx_origin_sky_cover_oktas,
                    CASE WHEN f.wx_origin_thunderstorm THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_thunderstorm,
                    CASE WHEN f.wx_origin_snow THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_snow,
                    CASE WHEN f.wx_origin_freezing_precip THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_freezing_precip,
                    CASE WHEN f.wx_origin_fog THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_fog,
                    CASE WHEN f.wx_origin_rain THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_rain,
                    COALESCE(f.wx_origin_flight_category_ordinal, 0.0)::FLOAT AS wx_origin_flight_category_ordinal,
                    COALESCE(f.wx_origin_speci_count_1h, 0)::FLOAT AS wx_origin_speci_count_1h,
                    CASE WHEN f.wx_origin_obs_missing THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_obs_missing,
                    COALESCE(f.wx_origin_m1_flight_category_ordinal, 0.0)::FLOAT AS wx_origin_m1_flight_category_ordinal,
                    COALESCE(f.wx_origin_m1_speci_count_1h, 0)::FLOAT AS wx_origin_m1_speci_count_1h,
                    COALESCE(f.wx_origin_m1_wind_speed_ms, 3.0)::FLOAT AS wx_origin_m1_wind_speed_ms,
                    {clamp("f.wx_origin_m1_visibility_m", 16000, hi=20000)}::FLOAT AS wx_origin_m1_visibility_m,
                    {clamp("f.wx_origin_m1_precip_1h_mm", 0, hi=80)}::FLOAT AS wx_origin_m1_precip_1h_mm,
                    COALESCE(f.wx_origin_m3_wind_speed_ms, 3.0)::FLOAT AS wx_origin_m3_wind_speed_ms,
                    {clamp("f.wx_origin_m3_visibility_m", 16000, hi=20000)}::FLOAT AS wx_origin_m3_visibility_m,
                    {clamp("f.wx_origin_m3_precip_1h_mm", 0, hi=80)}::FLOAT AS wx_origin_m3_precip_1h_mm,
                    COALESCE(f.wx_origin_m3_flight_category_ordinal, 0.0)::FLOAT AS wx_origin_m3_flight_category_ordinal,
                    CASE WHEN f.wx_origin_m3_thunderstorm THEN 1.0 ELSE 0.0 END::FLOAT AS wx_origin_m3_thunderstorm,
                    COALESCE(f.wx_origin_m3_speci_count_1h, 0)::FLOAT AS wx_origin_m3_speci_count_1h,
                    COALESCE(f.wx_origin_m6_flight_category_ordinal, 0.0)::FLOAT AS wx_origin_m6_flight_category_ordinal,
                    COALESCE(f.wx_origin_m6_wind_speed_ms, 3.0)::FLOAT AS wx_origin_m6_wind_speed_ms,
                    {clamp("f.wx_origin_m6_visibility_m", 16000, hi=20000)}::FLOAT AS wx_origin_m6_visibility_m,
                    {clamp("f.wx_origin_m6_precip_1h_mm", 0, hi=80)}::FLOAT AS wx_origin_m6_precip_1h_mm,
                    COALESCE(f.wx_origin_m6_speci_count_1h, 0)::FLOAT AS wx_origin_m6_speci_count_1h,
                    COALESCE(f.wx_dest_temp_c, 15.0)::FLOAT AS wx_dest_temp_c,
                    COALESCE(f.wx_dest_dewpoint_c, 8.0)::FLOAT AS wx_dest_dewpoint_c,
                    COALESCE(f.wx_dest_relative_humidity_pct, 60.0)::FLOAT AS wx_dest_relative_humidity_pct,
                    COALESCE(f.wx_dest_wind_speed_ms, 3.0)::FLOAT AS wx_dest_wind_speed_ms,
                    COALESCE(f.wx_dest_wind_gust_ms, 0.0)::FLOAT AS wx_dest_wind_gust_ms,
                    f.wx_dest_wind_dir_deg::FLOAT AS wx_dest_wind_dir_deg,
                    {clamp("f.wx_dest_visibility_m", 16000, hi=20000)}::FLOAT AS wx_dest_visibility_m,
                    {clamp("f.wx_dest_ceiling_m", 12000, hi=12000)}::FLOAT AS wx_dest_ceiling_m,
                    CASE WHEN f.wx_dest_ceiling_unlimited THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_ceiling_unlimited,
                    COALESCE(f.wx_dest_sea_level_pressure_hpa, 1013.25)::FLOAT AS wx_dest_sea_level_pressure_hpa,
                    {clamp("f.wx_dest_precip_1h_mm", 0, hi=80)}::FLOAT AS wx_dest_precip_1h_mm,
                    {clamp("f.wx_dest_snow_depth_cm", 0, hi=100)}::FLOAT AS wx_dest_snow_depth_cm,
                    COALESCE(f.wx_dest_sky_cover_oktas, 4.0)::FLOAT AS wx_dest_sky_cover_oktas,
                    CASE WHEN f.wx_dest_thunderstorm THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_thunderstorm,
                    CASE WHEN f.wx_dest_snow THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_snow,
                    CASE WHEN f.wx_dest_freezing_precip THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_freezing_precip,
                    CASE WHEN f.wx_dest_fog THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_fog,
                    CASE WHEN f.wx_dest_rain THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_rain,
                    COALESCE(f.wx_dest_flight_category_ordinal, 0.0)::FLOAT AS wx_dest_flight_category_ordinal,
                    COALESCE(f.wx_dest_speci_count_1h, 0)::FLOAT AS wx_dest_speci_count_1h,
                    CASE WHEN f.wx_dest_obs_missing THEN 1.0 ELSE 0.0 END::FLOAT AS wx_dest_obs_missing,
                    COALESCE(f.wx_dest_m3_flight_category_ordinal, 0.0)::FLOAT AS wx_dest_m3_flight_category_ordinal,
                    COALESCE(f.wx_dest_m3_wind_speed_ms, 3.0)::FLOAT AS wx_dest_m3_wind_speed_ms,
                    {clamp("f.wx_dest_m3_visibility_m", 16000, hi=20000)}::FLOAT AS wx_dest_m3_visibility_m,
                    CASE WHEN f.arr_del15 THEN 1 ELSE 0 END::TINYINT AS y_del15,
                    CASE WHEN f.arr_delay_min >= 60 THEN 1 ELSE 0 END::TINYINT AS y_del60,
                    LEAST(GREATEST(f.arr_delay_min, -60.0), 360.0)::FLOAT AS y_arr_delay_min,
                    LEAST(GREATEST(COALESCE(f.dep_delay_min, 0.0), -60.0), 360.0)::FLOAT AS audit_dep_delay_min
                FROM read_parquet('{fw_glob}', hive_partitioning=true) f
                WHERE f.flight_date_local_origin BETWEEN DATE '{start_date}' AND DATE '{end_date}'
                  AND f.cancelled=false AND f.diverted=false
                  AND f.arr_del15 IS NOT NULL AND f.arr_delay_min IS NOT NULL
                  AND (ABS(HASH(f.operating_carrier || COALESCE(f.flight_number,'') || CAST(f.sched_dep_utc AS VARCHAR) || f.origin_iata || '{seed}')) % 1000000) < {thresh}
                LIMIT {sample_n}
            )
            SELECT
                b.flight_date_local_origin, b.year_i, b.month_i,
                b.operating_carrier, b.origin_iata, b.dest_iata,
                b.crs_elapsed_min, b.distance_miles,
                (b.distance_miles / GREATEST(b.crs_elapsed_min, 15.0))::FLOAT AS sched_block_speed,
                SIN(2*PI()*b.dep_min_day/1440.0)::FLOAT AS dep_hour_sin, COS(2*PI()*b.dep_min_day/1440.0)::FLOAT AS dep_hour_cos,
                SIN(2*PI()*b.arr_min_day/1440.0)::FLOAT AS arr_hour_sin, COS(2*PI()*b.arr_min_day/1440.0)::FLOAT AS arr_hour_cos,
                SIN(2*PI()*b.dow/7.0)::FLOAT AS dow_sin, COS(2*PI()*b.dow/7.0)::FLOAT AS dow_cos,
                SIN(2*PI()*b.doy/366.0)::FLOAT AS doy_sin, COS(2*PI()*b.doy/366.0)::FLOAT AS doy_cos,
                SIN(2*PI()*b.month_i/12.0)::FLOAT AS month_sin, COS(2*PI()*b.month_i/12.0)::FLOAT AS month_cos,
                CASE WHEN b.dow >= 6 THEN 1.0 ELSE 0.0 END::FLOAT AS is_weekend,
                CASE WHEN b.dep_hr >= 22 OR b.dep_hr <= 4 THEN 1.0 ELSE 0.0 END::FLOAT AS is_redeye,
                CASE WHEN b.dep_hr BETWEEN 6 AND 9 THEN 1.0 ELSE 0.0 END::FLOAT AS is_morning_bank,
                CASE WHEN b.dep_hr BETWEEN 16 AND 20 THEN 1.0 ELSE 0.0 END::FLOAT AS is_evening_bank,
                b.is_us_federal_holiday, b.days_to_nearest_holiday, b.is_holiday_travel_window,
                CASE WHEN b.year_i = 2020 THEN 1.0 ELSE 0.0 END::FLOAT AS is_covid_regime,
                b.origin_sched_departures_this_hour, b.dest_sched_arrivals_this_hour, b.origin_sched_departures_this_day,
                b.prior_leg_available, b.prior_leg_arr_delay_min, b.prior_leg_turnaround_min,
                (b.prior_leg_turnaround_min / GREATEST(b.prior_leg_arr_delay_min, 1.0))::FLOAT AS prior_leg_slack_ratio,
                CASE WHEN b.prior_leg_available > 0.5 AND b.prior_leg_arr_delay_min >= 15.0 THEN 1.0 ELSE 0.0 END::FLOAT AS prior_leg_is_late15,
                CASE WHEN b.prior_leg_available > 0.5 AND b.prior_leg_turnaround_min <= 45.0 THEN 1.0 ELSE 0.0 END::FLOAT AS prior_leg_tight_turn,
                b.wx_origin_temp_c, b.wx_origin_dewpoint_c, b.wx_origin_relative_humidity_pct,
                b.wx_origin_wind_speed_ms, b.wx_origin_wind_gust_ms, b.wx_origin_visibility_m,
                b.wx_origin_ceiling_m, b.wx_origin_ceiling_unlimited, b.wx_origin_sea_level_pressure_hpa,
                b.wx_origin_precip_1h_mm, b.wx_origin_snow_depth_cm, b.wx_origin_sky_cover_oktas,
                b.wx_origin_thunderstorm, b.wx_origin_snow, b.wx_origin_freezing_precip,
                b.wx_origin_fog, b.wx_origin_rain, b.wx_origin_flight_category_ordinal,
                b.wx_origin_speci_count_1h, b.wx_origin_obs_missing,
                b.wx_origin_m1_flight_category_ordinal, b.wx_origin_m1_wind_speed_ms, b.wx_origin_m1_visibility_m, b.wx_origin_m1_precip_1h_mm, b.wx_origin_m1_speci_count_1h,
                b.wx_origin_m3_wind_speed_ms, b.wx_origin_m3_visibility_m, b.wx_origin_m3_precip_1h_mm,
                b.wx_origin_m3_flight_category_ordinal, b.wx_origin_m3_thunderstorm, b.wx_origin_m3_speci_count_1h,
                b.wx_origin_m6_flight_category_ordinal, b.wx_origin_m6_wind_speed_ms, b.wx_origin_m6_visibility_m, b.wx_origin_m6_precip_1h_mm, b.wx_origin_m6_speci_count_1h,
                (b.wx_origin_wind_speed_ms - b.wx_origin_m3_wind_speed_ms)::FLOAT AS origin_wind_delta_3h,
                (b.wx_origin_visibility_m - b.wx_origin_m3_visibility_m)::FLOAT AS origin_vis_delta_3h,
                (b.wx_origin_flight_category_ordinal - b.wx_origin_m3_flight_category_ordinal)::FLOAT AS origin_fcat_delta_3h,
                (b.wx_origin_speci_count_1h + b.wx_origin_m1_speci_count_1h + b.wx_origin_m3_speci_count_1h + b.wx_origin_m6_speci_count_1h)::FLOAT AS origin_speci_sum_4h,
                (b.wx_origin_flight_category_ordinal*2.0 + b.wx_origin_thunderstorm*4.0 + b.wx_origin_freezing_precip*5.0 + b.wx_origin_snow*2.5 + b.wx_origin_fog*1.5 + LEAST(b.wx_origin_precip_1h_mm,20.0)*0.2 + LEAST(b.wx_origin_wind_gust_ms,30.0)*0.1)::FLOAT AS origin_wx_severity,
                b.wx_dest_temp_c, b.wx_dest_dewpoint_c, b.wx_dest_relative_humidity_pct,
                b.wx_dest_wind_speed_ms, b.wx_dest_wind_gust_ms, b.wx_dest_visibility_m,
                b.wx_dest_ceiling_m, b.wx_dest_ceiling_unlimited, b.wx_dest_sea_level_pressure_hpa,
                b.wx_dest_precip_1h_mm, b.wx_dest_snow_depth_cm, b.wx_dest_sky_cover_oktas,
                b.wx_dest_thunderstorm, b.wx_dest_snow, b.wx_dest_freezing_precip,
                b.wx_dest_fog, b.wx_dest_rain, b.wx_dest_flight_category_ordinal,
                b.wx_dest_speci_count_1h, b.wx_dest_obs_missing, b.wx_dest_m3_flight_category_ordinal,
                (b.wx_dest_wind_speed_ms - b.wx_dest_m3_wind_speed_ms)::FLOAT AS dest_wind_delta_3h,
                (b.wx_dest_visibility_m - b.wx_dest_m3_visibility_m)::FLOAT AS dest_vis_delta_3h,
                (b.wx_dest_flight_category_ordinal - b.wx_dest_m3_flight_category_ordinal)::FLOAT AS dest_fcat_delta_3h,
                (b.wx_dest_flight_category_ordinal*2.0 + b.wx_dest_thunderstorm*4.0 + b.wx_dest_freezing_precip*5.0 + b.wx_dest_snow*2.5 + b.wx_dest_fog*1.5 + LEAST(b.wx_dest_precip_1h_mm,20.0)*0.2 + LEAST(b.wx_dest_wind_gust_ms,30.0)*0.1)::FLOAT AS dest_wx_severity,
                COALESCE(b.wx_origin_wind_speed_ms * COS(RADIANS(b.wx_origin_wind_dir_deg - rg.route_bearing_deg)), 0.0)::FLOAT AS origin_headwind_ms,
                COALESCE(ABS(b.wx_origin_wind_speed_ms * SIN(RADIANS(b.wx_origin_wind_dir_deg - rg.route_bearing_deg))), 0.0)::FLOAT AS origin_crosswind_ms,
                COALESCE(b.wx_dest_wind_speed_ms * COS(RADIANS(b.wx_dest_wind_dir_deg - rg.route_bearing_deg)), 0.0)::FLOAT AS dest_headwind_ms,
                COALESCE(ABS(b.wx_dest_wind_speed_ms * SIN(RADIANS(b.wx_dest_wind_dir_deg - rg.route_bearing_deg))), 0.0)::FLOAT AS dest_crosswind_ms,
                COALESCE(tc.te_carrier_del15, {gp})::FLOAT AS te_carrier_del15,
                COALESCE(to_.te_origin_del15, {gp})::FLOAT AS te_origin_del15,
                COALESCE(td.te_dest_del15, {gp})::FLOAT AS te_dest_del15,
                COALESCE(tr.te_route_del15, {gp})::FLOAT AS te_route_del15,
                COALESCE(tr.te_route_mean_arr_delay, {gmu})::FLOAT AS te_route_mean_arr_delay,
                COALESCE(tch.te_carrier_hour_del15, {gp})::FLOAT AS te_carrier_hour_del15,
                COALESCE(tom.te_origin_month_del15, {gp})::FLOAT AS te_origin_month_del15,
                COALESCE(ago.pagerank, 0.0)::FLOAT AS orig_pagerank,
                COALESCE(agd.pagerank, 0.0)::FLOAT AS dest_pagerank,
                COALESCE(ago.log_degree, 0.0)::FLOAT AS orig_degree,
                COALESCE(agd.log_degree, 0.0)::FLOAT AS dest_degree,
                COALESCE(rg.route_volume_share, 0.0)::FLOAT AS route_volume_share,
                COALESCE(b.distance_miles / GREATEST(rg.avg_dist, 1.0), 1.0)::FLOAT AS route_avg_distance_norm,
                COALESCE(co.roll_1h_del15, {gp})::FLOAT AS orig_roll_1h_del15,
                COALESCE(co.roll_3h_del15, {gp})::FLOAT AS orig_roll_3h_del15,
                COALESCE(co.roll_6h_del15, {gp})::FLOAT AS orig_roll_6h_del15,
                COALESCE(co.roll_3h_mean_delay, {gmu})::FLOAT AS orig_roll_3h_mean_delay,
                COALESCE(co.roll_3h_dep_vol, 0.0)::FLOAT AS orig_roll_3h_dep_vol,
                COALESCE(cd.roll_1h_del15, {gp})::FLOAT AS dest_roll_1h_del15,
                COALESCE(cd.roll_3h_del15, {gp})::FLOAT AS dest_roll_3h_del15,
                COALESCE(cd.roll_6h_del15, {gp})::FLOAT AS dest_roll_6h_del15,
                COALESCE(cd.roll_3h_mean_delay, {gmu})::FLOAT AS dest_roll_3h_mean_delay,
                COALESCE(co.upstream_neighbor_del15_3h, {gp})::FLOAT AS upstream_neighbor_del15_3h,
                COALESCE(ns.nas_roll_3h_del15, {gp})::FLOAT AS nas_roll_3h_del15,
                COALESCE(ns.nas_roll_3h_mean_delay, {gmu})::FLOAT AS nas_roll_3h_mean_delay,
                COALESCE(co.stgnn_del15_h1, {gp})::FLOAT AS orig_stgnn_del15_h1,
                COALESCE(co.stgnn_del15_h3, {gp})::FLOAT AS orig_stgnn_del15_h3,
                COALESCE(co.stgnn_del15_h6, {gp})::FLOAT AS orig_stgnn_del15_h6,
                COALESCE(co.stgnn_min_h1, {gmu})::FLOAT AS orig_stgnn_min_h1,
                COALESCE(co.stgnn_min_h3, {gmu})::FLOAT AS orig_stgnn_min_h3,
                COALESCE(cd.stgnn_del15_h1, {gp})::FLOAT AS dest_stgnn_del15_h1,
                COALESCE(cd.stgnn_del15_h3, {gp})::FLOAT AS dest_stgnn_del15_h3,
                COALESCE(cd.stgnn_del15_h6, {gp})::FLOAT AS dest_stgnn_del15_h6,
                COALESCE(cd.stgnn_min_h1, {gmu})::FLOAT AS dest_stgnn_min_h1,
                COALESCE(cd.stgnn_min_h3, {gmu})::FLOAT AS dest_stgnn_min_h3,
                b.y_del15, b.y_del60, b.y_arr_delay_min, b.audit_dep_delay_min
            FROM base b
            LEFT JOIN read_parquet('{p("te_carrier.parquet")}') tc ON b.operating_carrier = tc.operating_carrier
            LEFT JOIN read_parquet('{p("te_origin.parquet")}') to_ ON b.origin_iata = to_.origin_iata
            LEFT JOIN read_parquet('{p("te_dest.parquet")}') td ON b.dest_iata = td.dest_iata
            LEFT JOIN read_parquet('{p("te_route.parquet")}') tr ON b.origin_iata = tr.origin_iata AND b.dest_iata = tr.dest_iata
            LEFT JOIN read_parquet('{p("te_carrier_hour.parquet")}') tch ON b.operating_carrier = tch.operating_carrier AND b.dep_hr = tch.dep_hr
            LEFT JOIN read_parquet('{p("te_origin_month.parquet")}') tom ON b.origin_iata = tom.origin_iata AND b.month_i = tom.month_i
            LEFT JOIN read_parquet('{p("airport_graph_features.parquet")}') ago ON b.origin_iata = ago.iata
            LEFT JOIN read_parquet('{p("airport_graph_features.parquet")}') agd ON b.dest_iata = agd.iata
            LEFT JOIN read_parquet('{p("route_graph_features.parquet")}') rg ON b.origin_iata = rg.origin_iata AND b.dest_iata = rg.dest_iata
            LEFT JOIN read_parquet('{p("causal_congestion_stgnn.parquet")}') co ON b.epoch_hour = co.epoch_hour AND b.origin_iata = co.iata
            LEFT JOIN read_parquet('{p("causal_congestion_stgnn.parquet")}') cd ON b.epoch_hour = cd.epoch_hour AND b.dest_iata = cd.iata
            LEFT JOIN read_parquet('{p("nas_stress_hourly.parquet")}') ns ON b.epoch_hour = ns.epoch_hour
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    meta = con.execute(f"""
        SELECT COUNT(*)::BIGINT AS rows, AVG(y_del15)::DOUBLE AS del15_rate,
               AVG(y_del60)::DOUBLE AS del60_rate, AVG(y_arr_delay_min)::DOUBLE AS mean_delay_min,
               MIN(flight_date_local_origin) AS min_date, MAX(flight_date_local_origin) AS max_date
        FROM read_parquet('{out_path}')
    """).fetchdf().iloc[0].to_dict()
    print(f"      -> {out_name}: {int(meta['rows']):,} rows | {meta['min_date']}..{meta['max_date']} | del15={meta['del15_rate']:.4f}", flush=True)
    return {k: (int(v) if isinstance(v, (np.integer, int)) else (str(v) if "date" in k else round(float(v), 4))) for k, v in meta.items()}


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=8")
    fw_glob = str(FLIGHTS_WEATHER_DIR / "year=*" / "*.parquet").replace("\\", "/")

    if not (ARTIFACTS_DIR / "lakehouse_analytics.json").exists():
        build_lakehouse_analytics(con, fw_glob)
    compute_rolling_congestion_table()
    if not (PROCESSED_DIR / "te_route.parquet").exists():
        compute_train_target_encodings(con, fw_glob)

    print("4/6 Extracting strict temporal splits (Train / Val+Cal / Future Test)...", flush=True)
    s_tr = extract_split(con, fw_glob, TRAIN_START, TRAIN_END, TRAIN_SAMPLE_N, "train_matrix", SEED)
    s_va = extract_split(con, fw_glob, VAL_START, VAL_END, VAL_SAMPLE_N, "val_matrix", SEED + 1)
    s_te = extract_split(con, fw_glob, TEST_START, TEST_END, TEST_SAMPLE_N, "test_matrix", SEED + 2)

    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{str(PROCESSED_DIR / 'train_matrix.parquet').replace(chr(92), '/')}')").fetchall()]
    bad = [c for c in cols if is_forbidden_column(c)]
    assert len(bad) == 0, f"FATAL LEAKAGE DETECTED: {bad}"

    meta = {"train": s_tr, "val": s_va, "test": s_te, "total_columns": len(cols), "all_columns": cols, "stgnn_fused": (PROCESSED_DIR / "stgnn_node_preds.npz").exists(), "elapsed_s": round(time.time() - t0, 1)}
    (ARTIFACTS_DIR / "dataset_splits.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DATASET BUILD DONE] {time.time()-t0:.1f}s | cols={len(cols)} | ST-GNN fused={meta['stgnn_fused']}", flush=True)


if __name__ == "__main__":
    main()
