"""Build the 100-airport spatio-temporal graph topology, strictly causal hourly
airspace tensor (2019-2025-07), NetworkX centrality features, and real 2025
severe storm replay sequences for the 3D Digital Twin.

Strictly uses DuckDB out-of-core queries so peak RAM stays under ~3 GB even
across all 42.84 million flights and 22.29 million hourly weather rows.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    AIRPORTS_REF_PATH,
    ARTIFACTS_DIR,
    FLIGHTS_WEATHER_DIR,
    NUM_GRAPH_NODES,
    PROCESSED_DIR,
    TRAIN_END,
    WEATHER_PANEL_PATH,
)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def initial_bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=8")

    fw_glob = str(FLIGHTS_WEATHER_DIR / "year=*" / "*.parquet").replace("\\", "/")
    wx_path = str(WEATHER_PANEL_PATH).replace("\\", "/")
    ref_path = str(AIRPORTS_REF_PATH).replace("\\", "/")

    # 1. Select Top 100 busiest US airports strictly by TRAIN-period departures
    print("1/6 Selecting top 100 airports (train-period traffic)...", flush=True)
    top_airports = con.execute(f"""
        WITH counts AS (
            SELECT origin_iata AS iata, COUNT(*)::BIGINT AS train_deps
            FROM read_parquet('{fw_glob}', hive_partitioning=true)
            WHERE flight_date_local_origin <= DATE '{TRAIN_END}'
            GROUP BY origin_iata
            ORDER BY train_deps DESC
            LIMIT {NUM_GRAPH_NODES}
        )
        SELECT c.iata, c.train_deps,
               r.icao_code, r.airport_name, r.city, r.state,
               r.latitude, r.longitude, r.elevation_m, r.iana_timezone,
               r.isd_station_id, r.total_flights_v1_window
        FROM counts c
        JOIN read_parquet('{ref_path}') r ON c.iata = r.iata_code
        ORDER BY c.train_deps DESC
    """).fetchdf()

    nodes = top_airports["iata"].tolist()
    node_idx = {iata: i for i, iata in enumerate(nodes)}
    N = len(nodes)
    assert N == NUM_GRAPH_NODES, f"Expected {NUM_GRAPH_NODES} nodes, got {N}"
    node_list_sql = ",".join(f"'{x}'" for x in nodes)

    # Check traffic coverage %
    cov = con.execute(f"""
        SELECT
            COUNT(*)::BIGINT AS total_flights,
            SUM(CASE WHEN origin_iata IN ({node_list_sql}) AND dest_iata IN ({node_list_sql}) THEN 1 ELSE 0 END)::BIGINT AS both_in_top100,
            SUM(CASE WHEN origin_iata IN ({node_list_sql}) THEN 1 ELSE 0 END)::BIGINT AS orig_in_top100
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
    """).fetchdf().iloc[0].to_dict()
    print(f"   Top 100 coverage: orig={cov['orig_in_top100']/cov['total_flights']*100:.2f}%, "
          f"both={cov['both_in_top100']/cov['total_flights']*100:.2f}% of {cov['total_flights']:,} flights", flush=True)

    # 2. Build Route Adjacency & Graph Topology (TRAIN PERIOD ONLY!)
    print("2/6 Building directed route graph & NetworkX centralities...", flush=True)
    routes_df = con.execute(f"""
        SELECT origin_iata, dest_iata,
               COUNT(*)::BIGINT AS flights,
               AVG(distance_miles)::DOUBLE AS avg_dist_mi,
               AVG(crs_elapsed_min)::DOUBLE AS avg_block_min,
               AVG(CASE WHEN cancelled=false AND diverted=false AND arr_delay_min IS NOT NULL
                        THEN (CASE WHEN arr_del15 THEN 1.0 ELSE 0.0 END) END) AS del15_rate,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN arr_delay_min END) AS mean_arr_delay,
               AVG(CASE WHEN cancelled=false AND diverted=false THEN dep_delay_min END) AS mean_dep_delay
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        WHERE flight_date_local_origin <= DATE '{TRAIN_END}'
          AND origin_iata IN ({node_list_sql})
          AND dest_iata IN ({node_list_sql})
        GROUP BY origin_iata, dest_iata
    """).fetchdf()

    A_vol = np.zeros((N, N), dtype=np.float32)
    G = nx.DiGraph()
    for i, row in top_airports.iterrows():
        G.add_node(row["iata"], lat=float(row["latitude"]), lon=float(row["longitude"]))
    for _, r in routes_df.iterrows():
        i, j = node_idx[r["origin_iata"]], node_idx[r["dest_iata"]]
        A_vol[i, j] = float(r["flights"])
        G.add_edge(r["origin_iata"], r["dest_iata"], weight=float(r["flights"]))

    # Row-normalized forward (origin -> dest) and backward (incoming -> node) matrices
    def row_norm(M: np.ndarray) -> np.ndarray:
        s = M.sum(axis=1, keepdims=True)
        return np.divide(M, np.where(s > 0, s, 1.0), dtype=np.float32)

    A_fwd = row_norm(A_vol)
    A_bwd = row_norm(A_vol.T)

    # Distance matrix + Gaussian kernel
    lats = top_airports["latitude"].values
    lons = top_airports["longitude"].values
    D_km = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :]).astype(np.float32)
    sigma = float(np.std(D_km[D_km > 0]))
    A_dist = np.exp(-(D_km ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    np.fill_diagonal(A_dist, 0.0)
    A_dist[D_km > 1800] = 0.0
    A_dist = row_norm(A_dist)

    # Compute ALL-airport centrality (not just top 100!) on train period for tabular joins
    all_edges = con.execute(f"""
        SELECT origin_iata, dest_iata, COUNT(*)::BIGINT AS flights, AVG(distance_miles)::DOUBLE AS avg_dist
        FROM read_parquet('{fw_glob}', hive_partitioning=true)
        WHERE flight_date_local_origin <= DATE '{TRAIN_END}'
        GROUP BY origin_iata, dest_iata
    """).fetchdf()
    G_all = nx.DiGraph()
    for _, r in all_edges.iterrows():
        G_all.add_edge(r["origin_iata"], r["dest_iata"], weight=float(r["flights"]))
    pr_all = nx.pagerank(G_all, weight="weight")
    deg_all = dict(G_all.degree(weight="weight"))
    in_deg_top = dict(G.in_degree(weight="weight"))
    out_deg_top = dict(G.out_degree(weight="weight"))
    bet_top = nx.betweenness_centrality(G, weight=None)
    clust_top = nx.clustering(G.to_undirected())

    airport_graph_df = pd.DataFrame([
        {
            "iata": a,
            "pagerank": float(pr_all.get(a, 0.0)),
            "degree_weighted": float(deg_all.get(a, 0.0)),
            "log_degree": float(math.log1p(deg_all.get(a, 0.0))),
        }
        for a in pr_all.keys()
    ])
    airport_graph_df.to_parquet(PROCESSED_DIR / "airport_graph_features.parquet", index=False)

    # Save enriched top-100 metadata for ST-GNN & 3D Digital Twin
    top_airports["node_idx"] = np.arange(N)
    top_airports["pagerank"] = [float(pr_all.get(a, 0.0)) for a in nodes]
    top_airports["betweenness"] = [float(bet_top.get(a, 0.0)) for a in nodes]
    top_airports["clustering"] = [float(clust_top.get(a, 0.0)) for a in nodes]
    top_airports["in_degree"] = [float(in_deg_top.get(a, 0.0)) for a in nodes]
    top_airports["out_degree"] = [float(out_deg_top.get(a, 0.0)) for a in nodes]
    top_airports.to_parquet(PROCESSED_DIR / "top100_airports.parquet", index=False)

    # Save route bearing lookup for ALL airport pairs (for headwind/crosswind!)
    ref_all = con.execute(f"SELECT iata_code, latitude, longitude FROM read_parquet('{ref_path}')").fetchdf()
    lat_map = dict(zip(ref_all["iata_code"], ref_all["latitude"]))
    lon_map = dict(zip(ref_all["iata_code"], ref_all["longitude"]))
    tot_orig = all_edges.groupby("origin_iata")["flights"].transform("sum")
    all_edges["route_volume_share"] = all_edges["flights"] / tot_orig
    bearings = []
    for _, r in all_edges.iterrows():
        o, d = r["origin_iata"], r["dest_iata"]
        if o in lat_map and d in lat_map:
            bearings.append(initial_bearing_deg(lat_map[o], lon_map[o], lat_map[d], lon_map[d]))
        else:
            bearings.append(0.0)
    all_edges["route_bearing_deg"] = bearings
    all_edges[["origin_iata", "dest_iata", "flights", "route_volume_share", "avg_dist", "route_bearing_deg"]].to_parquet(
        PROCESSED_DIR / "route_graph_features.parquet", index=False
    )

    # 3. Build STRICTLY CAUSAL Hourly Airport State Tables (for BOTH ST-GNN AND tabular joins!)
    print("3/6 Aggregating strictly realized hourly airport states across 42.84M flights...", flush=True)
    # Departures aggregated by REALIZED actual_dep_utc hour (so at hour h, those deps happened in hour h)
    # Arrivals aggregated by REALIZED actual_arr_utc hour
    # Targets (for ST-GNN labels ONLY!) aggregated by sched_dep_utc hour (predicting future departures!)
    con.execute(f"""
        COPY (
            SELECT
                origin_iata AS iata,
                date_trunc('hour', actual_dep_utc) AS hour_utc,
                COUNT(*)::INTEGER AS dep_n,
                SUM(CASE WHEN dep_delay_min >= 15 THEN 1 ELSE 0 END)::INTEGER AS dep_del15_n,
                AVG(LEAST(GREATEST(dep_delay_min, -30.0), 180.0))::FLOAT AS dep_mean_delay,
                AVG(LEAST(GREATEST(taxi_out_min, 0.0), 120.0))::FLOAT AS mean_taxi_out
            FROM read_parquet('{fw_glob}', hive_partitioning=true)
            WHERE actual_dep_utc IS NOT NULL
              AND actual_dep_utc >= TIMESTAMPTZ '2018-12-31 00:00:00+00'
              AND actual_dep_utc <= TIMESTAMPTZ '2025-08-01 23:00:00+00'
            GROUP BY origin_iata, date_trunc('hour', actual_dep_utc)
        ) TO '{str(PROCESSED_DIR / "hourly_realized_dep.parquet").replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY (
            SELECT
                dest_iata AS iata,
                date_trunc('hour', actual_arr_utc) AS hour_utc,
                COUNT(*)::INTEGER AS arr_n,
                SUM(CASE WHEN arr_del15 THEN 1 ELSE 0 END)::INTEGER AS arr_del15_n,
                AVG(LEAST(GREATEST(arr_delay_min, -30.0), 180.0))::FLOAT AS arr_mean_delay,
                AVG(LEAST(GREATEST(taxi_in_min, 0.0), 90.0))::FLOAT AS mean_taxi_in
            FROM read_parquet('{fw_glob}', hive_partitioning=true)
            WHERE actual_arr_utc IS NOT NULL
              AND cancelled = false AND diverted = false
              AND actual_arr_utc >= TIMESTAMPTZ '2018-12-31 00:00:00+00'
              AND actual_arr_utc <= TIMESTAMPTZ '2025-08-01 23:00:00+00'
            GROUP BY dest_iata, date_trunc('hour', actual_arr_utc)
        ) TO '{str(PROCESSED_DIR / "hourly_realized_arr.parquet").replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    con.execute(f"""
        COPY (
            SELECT
                origin_iata AS iata,
                date_trunc('hour', sched_dep_utc) AS hour_utc,
                COUNT(*)::INTEGER AS sched_dep_n,
                SUM(CASE WHEN cancelled THEN 1 ELSE 0 END)::INTEGER AS cancel_n,
                SUM(CASE WHEN cancelled = false AND diverted = false AND arr_del15 IS NOT NULL THEN 1 ELSE 0 END)::INTEGER AS eval_n,
                SUM(CASE WHEN cancelled = false AND diverted = false AND arr_del15 = true THEN 1 ELSE 0 END)::INTEGER AS sched_arr_del15_n,
                AVG(CASE WHEN cancelled = false AND diverted = false AND arr_delay_min IS NOT NULL
                         THEN LEAST(GREATEST(arr_delay_min, -30.0), 180.0) END)::FLOAT AS sched_mean_arr_delay
            FROM read_parquet('{fw_glob}', hive_partitioning=true)
            WHERE sched_dep_utc >= TIMESTAMPTZ '2019-01-01 00:00:00+00'
              AND sched_dep_utc <= TIMESTAMPTZ '2025-07-31 23:00:00+00'
            GROUP BY origin_iata, date_trunc('hour', sched_dep_utc)
        ) TO '{str(PROCESSED_DIR / "hourly_sched_dep_targets.parquet").replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # 4. Build Dense Hourly Tensor X ∈ R^{T × N × F}, Y ∈ R^{T × N × 3}, M ∈ R^{T × N}
    print("4/6 Assembling dense ST-GNN tensor (T x 100 x 20)...", flush=True)
    hours = pd.date_range("2019-01-01 00:00:00", "2025-07-31 23:00:00", freq="h", tz="UTC")
    T = len(hours)
    t0_h = int(hours[0].timestamp() // 3600)

    # Features F=20 (ALL strictly observable by end of hour t!)
    FEATURE_NAMES = [
        "realized_dep_log", "realized_dep_del15_rate", "realized_dep_mean_delay", "realized_taxi_out",
        "realized_arr_log", "realized_arr_del15_rate", "realized_arr_mean_delay", "realized_taxi_in",
        "sched_dep_demand_log",
        "temp_c", "wind_speed_ms", "wind_gust_ms", "visibility_log", "ceiling_log",
        "pressure_hpa", "precip_1h_log", "flight_cat_ord", "wx_thunderstorm", "wx_snow_fz", "speci_count",
    ]
    F = len(FEATURE_NAMES)
    X = np.zeros((T, N, F), dtype=np.float32)
    # Targets indexed by sched_dep hour t (to forecast t+1, t+3, t+6!):
    # Y[:,:,0] = arr_del15_rate, Y[:,:,1] = mean_arr_delay_min, Y[:,:,2] = cancel_rate
    Y = np.zeros((T, N, 3), dtype=np.float32)
    Y_mask = np.zeros((T, N), dtype=np.float32)

    # Map realized deps
    hdep = con.execute(f"""
        SELECT iata, (EPOCH(hour_utc)::BIGINT // 3600) - {t0_h} AS tidx,
               dep_n, dep_del15_n, dep_mean_delay, mean_taxi_out
        FROM read_parquet('{str(PROCESSED_DIR / "hourly_realized_dep.parquet").replace("\\", "/")}')
        WHERE iata IN ({node_list_sql})
    """).fetchdf()
    for arr_iata, grp in hdep.groupby("iata"):
        ni = node_idx[arr_iata]
        ti = grp["tidx"].values
        ok = (ti >= 0) & (ti < T)
        ti = ti[ok]
        dn = grp["dep_n"].values[ok].astype(np.float32)
        X[ti, ni, 0] = np.log1p(dn)
        X[ti, ni, 1] = np.where(dn > 0, grp["dep_del15_n"].values[ok] / np.maximum(dn, 1.0), 0.0)
        X[ti, ni, 2] = np.nan_to_num(grp["dep_mean_delay"].values[ok], nan=0.0)
        X[ti, ni, 3] = np.nan_to_num(grp["mean_taxi_out"].values[ok], nan=14.0)

    # Map realized arrs
    harr = con.execute(f"""
        SELECT iata, (EPOCH(hour_utc)::BIGINT // 3600) - {t0_h} AS tidx,
               arr_n, arr_del15_n, arr_mean_delay, mean_taxi_in
        FROM read_parquet('{str(PROCESSED_DIR / "hourly_realized_arr.parquet").replace("\\", "/")}')
        WHERE iata IN ({node_list_sql})
    """).fetchdf()
    for arr_iata, grp in harr.groupby("iata"):
        ni = node_idx[arr_iata]
        ti = grp["tidx"].values
        ok = (ti >= 0) & (ti < T)
        ti = ti[ok]
        an = grp["arr_n"].values[ok].astype(np.float32)
        X[ti, ni, 4] = np.log1p(an)
        X[ti, ni, 5] = np.where(an > 0, grp["arr_del15_n"].values[ok] / np.maximum(an, 1.0), 0.0)
        X[ti, ni, 6] = np.nan_to_num(grp["arr_mean_delay"].values[ok], nan=0.0)
        X[ti, ni, 7] = np.nan_to_num(grp["mean_taxi_in"].values[ok], nan=7.0)

    # Map scheduled demand & targets
    hsd = con.execute(f"""
        SELECT iata, (EPOCH(hour_utc)::BIGINT // 3600) - {t0_h} AS tidx,
               sched_dep_n, cancel_n, eval_n, sched_arr_del15_n, sched_mean_arr_delay
        FROM read_parquet('{str(PROCESSED_DIR / "hourly_sched_dep_targets.parquet").replace("\\", "/")}')
        WHERE iata IN ({node_list_sql})
    """).fetchdf()
    for arr_iata, grp in hsd.groupby("iata"):
        ni = node_idx[arr_iata]
        ti = grp["tidx"].values
        ok = (ti >= 0) & (ti < T)
        ti = ti[ok]
        sn = grp["sched_dep_n"].values[ok].astype(np.float32)
        en = grp["eval_n"].values[ok].astype(np.float32)
        X[ti, ni, 8] = np.log1p(sn)
        Y[ti, ni, 0] = np.where(en > 0, grp["sched_arr_del15_n"].values[ok] / np.maximum(en, 1.0), 0.0)
        Y[ti, ni, 1] = np.nan_to_num(grp["sched_mean_arr_delay"].values[ok], nan=0.0)
        Y[ti, ni, 2] = np.where(sn > 0, grp["cancel_n"].values[ok] / np.maximum(sn, 1.0), 0.0)
        Y_mask[ti, ni] = (en >= 2).astype(np.float32)

    # Map hourly weather for top 100 stations
    st_map = {}
    for i, row in top_airports.iterrows():
        st_map[row["isd_station_id"]] = i
    st_list_sql = ",".join(f"'{s}'" for s in st_map.keys())
    hwx = con.execute(f"""
        SELECT isd_station_id,
               (EPOCH(observation_hour_utc)::BIGINT // 3600) - {t0_h} AS tidx,
               temp_c, wind_speed_ms, wind_gust_ms, visibility_m, ceiling_m,
               sea_level_pressure_hpa, precip_1h_mm, flight_category_ordinal,
               CASE WHEN wx_thunderstorm THEN 1.0 ELSE 0.0 END AS ts,
               CASE WHEN wx_snow OR wx_freezing_precip THEN 1.0 ELSE 0.0 END AS snfz,
               speci_count_1h
        FROM read_parquet('{wx_path}')
        WHERE isd_station_id IN ({st_list_sql})
          AND observation_hour_utc >= TIMESTAMPTZ '2019-01-01 00:00:00+00'
          AND observation_hour_utc <= TIMESTAMPTZ '2025-07-31 23:00:00+00'
    """).fetchdf()
    # Handle possible duplicate station_id mappings cleanly (map to list of nodes)
    st_to_nodes: dict[str, list[int]] = {}
    for i, row in top_airports.iterrows():
        st_to_nodes.setdefault(row["isd_station_id"], []).append(i)
    for st_id, grp in hwx.groupby("isd_station_id"):
        ti = grp["tidx"].values
        ok = (ti >= 0) & (ti < T)
        ti = ti[ok]
        vals = np.stack([
            np.nan_to_num(grp["temp_c"].values[ok], nan=15.0),
            np.nan_to_num(grp["wind_speed_ms"].values[ok], nan=3.0),
            np.nan_to_num(grp["wind_gust_ms"].values[ok], nan=0.0),
            np.log1p(np.clip(np.nan_to_num(grp["visibility_m"].values[ok], nan=16000.0), 0, 16000)),
            np.log1p(np.clip(np.nan_to_num(grp["ceiling_m"].values[ok], nan=10000.0), 0, 10000)),
            np.nan_to_num(grp["sea_level_pressure_hpa"].values[ok], nan=1013.25),
            np.log1p(np.clip(np.nan_to_num(grp["precip_1h_mm"].values[ok], nan=0.0), 0, 100)),
            np.nan_to_num(grp["flight_category_ordinal"].values[ok], nan=0.0),
            grp["ts"].values[ok],
            grp["snfz"].values[ok],
            np.nan_to_num(grp["speci_count_1h"].values[ok], nan=0.0),
        ], axis=1).astype(np.float32)
        for ni in st_to_nodes.get(st_id, []):
            X[ti, ni, 9:20] = vals

    # Save tensor compressed NPZ + time index metadata
    # Split indices
    split_train_end = int((pd.Timestamp("2024-07-01 00:00:00", tz="UTC").timestamp() // 3600) - t0_h)
    split_val_end = int((pd.Timestamp("2025-01-01 00:00:00", tz="UTC").timestamp() // 3600) - t0_h)
    assert 0 < split_train_end < split_val_end < T, f"Bad splits: {split_train_end}, {split_val_end}, {T}"

    np.savez_compressed(
        PROCESSED_DIR / "stgnn_tensor.npz",
        X=X.astype(np.float16),
        Y=Y.astype(np.float16),
        Y_mask=Y_mask.astype(np.float16),
        A_fwd=A_fwd,
        A_bwd=A_bwd,
        A_dist=A_dist,
        A_vol=A_vol,
        D_km=D_km,
        nodes=np.array(nodes),
        feature_names=np.array(FEATURE_NAMES),
        t0_epoch_hour=np.int64(t0_h),
        split_train_end=np.int64(split_train_end),
        split_val_end=np.int64(split_val_end),
    )
    print(f"   Saved stgnn_tensor.npz: X={X.shape}, train_end={split_train_end}, val_end={split_val_end}", flush=True)

    # 5. Export top 3 real 2025 severe storm replay sequences (48h each) for 3D Digital Twin!
    print("5/6 Extracting worst real 2025 disruption replay windows...", flush=True)
    # Daily severity from test period
    test_start_t = split_val_end
    daily_del = []
    for d_start in range(test_start_t, T - 48, 24):
        seg_m = Y_mask[d_start:d_start + 24]
        seg_y = Y[d_start:d_start + 24, :, 0]
        w_rate = float((seg_y * seg_m).sum() / max(seg_m.sum(), 1.0))
        dt_str = str(hours[d_start].date())
        daily_del.append((w_rate, d_start, dt_str))
    daily_del.sort(reverse=True)
    # Pick 3 distinct dates at least 14 days apart
    chosen = []
    for rate, ds, dt_str in daily_del:
        if all(abs(ds - c[1]) >= 24 * 14 for c in chosen):
            chosen.append((rate, ds, dt_str))
        if len(chosen) == 3:
            break

    top_routes_json = []
    top_routes_df = routes_df.sort_values("flights", ascending=False).head(260)
    for _, r in top_routes_df.iterrows():
        top_routes_json.append({
            "origin": r["origin_iata"],
            "dest": r["dest_iata"],
            "flights": int(r["flights"]),
            "avg_dist_mi": round(float(r["avg_dist_mi"]), 0),
            "del15_rate": round(float(r["del15_rate"]), 4),
            "mean_arr_delay": round(float(r["mean_arr_delay"]), 2),
        })

    replays = []
    for rate, ds, dt_str in chosen:
        frames = []
        for h_off in range(48):
            idx = ds + h_off
            ts_iso = hours[idx].isoformat()
            # Compact node snapshot per hour: [del15_rate, mean_delay, vol_log, fcat, ts, wind, precip]
            arr_rates = np.round(Y[idx, :, 0].astype(float), 3).tolist()
            mean_dels = np.round(Y[idx, :, 1].astype(float), 1).tolist()
            dep_vols = np.round(np.expm1(X[idx, :, 8].astype(float)), 0).tolist()
            fcats = np.round(X[idx, :, 16].astype(float), 0).tolist()
            ts_flags = np.round(X[idx, :, 17].astype(float), 0).tolist()
            sn_flags = np.round(X[idx, :, 18].astype(float), 0).tolist()
            winds = np.round(X[idx, :, 10].astype(float), 1).tolist()
            precips = np.round(X[idx, :, 15].astype(float), 2).tolist()
            frames.append({
                "ts": ts_iso,
                "nas_del15": round(float((Y[idx, :, 0] * Y_mask[idx]).sum() / max(Y_mask[idx].sum(), 1.0)), 3),
                "del15": arr_rates,
                "delay_min": mean_dels,
                "vol": dep_vols,
                "fcat": fcats,
                "ts_flag": ts_flags,
                "sn_flag": sn_flags,
                "wind": winds,
                "precip": precips,
            })
        replays.append({
            "date": dt_str,
            "peak_24h_del15": round(rate, 4),
            "label": f"{dt_str} National Disruption ({rate*100:.1f}% delayed)",
            "frames": frames,
        })

    # 6. Export airports + routes + replays JSON
    airports_meta = []
    for _, r in top_airports.iterrows():
        airports_meta.append({
            "idx": int(r["node_idx"]),
            "iata": r["iata"],
            "icao": r["icao_code"],
            "name": r["airport_name"],
            "city": r["city"],
            "state": r["state"],
            "lat": round(float(r["latitude"]), 4),
            "lon": round(float(r["longitude"]), 4),
            "elev_m": round(float(r["elevation_m"] or 0.0), 1),
            "tz": r["iana_timezone"],
            "total_flights": int(r["total_flights_v1_window"]),
            "train_deps": int(r["train_deps"]),
            "pagerank": round(float(r["pagerank"]), 5),
            "betweenness": round(float(r["betweenness"]), 5),
            "clustering": round(float(r["clustering"]), 4),
        })

    (ARTIFACTS_DIR / "airports_top100.json").write_text(json.dumps(airports_meta, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "routes_top260.json").write_text(json.dumps(top_routes_json, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "storm_replays_2025.json").write_text(json.dumps(replays), encoding="utf-8")

    # Summary stats saved
    graph_stats = {
        "num_nodes": N,
        "num_routes_top100": int(len(routes_df)),
        "num_routes_all": int(len(all_edges)),
        "tensor_shape": [T, N, F],
        "feature_names": FEATURE_NAMES,
        "total_flights_all": int(cov["total_flights"]),
        "top100_orig_coverage_pct": round(cov["orig_in_top100"] / cov["total_flights"] * 100, 2),
        "top100_both_coverage_pct": round(cov["both_in_top100"] / cov["total_flights"] * 100, 2),
        "storm_replay_dates": [r["date"] for r in replays],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (ARTIFACTS_DIR / "graph_stats.json").write_text(json.dumps(graph_stats, indent=2), encoding="utf-8")
    print(f"[GRAPH+TENSOR DONE] {time.time() - t0:.1f}s | {json.dumps(graph_stats)}", flush=True)


if __name__ == "__main__":
    main()
