"""Bundle what the live API needs beside its models, and refresh the page's reference data."""
from __future__ import annotations

import json
import shutil

import duckdb

from src.config import ARTIFACTS_DIR, FLIGHTS_WEATHER_DIR, FRONTEND_DATA_DIR, MODELS_DIR, PROCESSED_DIR, SERVE_FEATURES, TRAIN_END, TRAIN_START

PAGE_DATA = ("airports_top100", "routes_top260", "storm_replays_2025", "stgnn_shockwave_matrix", "fullscale_metrics", "legacy_audit")


def main() -> None:
    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    full = json.loads((ARTIFACTS_DIR / "fullscale_metrics.json").read_text(encoding="utf-8"))
    priors = json.loads((ARTIFACTS_DIR / "train_priors.json").read_text(encoding="utf-8"))
    con = duckdb.connect()
    con.execute("SET memory_limit='1500MB'")
    q = lambda sql, name: con.execute(sql.format(f"read_parquet('{(PROCESSED_DIR / name).as_posix()}')")).fetchall()
    r = lambda v: round(float(v), 5)
    glob = (FLIGHTS_WEATHER_DIR / "year=*" / "*.parquet").as_posix()
    block = con.execute(f"""
        SELECT origin_iata || '_' || dest_iata, median(crs_elapsed_min), median(distance_miles)
        FROM read_parquet('{glob}', hive_partitioning=true)
        WHERE flight_date_local_origin BETWEEN DATE '{TRAIN_START}' AND DATE '{TRAIN_END}' GROUP BY 1 HAVING count(*) >= 50
    """).fetchall()
    bundle = {
        "features": SERVE_FEATURES,
        "cat_maps": schema["cat_maps"],
        "global_rate": priors["global_del15_rate"], "global_delay": priors["global_mean_arr_delay"],
        "calibration": full["serve_calibration"], "intervals": full["serve_intervals"],
        "te_carrier": {a: r(b) for a, b in q("SELECT operating_carrier, te_carrier_del15 FROM {}", "te_carrier.parquet")},
        "te_origin": {a: r(b) for a, b in q("SELECT origin_iata, te_origin_del15 FROM {}", "te_origin.parquet")},
        "te_dest": {a: r(b) for a, b in q("SELECT dest_iata, te_dest_del15 FROM {}", "te_dest.parquet")},
        "te_route": {f"{a}_{b}": [r(c), r(d)] for a, b, c, d in q("SELECT origin_iata, dest_iata, te_route_del15, te_route_mean_arr_delay FROM {}", "te_route.parquet")},
        "te_carrier_hour": {f"{a}_{b}": r(c) for a, b, c in q("SELECT operating_carrier, dep_hr, te_carrier_hour_del15 FROM {}", "te_carrier_hour.parquet")},
        "te_origin_month": {f"{a}_{b}": r(c) for a, b, c in q("SELECT origin_iata, month_i, te_origin_month_del15 FROM {}", "te_origin_month.parquet")},
        "graph": {a: [r(b), r(c)] for a, b, c in q("SELECT iata, pagerank, log_degree FROM {}", "airport_graph_features.parquet")},
        "route_block": {a: [float(b), float(c)] for a, b, c in block},
    }
    out = MODELS_DIR / "serve_bundle.json"
    out.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB, {len(block)} routes")

    for name in PAGE_DATA:
        shutil.copyfile(ARTIFACTS_DIR / f"{name}.json", FRONTEND_DATA_DIR / f"{name}.json")


if __name__ == "__main__":
    main()
