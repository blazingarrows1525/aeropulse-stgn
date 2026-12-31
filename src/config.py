"""Central configuration for AeroPulse ST-GNN.

Single source of truth for paths, temporal splits, leakage rules, and
hyperparameters. Every training, evaluation, and serving module imports here.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARIMANCY_DIR = DATA_DIR / "arimancy"
FLIGHTS_WEATHER_DIR = ARIMANCY_DIR / "flights_weather"
WEATHER_PANEL_PATH = ARIMANCY_DIR / "airport_hourly_weather.parquet"
AIRPORTS_REF_PATH = ARIMANCY_DIR / "airports_reference.parquet"
RWCITEK_DIR = DATA_DIR / "rwcitek"
LEGACY_FLIGHTS_CSV = ROOT / "flights.csv"

PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
FRONTEND_DATA_DIR = ROOT / "frontend" / "public" / "data"

for d in (PROCESSED_DIR, MODELS_DIR, ARTIFACTS_DIR, FRONTEND_DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Strict Temporal Splits (ZERO random shuffling across time!)
# Arimancy covers 2019-01-01 to 2025-07-31 (42.84M operated domestic flights)
# rwcitek/bts extends raw BTS through 2025-08..2026-05 (~5.8M more flights)
# ---------------------------------------------------------------------------
TRAIN_START = "2019-01-01"
TRAIN_END = "2024-06-30"          # 5.5 years (~35.6M flights; includes 2020 COVID regime flag)
VAL_START = "2024-07-01"
VAL_END = "2024-12-31"            # 6 months (~3.6M flights) for early stopping & CQR calibration
TEST_START = "2025-01-01"
TEST_END = "2025-07-31"           # 7 months (~4.08M flights) strictly untouched future weather-joined test
EXT_START = "2025-08-01"
EXT_END = "2026-05-31"            # 10 months (~5.8M flights) future 2026 schedule-only drift stress test

# Graph size for ST-GNN (top 100 US airports cover >92% of domestic traffic)
NUM_GRAPH_NODES = 100

# Strictly forbidden columns (post-departure / oracle event-hour leakage)
FORBIDDEN_PREFIXES = (
    "oracle_",
    "reported_",
    "div",
)
FORBIDDEN_EXACT = {
    "dep_delay_min",
    "arr_delay_min",
    "arr_del15",
    "taxi_out_min",
    "taxi_in_min",
    "actual_elapsed_min",
    "air_time_min",
    "cancelled",
    "diverted",
    "cancellation_code",
    "cancellation_reason",
    "actual_dep_utc",
    "actual_arr_utc",
    "time_identity_violation",
    "prior_leg_actual_arr_utc",
    "sched_dep_local",
    "sched_arr_local",
}

# Safe T-0 Pre-Departure features (strictly observed <= info_cutoff_utc = sched_dep_utc)
# Plus engineered causal features added in build_training_dataset.py
NUMERIC_BASE_FEATURES = [
    # Schedule & Geometry
    "crs_elapsed_min",
    "distance_miles",
    "sched_block_speed",
    "dep_hour_sin", "dep_hour_cos",
    "arr_hour_sin", "arr_hour_cos",
    "dow_sin", "dow_cos",
    "doy_sin", "doy_cos",
    "month_sin", "month_cos",
    "is_weekend",
    "is_redeye",
    "is_morning_bank",
    "is_evening_bank",
    "is_us_federal_holiday",
    "days_to_nearest_holiday",
    "is_holiday_travel_window",
    "is_covid_regime",
    # Schedule congestion (knowable far in advance)
    "origin_sched_departures_this_hour",
    "dest_sched_arrivals_this_hour",
    "origin_sched_departures_this_day",
    # Causal aircraft rotation / tail-number propagation (prior_leg_actual_arr_utc < sched_dep_utc!)
    "prior_leg_available",
    "prior_leg_arr_delay_min",
    "prior_leg_turnaround_min",
    "prior_leg_slack_ratio",
    "prior_leg_is_late15",
    "prior_leg_tight_turn",
    # Real NOAA ISD Origin Weather at T0
    "wx_origin_temp_c",
    "wx_origin_dewpoint_c",
    "wx_origin_relative_humidity_pct",
    "wx_origin_wind_speed_ms",
    "wx_origin_wind_gust_ms",
    "wx_origin_visibility_m",
    "wx_origin_ceiling_m",
    "wx_origin_ceiling_unlimited",
    "wx_origin_sea_level_pressure_hpa",
    "wx_origin_precip_1h_mm",
    "wx_origin_snow_depth_cm",
    "wx_origin_sky_cover_oktas",
    "wx_origin_thunderstorm",
    "wx_origin_snow",
    "wx_origin_freezing_precip",
    "wx_origin_fog",
    "wx_origin_rain",
    "wx_origin_flight_category_ordinal",
    "wx_origin_speci_count_1h",
    "wx_origin_obs_missing",
    # Origin Weather Trajectory (T0 - T-3h / T-6h trends!)
    "wx_origin_m1_flight_category_ordinal",
    "wx_origin_m3_wind_speed_ms",
    "wx_origin_m3_visibility_m",
    "wx_origin_m3_precip_1h_mm",
    "wx_origin_m3_flight_category_ordinal",
    "wx_origin_m3_thunderstorm",
    "wx_origin_m6_flight_category_ordinal",
    "origin_wind_delta_3h",
    "origin_vis_delta_3h",
    "origin_fcat_delta_3h",
    "origin_speci_sum_4h",
    "origin_wx_severity",
    # Real NOAA ISD Destination Weather at T0
    "wx_dest_temp_c",
    "wx_dest_dewpoint_c",
    "wx_dest_relative_humidity_pct",
    "wx_dest_wind_speed_ms",
    "wx_dest_wind_gust_ms",
    "wx_dest_visibility_m",
    "wx_dest_ceiling_m",
    "wx_dest_ceiling_unlimited",
    "wx_dest_sea_level_pressure_hpa",
    "wx_dest_precip_1h_mm",
    "wx_dest_snow_depth_cm",
    "wx_dest_sky_cover_oktas",
    "wx_dest_thunderstorm",
    "wx_dest_snow",
    "wx_dest_freezing_precip",
    "wx_dest_fog",
    "wx_dest_rain",
    "wx_dest_flight_category_ordinal",
    "wx_dest_speci_count_1h",
    "wx_dest_obs_missing",
    "wx_dest_m3_flight_category_ordinal",
    "dest_wind_delta_3h",
    "dest_vis_delta_3h",
    "dest_fcat_delta_3h",
    "dest_wx_severity",
    # Physics-informed route wind projection (bearing vs wind_dir)
    "origin_headwind_ms",
    "origin_crosswind_ms",
    "dest_headwind_ms",
    "dest_crosswind_ms",
    # Empirical-Bayes causal target encodings (computed ONLY from past training data)
    "te_carrier_del15",
    "te_origin_del15",
    "te_dest_del15",
    "te_route_del15",
    "te_carrier_hour_del15",
    "te_origin_month_del15",
    "te_route_mean_arr_delay",
    # Network Graph Topology features (prior-period flight network)
    "orig_pagerank",
    "dest_pagerank",
    "orig_degree",
    "dest_degree",
    "route_volume_share",
    "route_avg_distance_norm",
    # Strictly Causal Rolling Airport & Network Congestion (from obs hour STRICTLY BEFORE flight!)
    "orig_roll_1h_del15",
    "orig_roll_3h_del15",
    "orig_roll_6h_del15",
    "orig_roll_3h_mean_delay",
    "orig_roll_3h_dep_vol",
    "dest_roll_1h_del15",
    "dest_roll_3h_del15",
    "dest_roll_6h_del15",
    "dest_roll_3h_mean_delay",
    "nas_roll_3h_del15",
    "nas_roll_3h_mean_delay",
    "upstream_neighbor_del15_3h",
]

CATEGORICAL_FEATURES = [
    "operating_carrier",
    "origin_iata",
    "dest_iata",
]

# T-2h Early Planning safe subset (strictly removes T0/T-1h weather & short-window congestion)
T2H_EXCLUDED_SUBSTRINGS = (
    "wx_origin_temp", "wx_origin_dewpoint", "wx_origin_relative", "wx_origin_wind",
    "wx_origin_visibility", "wx_origin_ceiling", "wx_origin_sea_level", "wx_origin_precip",
    "wx_origin_snow", "wx_origin_sky", "wx_origin_thunderstorm", "wx_origin_freezing",
    "wx_origin_fog", "wx_origin_rain", "wx_origin_flight_category", "wx_origin_speci",
    "wx_origin_obs_missing", "wx_origin_m1_",
    "wx_dest_temp", "wx_dest_dewpoint", "wx_dest_relative", "wx_dest_wind",
    "wx_dest_visibility", "wx_dest_ceiling", "wx_dest_sea_level", "wx_dest_precip",
    "wx_dest_snow", "wx_dest_sky", "wx_dest_thunderstorm", "wx_dest_freezing",
    "wx_dest_fog", "wx_dest_rain", "wx_dest_flight_category", "wx_dest_speci",
    "wx_dest_obs_missing",
    "origin_wind_delta_3h", "origin_vis_delta_3h", "origin_fcat_delta_3h", "origin_speci_sum_4h",
    "dest_wind_delta_3h", "dest_vis_delta_3h", "dest_fcat_delta_3h",
    "origin_headwind_ms", "origin_crosswind_ms", "dest_headwind_ms", "dest_crosswind_ms",
    "origin_wx_severity", "dest_wx_severity",
    # Every prior_leg_* column encodes whether the inbound aircraft had landed by
    # the scheduled departure (turnaround is NULL-filled when it had not), and the
    # rolling windows end at T-1h. Neither is known two hours out.
    "prior_leg_", "_roll_", "upstream_neighbor", "stgnn_",
)


def is_forbidden_column(col: str) -> bool:
    c = col.lower()
    return c in FORBIDDEN_EXACT or any(c.startswith(p) for p in FORBIDDEN_PREFIXES)


def get_t2h_features(cols: list[str]) -> list[str]:
    return [c for c in cols if not any(sub in c for sub in T2H_EXCLUDED_SUBSTRINGS)]


SEED = 42


# Inputs the live API can actually observe for a future flight: the timetable, the
# inbound aircraft, current METARs at both ends, and train-period lookups. Weather
# history, rolling congestion and ST-GNN state have no live source, so the served
# model is trained without them instead of being fed invented values.
_SERVE_WX = (
    "temp_c", "dewpoint_c", "relative_humidity_pct", "wind_speed_ms", "wind_gust_ms",
    "visibility_m", "ceiling_m", "ceiling_unlimited", "sea_level_pressure_hpa",
    "sky_cover_oktas", "thunderstorm", "snow", "freezing_precip", "fog", "rain",
    "flight_category_ordinal",
)
SERVE_FEATURES = [
    "operating_carrier", "origin_iata", "dest_iata",
    "crs_elapsed_min", "distance_miles", "sched_block_speed",
    "dep_hour_sin", "dep_hour_cos", "arr_hour_sin", "arr_hour_cos",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos", "month_sin", "month_cos",
    "is_weekend", "is_redeye", "is_morning_bank", "is_evening_bank",
    "prior_leg_available", "prior_leg_arr_delay_min", "prior_leg_turnaround_min",
    "prior_leg_slack_ratio", "prior_leg_is_late15", "prior_leg_tight_turn",
    *[f"wx_origin_{c}" for c in _SERVE_WX],
    *[f"wx_dest_{c}" for c in _SERVE_WX],
    "origin_headwind_ms", "origin_crosswind_ms", "dest_headwind_ms", "dest_crosswind_ms",
    "te_carrier_del15", "te_origin_del15", "te_dest_del15", "te_route_del15",
    "te_route_mean_arr_delay", "te_carrier_hour_del15", "te_origin_month_del15",
    "orig_pagerank", "dest_pagerank", "orig_degree", "dest_degree",
]
