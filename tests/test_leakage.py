"""Automated data-leakage, temporal separation, and audit integrity tests."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.build_training_dataset import clamp
from src.config import ARTIFACTS_DIR, NUMERIC_BASE_FEATURES, SERVE_FEATURES, get_t2h_features, is_forbidden_column


def test_legacy_audit_exists_and_exposes_leakage():
    p = ARTIFACTS_DIR / "legacy_audit.json"
    assert p.exists(), "legacy_audit.json missing"
    aud = json.loads(p.read_text(encoding="utf-8"))
    leaked_auc = aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["roc_auc"]
    clean_auc = aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["roc_auc"]
    assert leaked_auc > clean_auc + 0.15, f"Expected massive leakage gap, got {leaked_auc} vs {clean_auc}"
    assert aud["legacy_dataset"]["numeric_origin_id_rows"] > 400_000


@pytest.mark.parametrize("cols", [NUMERIC_BASE_FEATURES, SERVE_FEATURES])
def test_no_model_reads_a_post_departure_column(cols):
    for col in cols:
        assert not is_forbidden_column(col) and not col.startswith(("y_", "audit_")), col


def test_two_hour_model_cannot_see_the_last_two_hours():
    # Every prior-leg column reveals whether the inbound aircraft had landed by departure.
    late = [c for c in get_t2h_features(NUMERIC_BASE_FEATURES) if "prior_leg" in c or "_roll_" in c or "upstream" in c or "stgnn" in c]
    assert late == []


def test_served_model_only_uses_observable_inputs():
    assert not [c for c in SERVE_FEATURES if "_roll_" in c or "stgnn" in c or "_m1_" in c or "_m3_" in c or "_m6_" in c or "delta_3h" in c]


@pytest.mark.parametrize("value, expected", [("NULL", 0.0), ("0", 0.0), ("12.5", 12.5), ("400", 100.0)])
def test_missing_snow_depth_means_no_snow(value, expected):
    # Clipping before filling once stored every missing report as 100 cm of snow.
    assert duckdb.execute(f"SELECT {clamp('x', 0, hi=100)} FROM (SELECT {value}::FLOAT AS x)").fetchone()[0] == expected


def test_missing_values_are_filled_before_clipping_everywhere():
    source = Path("src/build_training_dataset.py").read_text(encoding="utf-8")
    assert "COALESCE(LEAST(" not in source and "COALESCE(GREATEST(" not in source
    assert duckdb.execute(f"SELECT {clamp('x', 90, lo=15, hi=480)} FROM (SELECT NULL::FLOAT AS x)").fetchone()[0] == 90.0


def test_strict_temporal_splits_no_overlap():
    dp = ARTIFACTS_DIR / "dataset_splits.json"
    meta = json.loads(dp.read_text(encoding="utf-8"))
    assert meta["train"]["max_date"] < meta["val"]["min_date"], "Train/Val temporal overlap!"
    assert meta["val"]["max_date"] < meta["test"]["min_date"], "Val/Test temporal overlap!"


def test_conformal_cqr_achieves_target_coverage():
    cp = ARTIFACTS_DIR / "conformal_cqr.json"
    if not cp.exists():
        pytest.skip("CQR calibration not completed yet")
    cqr = json.loads(cp.read_text(encoding="utf-8"))
    cov80 = cqr["cqr_80"]["cqr_coverage"]
    assert 0.72 <= cov80 <= 0.90, f"Unexpected CQR 80% coverage: {cov80}"


def test_raw_arimancy_prior_leg_and_weather_causal_gate():
    fw = Path("data/arimancy/flights_weather/year=2025/part-0.parquet")
    if not fw.exists():
        pytest.skip("2025 parquet not downloaded yet")
    con = duckdb.connect()
    bad_prior = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{str(fw).replace(chr(92), "/")}')
        WHERE prior_leg_available = true AND prior_leg_actual_arr_utc >= info_cutoff_utc
    """).fetchone()[0]
    assert bad_prior == 0, f"Found {bad_prior} prior-leg future-leak violations!"
    bad_wx = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{str(fw).replace(chr(92), "/")}')
        WHERE wx_origin_obs_time_utc > info_cutoff_utc
    """).fetchone()[0]
    assert bad_wx == 0, f"Found {bad_wx} wx_origin post-cutoff leak violations!"
