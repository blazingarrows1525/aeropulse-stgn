"""Automated data-leakage, temporal separation, and audit integrity tests."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DIR, is_forbidden_column


def test_legacy_audit_exists_and_exposes_leakage():
    p = ARTIFACTS_DIR / "legacy_audit.json"
    assert p.exists(), "legacy_audit.json missing"
    aud = json.loads(p.read_text(encoding="utf-8"))
    leaked_auc = aud["reproduced_benchmarks"]["legacy_leaked_logreg"]["roc_auc"]
    clean_auc = aud["reproduced_benchmarks"]["honest_leakfree_logreg_2015"]["roc_auc"]
    assert leaked_auc > clean_auc + 0.15, f"Expected massive leakage gap, got {leaked_auc} vs {clean_auc}"
    assert aud["legacy_dataset"]["numeric_origin_id_rows"] > 400_000


def test_feature_schema_has_zero_forbidden_columns():
    sp = MODELS_DIR / "feature_schema.json"
    if not sp.exists():
        pytest.skip("Model training not completed yet")
    schema = json.loads(sp.read_text(encoding="utf-8"))
    for col in schema["all_features"]:
        assert not is_forbidden_column(col), f"FORBIDDEN LEAKAGE COLUMN FOUND: {col}"
        assert not col.startswith("y_"), f"TARGET LEAK FOUND: {col}"
        assert not col.startswith("audit_"), f"AUDIT COL LEAK FOUND: {col}"


def test_strict_temporal_splits_no_overlap():
    dp = ARTIFACTS_DIR / "dataset_splits.json"
    if not dp.exists():
        pytest.skip("Dataset build not completed yet")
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
