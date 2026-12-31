"""Extract a 12M-row training matrix (7.5x the original 1.6M sample).

Uses the same causal feature SQL, the same hash seed (so the original sample is
a subset) and the same date range as the original train split. Validation and
the 2025 test split are left exactly as they were, so results stay comparable.
"""
from __future__ import annotations

import sys

import duckdb

from src.build_training_dataset import extract_split
from src.config import FLIGHTS_WEATHER_DIR, SEED, TRAIN_END, TRAIN_START

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 12_000_000

if __name__ == "__main__":
    con = duckdb.connect()
    con.execute("SET memory_limit='2500MB'")
    con.execute("SET threads=6")
    con.execute("SET preserve_insertion_order=false")
    glob = str(FLIGHTS_WEATHER_DIR / "year=*" / "*.parquet").replace("\\", "/")
    meta = extract_split(con, glob, TRAIN_START, TRAIN_END, ROWS, "train_matrix_full", SEED)
    print(meta, flush=True)
