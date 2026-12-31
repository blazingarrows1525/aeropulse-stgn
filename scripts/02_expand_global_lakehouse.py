"""Expand AeroPulse lakehouse with cross-continent European (2023-2025) + US 2018-2024 weather Parquet.

Fast resumable Hugging Face CDN downloads (~10-15 MB/s).
Also profiles row counts & CSV-equivalent sizes with DuckDB (out-of-core, 2GB memory limit).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import duckdb
import httpx

OUT = Path("data/global_ext")
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    (
        "europe_2023_2025.parquet",
        "https://huggingface.co/datasets/345rf4gt56t4r3e3/flight-delays-europe-2023-2025/resolve/main/merged_flights_with_delay_2023_2025.parquet",
    ),
    (
        "us_2018_2024_weather.parquet",
        "https://huggingface.co/datasets/Zenodo-ML/US-Domestic-Flight-Arrival-Delay-2018-2024/resolve/main/bts_with_weather_holiday.parquet",
    ),
]

def download(name: str, url: str) -> Path:
    dest = OUT / name
    part = OUT / (name + ".part")
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[SKIP] {name} already exists ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start > 0 else {}
    t0 = time.time()
    mode = "ab" if start > 0 else "wb"
    with httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True) as c:
        with c.stream("GET", url, headers=headers) as r:
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code} for {name}")
            if r.status_code == 200 and start > 0:
                start = 0
                mode = "wb"
            total = int(r.headers.get("content-length", 0)) + start
            got = start
            with open(part, mode) as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    got += len(chunk)
            elapsed = max(time.time() - t0, 0.1)
            print(f"[OK] {name}: {got/1e6:.1f} MB in {elapsed:.1f}s ({(got-start)/1e6/elapsed:.1f} MB/s)")
    part.rename(dest)
    return dest

def profile() -> dict:
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    stats = {}
    for p in sorted(OUT.glob("*.parquet")):
        n_rows = con.execute(f"SELECT count(*) FROM read_parquet('{p.as_posix()}')").fetchone()[0]
        cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p.as_posix()}')").fetchall()
        sample = con.execute(f"SELECT * FROM read_parquet('{p.as_posix()}') LIMIT 5000").df()
        csv_bytes_per_row = len(sample.to_csv(index=False).encode("utf-8")) / max(len(sample), 1)
        est_csv_gb = round((csv_bytes_per_row * n_rows) / (1024**3), 2)
        stats[p.name] = {
            "rows": int(n_rows),
            "cols": len(cols),
            "parquet_mb": round(p.stat().st_size / (1024**2), 1),
            "est_csv_gb": est_csv_gb,
            "sample_cols": [c[0] for c in cols[:20]],
        }
        print(f"[PROFILE] {p.name}: {n_rows:,} rows x {len(cols)} cols | {stats[p.name]['parquet_mb']} MB Parquet (~{est_csv_gb} GB CSV equiv.)")
    con.close()
    Path("artifacts/global_ext_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats

if __name__ == "__main__":
    for name, url in TARGETS:
        try:
            download(name, url)
        except Exception as e:
            print(f"[WARN] {name}: {e}")
    profile()
