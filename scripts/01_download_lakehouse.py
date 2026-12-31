"""Download Arimancy/bts-flights-weather (2019-2025-07, 211 cols, ~4.3 GB Parquet)
and rwcitek/bts (2025-08..2026-05, raw BTS Parquet extension for 2026 holdout).
Supports resume, retry, parallel streams, and exact manifest logging.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import httpx

ROOT = Path(__file__).resolve().parent.parent
ARIMANCY_DIR = ROOT / "data" / "arimancy"
FW_DIR = ARIMANCY_DIR / "flights_weather"
RWCITEK_DIR = ROOT / "data" / "rwcitek"
MANIFEST_PATH = ROOT / "artifacts" / "download_manifest.json"


def list_hf_files(repo: str, subpath: str) -> List[dict]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{subpath}"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.json()


def download_file(url: str, dest: Path, expected_size: int | None = None, max_retries: int = 4) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        return {"path": str(dest.relative_to(ROOT)), "bytes": expected_size, "status": "cached", "seconds": 0.0}

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            headers = {}
            mode = "wb"
            existing = tmp.stat().st_size if tmp.exists() else 0
            if existing > 0 and expected_size and existing < expected_size:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            else:
                existing = 0

            with httpx.Client(timeout=httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=30.0), follow_redirects=True) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416 and expected_size and existing == expected_size:
                        tmp.replace(dest)
                        return {"path": str(dest.relative_to(ROOT)), "bytes": expected_size, "status": "resumed_complete", "seconds": 0.0}
                    if resp.status_code == 200 and mode == "ab":
                        # Server ignored Range header; restart
                        mode = "wb"
                        existing = 0
                    resp.raise_for_status()
                    with open(tmp, mode) as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)

            final_size = tmp.stat().st_size
            if expected_size and final_size != expected_size:
                raise IOError(f"Size mismatch for {dest.name}: got {final_size}, expected {expected_size}")
            tmp.replace(dest)
            dt = time.time() - t0
            mbps = (final_size / (1024 * 1024)) / max(dt, 0.001)
            print(f"[OK] {dest.relative_to(ROOT)} | {final_size / (1024*1024):.1f} MB | {dt:.1f}s ({mbps:.1f} MB/s)", flush=True)
            return {"path": str(dest.relative_to(ROOT)), "bytes": final_size, "status": "downloaded", "seconds": round(dt, 2)}
        except Exception as e:
            print(f"[RETRY {attempt}/{max_retries}] {dest.name}: {e}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts")


def main() -> None:
    jobs: List[Tuple[str, Path, int | None]] = []

    # 1. Arimancy flights_weather year=2019..2025
    for year in range(2019, 2026):
        items = list_hf_files("Arimancy/bts-flights-weather", f"flights_weather/year={year}")
        for it in items:
            if it["type"] == "file" and it["path"].endswith(".parquet"):
                url = f"https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/main/{it['path']}"
                dest = ARIMANCY_DIR / it["path"]
                jobs.append((url, dest, it.get("size")))

    # 2. rwcitek/bts 2025-08..2025-12 and 2026-01..2026-05 (future holdout!)
    ext_months = [(2025, m) for m in range(8, 13)] + [(2026, m) for m in range(1, 6)]
    for y, m in ext_months:
        try:
            items = list_hf_files("rwcitek/bts", f"BTS/Year={y}/Month={m}")
            for it in items:
                if it["type"] == "file" and it["path"].endswith(".parquet"):
                    url = f"https://huggingface.co/datasets/rwcitek/bts/resolve/main/{it['path']}"
                    dest = RWCITEK_DIR / f"year={y}" / f"bts_{y}_{m:02d}.parquet"
                    jobs.append((url, dest, it.get("size")))
        except Exception as e:
            print(f"[WARN] Could not list rwcitek {y}-{m:02d}: {e}", flush=True)

    total_expected = sum(j[2] or 0 for j in jobs)
    print(f"Queued {len(jobs)} parquet files | total {total_expected / (1024**3):.2f} GB", flush=True)

    results = []
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_file, u, p, s): (u, p) for u, p, s in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "total_files": len(results),
        "total_bytes": sum(r["bytes"] for r in results),
        "files": sorted(results, key=lambda x: x["path"]),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE: {manifest['total_files']} files, {manifest['total_bytes']/(1024**3):.2f} GB in {manifest['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
