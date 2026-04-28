"""Sync data from stock-tracker GCS bucket to local data/ directory.

Usage
-----
python scripts/sync_data.py
python scripts/sync_data.py --bucket my-bucket-name
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


GCS_BUCKET = "stock-tracker-data"
LOCAL_DATA = Path(__file__).resolve().parent.parent / "data"

PATHS_TO_SYNC = [
    "data/features/ml_features.parquet",
    "data/features/btc_ml_features.parquet",
    "data/analytics/stock_prices.parquet",
    "data/analytics/btc_prices.parquet",
    "data/analytics/btc_watchlist_signals.parquet",
    "data/analytics/market_regime.parquet",
    "data/analytics/watchlist_signals.parquet",
]


def sync(bucket: str = GCS_BUCKET) -> None:
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)

    for gcs_path in PATHS_TO_SYNC:
        local_path = LOCAL_DATA / Path(gcs_path).relative_to("data")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        src = f"gs://{bucket}/{gcs_path}"
        dst = str(local_path)
        print(f"  {src}  ->  {dst}")
        result = subprocess.run(
            ["gsutil", "cp", src, dst],
            capture_output=True, text=True, shell=True
        )
        if result.returncode != 0:
            print(f"  [WARN] {result.stderr.strip()}")
        else:
            print(f"  [OK]")

    print(f"\nData synced to {LOCAL_DATA}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync data from GCS")
    parser.add_argument("--bucket", default=GCS_BUCKET)
    args = parser.parse_args()
    sync(args.bucket)


if __name__ == "__main__":
    main()
