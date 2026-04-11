"""
Download Google Cluster Workload Traces 2011
Source: https://github.com/google/cluster-data
Documentation: https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md

The dataset is hosted on Google Cloud Storage (public bucket).
We download task_usage table which contains CPU/memory per task per time window.
"""

import os
import sys
import subprocess
import hashlib
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Google Cloud Storage bucket for cluster-data-2011
GCS_BUCKET = "gs://clusterdata-2011-2"

# We download a subset: task_usage files (part-00000-of-00500 through part-00009)
# Full dataset has 500 parts — for development we use the first 10 (~500MB compressed)
# For full training, set FULL_DATASET=1 in environment
FULL_DATASET = os.environ.get("FULL_DATASET", "0") == "1"
N_PARTS = 500 if FULL_DATASET else 10

def check_gsutil():
    """Check if gsutil is available."""
    try:
        result = subprocess.run(["gsutil", "version"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False

def download_with_gsutil():
    """Download using gsutil (preferred method)."""
    print(f"Downloading task_usage files ({N_PARTS} parts) from Google Cloud Storage...")
    for i in range(N_PARTS):
        part = f"part-{i:05d}-of-{500:05d}"
        dest = DATA_DIR / f"task_usage_{part}.csv.gz"
        if dest.exists():
            print(f"  Skipping {part} (already downloaded)")
            continue
        src = f"{GCS_BUCKET}/task_usage/{part}"
        print(f"  Downloading {part}...")
        result = subprocess.run(["gsutil", "cp", src, str(dest)], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  WARNING: Failed to download {part}: {result.stderr}")

def download_with_requests():
    """Alternative: download via direct HTTP URLs."""
    import requests
    from tqdm import tqdm

    base_url = "https://storage.googleapis.com/clusterdata-2011-2/task_usage"
    print(f"Downloading task_usage files ({N_PARTS} parts) via HTTP...")

    for i in range(N_PARTS):
        part = f"part-{i:05d}-of-00500"
        dest = DATA_DIR / f"task_usage_{part}.csv.gz"
        if dest.exists():
            print(f"  Skipping {part} (already downloaded)")
            continue

        url = f"{base_url}/{part}"
        print(f"  Downloading {part} from {url}...")
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=part) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
        except Exception as e:
            print(f"  WARNING: Failed {part}: {e}")

def verify_downloads():
    files = list(DATA_DIR.glob("task_usage_*.csv.gz"))
    print(f"\nDownloaded {len(files)} file(s) to {DATA_DIR}")
    total_size = sum(f.stat().st_size for f in files)
    print(f"Total size: {total_size / 1024**2:.1f} MB")
    return len(files) > 0

if __name__ == "__main__":
    print("=== Google Cluster Workload Traces 2011 Downloader ===")
    print(f"Mode: {'FULL (500 parts)' if FULL_DATASET else 'SAMPLE (10 parts)'}")
    print(f"Destination: {DATA_DIR}")

    if check_gsutil():
        print("Using gsutil...")
        download_with_gsutil()
    else:
        print("gsutil not found. Using HTTP download...")
        download_with_requests()

    if verify_downloads():
        print("\nDownload complete. Run preprocess.py next.")
    else:
        print("\nERROR: No files downloaded. Check network/credentials.")
        sys.exit(1)
