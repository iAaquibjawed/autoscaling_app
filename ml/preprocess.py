"""
Preprocess Google Cluster Workload Traces 2011 — task_usage table.

Schema (from ClusterData2011_2.md):
  start_time, end_time, job_id, task_index, machine_id,
  cpu_rate, canonical_memory_usage, assigned_memory_usage,
  unmapped_page_cache, total_page_cache, maximum_memory_usage,
  disk_io_time, local_disk_space_usage, maximum_cpu_rate,
  maximum_disk_io_time, cycles_per_instruction, memory_accesses_per_instruction,
  sample_portion, aggregation_type, sampled_cpu_usage

Time is in microseconds since cluster start. We aggregate to 5-minute windows.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR    = Path(__file__).parent / "data"
MODELS_DIR  = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# task_usage CSV columns (positional — no header in raw files)
TASK_USAGE_COLS = [
    "start_time", "end_time", "job_id", "task_index", "machine_id",
    "cpu_rate", "canonical_memory_usage", "assigned_memory_usage",
    "unmapped_page_cache", "total_page_cache", "maximum_memory_usage",
    "disk_io_time", "local_disk_space_usage", "maximum_cpu_rate",
    "maximum_disk_io_time", "cycles_per_instruction",
    "memory_accesses_per_instruction", "sample_portion",
    "aggregation_type", "sampled_cpu_usage"
]

WINDOW_US   = 5 * 60 * 1_000_000   # 5 minutes in microseconds
LAG_STEPS   = [1, 2, 3, 5, 10]
ROLLING_WIN = [3, 6, 12]


def load_raw_files():
    files = sorted(DATA_DIR.glob("task_usage_*.csv.gz"))
    if not files:
        raise FileNotFoundError(
            f"No task_usage files in {DATA_DIR}. Run download_data.py first."
        )
    print(f"Loading {len(files)} file(s)...")
    dfs = []
    for f in files:
        print(f"  Reading {f.name}...")
        df = pd.read_csv(
            f,
            header=None,
            names=TASK_USAGE_COLS,
            compression="gzip",
            dtype={
                "cpu_rate": "float32",
                "canonical_memory_usage": "float32",
                "disk_io_time": "float32",
                "start_time": "int64",
            },
            usecols=["start_time", "cpu_rate", "canonical_memory_usage",
                     "disk_io_time", "aggregation_type"],
            low_memory=True
        )
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def aggregate_to_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate task-level records into 5-minute cluster-level windows."""
    print("Aggregating to 5-minute windows...")
    # Remove rows with missing or zero CPU (zero-resource entries)
    df = df.dropna(subset=["cpu_rate", "canonical_memory_usage"])
    df = df[(df["cpu_rate"] > 0) | (df["canonical_memory_usage"] > 0)]

    # Create time window bucket
    df["window"] = (df["start_time"] // WINDOW_US).astype("int32")

    agg = df.groupby("window").agg(
        cpu_rate=("cpu_rate", "mean"),
        memory_usage=("canonical_memory_usage", "mean"),
        disk_io=("disk_io_time", "mean"),
        task_count=("cpu_rate", "count"),
    ).reset_index()

    agg = agg.sort_values("window").reset_index(drop=True)
    agg["timestamp"] = pd.to_datetime(agg["window"] * WINDOW_US // 1_000, unit="ms",
                                       origin="unix", utc=True)
    print(f"  {len(agg)} time windows generated.")
    return agg


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal features: lags, rolling stats, EMA, periodicity."""
    print("Engineering features...")
    df = df.copy()

    for col in ["cpu_rate", "memory_usage", "disk_io"]:
        # Lag features
        for lag in LAG_STEPS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        # Rolling mean & std
        for win in ROLLING_WIN:
            df[f"{col}_roll_mean{win}"] = df[col].rolling(win).mean()
            df[f"{col}_roll_std{win}"]  = df[col].rolling(win).std()
        # Exponential moving average
        df[f"{col}_ema6"]  = df[col].ewm(span=6,  adjust=False).mean()
        df[f"{col}_ema12"] = df[col].ewm(span=12, adjust=False).mean()

    # Periodicity indicators
    df["hour_of_day"]   = (df["window"] % (12 * 24)) / (12 * 24)   # normalised
    df["is_high_cpu"]   = (df["cpu_rate"] > df["cpu_rate"].quantile(0.75)).astype("int8")
    df["cpu_delta"]     = df["cpu_rate"].diff()
    df["memory_delta"]  = df["memory_usage"].diff()

    # Drop rows with NaN from lag/rolling (first ~12 rows)
    df = df.dropna().reset_index(drop=True)
    print(f"  Feature matrix shape: {df.shape}")
    return df


def add_scaling_labels(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Add regression targets (future cpu/memory) and classification label:
      scale_out  — future cpu > 0.80 or memory > 0.80
      scale_in   — future cpu < 0.20 and memory < 0.20
      maintain   — otherwise
    """
    df = df.copy()
    df["future_cpu"]    = df["cpu_rate"].shift(-horizon)
    df["future_memory"] = df["memory_usage"].shift(-horizon)

    conditions = [
        (df["future_cpu"] > 0.80) | (df["future_memory"] > 0.80),
        (df["future_cpu"] < 0.20) & (df["future_memory"] < 0.20),
    ]
    choices = ["scale_out", "scale_in"]
    df["scaling_decision"] = np.select(conditions, choices, default="maintain")

    df = df.dropna(subset=["future_cpu", "future_memory"]).reset_index(drop=True)
    return df


def normalise(df: pd.DataFrame, feature_cols: list) -> tuple:
    """Min-max normalise feature columns. Returns df and scaler params."""
    mins  = df[feature_cols].min()
    maxes = df[feature_cols].max()
    df[feature_cols] = (df[feature_cols] - mins) / (maxes - mins + 1e-8)
    return df, {"min": mins.to_dict(), "max": maxes.to_dict()}


def main():
    print("=== Preprocessing Google Cluster Workload Traces 2011 ===")

    df = load_raw_files()
    df = aggregate_to_windows(df)
    df = engineer_features(df)
    df = add_scaling_labels(df, horizon=1)   # 1 step = 5 minutes ahead

    FEATURE_COLS = [c for c in df.columns if c not in
                    ["window", "timestamp", "future_cpu", "future_memory", "scaling_decision"]]

    df, scaler = normalise(df, FEATURE_COLS)

    # 70/15/15 temporal split — no shuffling to prevent data leakage
    n = len(df)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    train = df.iloc[:train_end]
    val   = df.iloc[train_end:val_end]
    test  = df.iloc[val_end:]

    print(f"\nSplit sizes — Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    train.to_parquet(MODELS_DIR / "train.parquet", index=False)
    val.to_parquet(MODELS_DIR / "val.parquet",     index=False)
    test.to_parquet(MODELS_DIR / "test.parquet",   index=False)

    import json
    with open(MODELS_DIR / "scaler.json", "w") as f:
        json.dump(scaler, f)

    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(FEATURE_COLS, f)

    print(f"\nPreprocessing complete. Files saved to {MODELS_DIR}")
    return train, val, test, FEATURE_COLS


if __name__ == "__main__":
    main()
