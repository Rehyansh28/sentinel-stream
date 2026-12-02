import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.features.schema import CATEGORY_TO_ID, FEATURE_COLS, TARGET_COL

USE_COLS = [
    "unix_time", "cc_num", "category", "amt",
    "lat", "long", "city_pop", "dob",
    "merch_lat", "merch_long", "is_fraud",
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Sort strictly by card and timestamp for causal rolling windows
    df = df.sort_values(["cc_num", "unix_time"]).reset_index(drop=True)
    dt = pd.to_datetime(df["unix_time"], unit="s")
    df["trans_dt"] = dt

    # Static & cyclical features
    df["log_amt"] = np.log1p(df["amt"].clip(lower=0.0)).astype(np.float32)
    df["category_id"] = df["category"].map(CATEGORY_TO_ID).fillna(-1).astype(np.int32)

    dob_dt = pd.to_datetime(df["dob"], errors="coerce")
    df["age_years"] = ((dt - dob_dt).dt.days / 365.25).fillna(40.0).astype(np.float32)

    hour = dt.dt.hour + dt.dt.minute / 60.0
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["is_night"] = ((dt.dt.hour >= 22) | (dt.dt.hour <= 5)).astype(np.int8)
    df["day_of_week"] = dt.dt.day_of_week.astype(np.int8)

    # Spatial & impossible-travel features
    df["dist_from_home_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    ).astype(np.float32)

    grp = df.groupby("cc_num", sort=False)
    prev_lat = grp["merch_lat"].shift(1)
    prev_lon = grp["merch_long"].shift(1)
    df["dist_from_last_merch_km"] = haversine_km(
        prev_lat, prev_lon, df["merch_lat"], df["merch_long"]
    ).fillna(0.0).astype(np.float32)

    time_diff = grp["unix_time"].diff().fillna(-1.0)
    df["time_since_last_tx_sec"] = time_diff.astype(np.float32)

    hours_diff = np.where(time_diff > 0, time_diff / 3600.0, np.nan)
    speed = np.where(hours_diff > 0, df["dist_from_last_merch_km"] / hours_diff, 0.0)
    df["implied_speed_kmh"] = np.clip(np.nan_to_num(speed, nan=0.0), 0.0, 2000.0).astype(np.float32)

    # Strictly causal (past-only) rolling velocity features
    rolled_10m = grp.rolling("10min", on="trans_dt", closed="left")["amt"]
    rolled_24h = grp.rolling("24h", on="trans_dt", closed="left")["amt"]
    rolled_7d = grp.rolling("7D", on="trans_dt", closed="left")["amt"]

    df["tx_count_10m"] = rolled_10m.count().fillna(0.0).to_numpy(dtype=np.float32)
    df["tx_count_24h"] = rolled_24h.count().fillna(0.0).to_numpy(dtype=np.float32)
    df["amt_sum_24h"] = rolled_24h.sum().fillna(0.0).to_numpy(dtype=np.float32)
    df["amt_mean_7d"] = rolled_7d.mean().fillna(0.0).to_numpy(dtype=np.float32)

    df["amt_to_7d_mean_ratio"] = np.where(
        df["amt_mean_7d"] > 0,
        df["amt"] / (df["amt_mean_7d"] + 1e-5),
        1.0,
    ).astype(np.float32)

    return df.drop(columns=["trans_dt"])


def main():
    print("Loading raw CSVs...")
    train_raw = pd.read_csv("data/raw/fraudTrain.csv", usecols=USE_COLS)
    test_raw = pd.read_csv("data/raw/fraudTest.csv", usecols=USE_COLS)

    train_raw["split"] = "train_pool"
    test_raw["split"] = "test"
    full = pd.concat([train_raw, test_raw], ignore_index=True)

    print("Engineering causal velocity & spatial features (~1.85M rows)...")
    full = engineer_features(full)

    # Re-separate chronologically: 85% train, 15% validation (from fraudTrain), 100% test (from fraudTest)
    train_pool = full[full["split"] == "train_pool"].sort_values("unix_time").reset_index(drop=True)
    test_df = full[full["split"] == "test"].sort_values("unix_time").reset_index(drop=True)

    val_cutoff = int(len(train_pool) * 0.85)
    train_df = train_pool.iloc[:val_cutoff]
    val_df = train_pool.iloc[val_cutoff:]

    out_cols = ["unix_time", "cc_num"] + FEATURE_COLS + [TARGET_COL]
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df[out_cols].to_parquet(out_dir / "train.parquet", index=False)
    val_df[out_cols].to_parquet(out_dir / "val.parquet", index=False)
    test_df[out_cols].to_parquet(out_dir / "test.parquet", index=False)

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"Saved {name}.parquet | rows={len(part):,} | fraud_rate={part[TARGET_COL].mean():.4%}")


if __name__ == "__main__":
    main()
