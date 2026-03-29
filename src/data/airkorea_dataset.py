from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


FEATURE_COLS = ["PM25", "PM10", "NO2", "O3", "CO", "SO2"]
TARGET_COL = "PM25"


def load_monthly_excel_files(root_dir: str | Path, years=(2023, 2024, 2025), months=(3, 4, 5)) -> pd.DataFrame:
    root_dir = Path(root_dir)
    dfs = []

    for year in years:
        year_dir = root_dir / str(year)

        # handle nested structure like data/raw/2023/2023/
        if (year_dir / str(year)).exists():
            year_dir = year_dir / str(year)

        for month in months:
            file_path = year_dir / f"{year}년 {month}월.xlsx"
            if not file_path.exists():
                print(f"[WARN] Missing file: {file_path}")
                continue

            print(f"Loading: {file_path}")
            df = pd.read_excel(file_path)

            keep_cols = ["측정소명", "측정일시"] + FEATURE_COLS
            missing = [c for c in keep_cols if c not in df.columns]
            if missing:
                raise ValueError(f"{file_path} missing columns: {missing}")

            df = df[keep_cols].copy()
            dfs.append(df)

    if not dfs:
        raise ValueError("No Excel files were loaded.")

    data = pd.concat(dfs, ignore_index=True)
    return data


def preprocess_airkorea_dataframe(
    df: pd.DataFrame,
    min_station_coverage: float = 0.95,
    top_k: int = 12,
    seoul_only: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:

    df = df.copy()

    # ✅ parse datetime correctly
    df["측정일시"] = pd.to_datetime(
        df["측정일시"].astype(str),
        format="%Y%m%d%H",
        errors="coerce"
    )

    df = df.dropna(subset=["측정일시", "측정소명"])

    # numeric conversion
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["측정소명", "측정일시"]).reset_index(drop=True)

    # =========================
    # 🔥 1. SEOUL FILTER
    # =========================
    if seoul_only:
        # station names that end with "구" are districts in Seoul
        df = df[df["측정소명"].str.endswith("구")].copy()

        print(f"[INFO] After Seoul filter: {df['측정소명'].nunique()} stations")

    # =========================
    # 🔥 2. COVERAGE FILTER
    # =========================
    counts = df.groupby("측정소명")["측정일시"].nunique()

    max_count = counts.max()
    coverage_ratio = counts / max_count

    # keep stations above threshold
    good_stations = coverage_ratio[coverage_ratio >= min_station_coverage]

    print(f"[INFO] Stations after coverage filter: {len(good_stations)}")

    # =========================
    # 🔥 3. TOP-K selection
    # =========================
    top_stations = (
        good_stations
        .sort_values(ascending=False)
        .head(top_k)
        .index
        .tolist()
    )

    print(f"[INFO] Selected top {top_k} stations:")
    print(top_stations)

    df = df[df["측정소명"].isin(top_stations)].copy()

    # =========================
    # year column (for splitting)
    # =========================
    df["year"] = df["측정일시"].dt.year

    return df, top_stations


def build_tensor_table(df: pd.DataFrame, stations: List[str]) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """
    Returns
    -------
    X : [T, N, F]
    Y : [T, N]
    times : length T
    """
    df = df.copy()
    df = df[df["측정소명"].isin(stations)]

    all_times = pd.date_range(
        start=df["측정일시"].min(),
        end=df["측정일시"].max(),
        freq="h"
    )

    station_arrays = []
    target_arrays = []

    for station in stations:
        sdf = df[df["측정소명"] == station].copy()
        sdf = sdf.set_index("측정일시").sort_index()

        sdf = sdf.groupby(level=0)[FEATURE_COLS].mean()
        sdf = sdf.reindex(all_times)
        sdf = sdf.interpolate(limit_direction="both")
        sdf = sdf.fillna(sdf.median())

        x_station = sdf[FEATURE_COLS].values
        y_station = sdf[TARGET_COL].values

        station_arrays.append(x_station)
        target_arrays.append(y_station)

    X = np.stack(station_arrays, axis=1)  # [T, N, F]
    Y = np.stack(target_arrays, axis=1)   # [T, N]

    return X, Y, list(all_times)


def build_tensor_table_for_years(
    df: pd.DataFrame,
    stations: List[str],
    years: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    sub = df[df["year"].isin(years)].copy()
    if sub.empty:
        raise ValueError(f"No rows found for years={years}")
    return build_tensor_table(sub, stations)


class AirKoreaWindowDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        input_len: int = 24,
        horizon: int = 1,
        stride: int = 1,
    ):
        self.X = X.astype(np.float32)
        self.Y = Y.astype(np.float32)
        self.input_len = input_len
        self.horizon = horizon
        self.stride = stride

        self.indices = []
        max_start = len(X) - input_len - horizon + 1
        for start in range(0, max_start, stride):
            self.indices.append(start)

        if len(self.indices) == 0:
            raise ValueError(
                f"No windows created. len(X)={len(X)}, input_len={input_len}, horizon={horizon}."
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        x_start = start
        x_end = start + self.input_len
        y_start = x_end
        y_end = x_end + self.horizon

        x_hist = self.X[x_start:x_end]
        y_future = self.Y[y_start:y_end]

        return {
            "x_hist": torch.tensor(x_hist, dtype=torch.float32),
            "y": torch.tensor(y_future, dtype=torch.float32),
        }