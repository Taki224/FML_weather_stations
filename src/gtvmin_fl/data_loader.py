"""Data loading and leakage-free preprocessing for FMI weather station observations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from gtvmin_fl.config import FEATURES, TARGET, SplitRatios

logger = logging.getLogger(__name__)

LONG_FORMAT_REQUIRED = {"time_utc", "fmisid", "lat", "lon", "parameter", "value"}
WIDE_FORMAT_REQUIRED = {"timestamp", "station_id", "latitude", "longitude", TARGET, *FEATURES}


@dataclass
class PreprocessedDataset:
    """Container holding chronologically split, standardized data and aligned station metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    coords: pd.DataFrame  # Indexed by sorted station_id with columns ['latitude', 'longitude'] (+ optional 'station_name')
    stations: np.ndarray  # Guaranteed equal to coords.index.to_numpy()
    scaler: StandardScaler
    target_mean: float
    target_std: float


def _load_wide_dataframe(file_path: Path) -> pd.DataFrame:
    """Load an FMI long-format CSV (or already-wide CSV) into standardized wide format."""
    header = pd.read_csv(file_path, nrows=0).columns.tolist()
    header_set = set(header)

    if LONG_FORMAT_REQUIRED.issubset(header_set):
        needed_params = set(FEATURES) | {TARGET}
        usecols = ["fmisid", "lat", "lon", "time_utc", "parameter", "value"]
        has_station_name = "station" in header_set
        if has_station_name:
            usecols.append("station")

        logger.info("Loading long-format FMI CSV from %s (filtering to %d parameters)...", file_path, len(needed_params))
        chunks: list[pd.DataFrame] = []
        station_names: dict[int, str] = {}

        for chunk in pd.read_csv(file_path, usecols=usecols, chunksize=2_000_000):
            if has_station_name:
                pairs = chunk[["fmisid", "station"]].drop_duplicates(subset=["fmisid"])
                for fmisid, name in zip(pairs["fmisid"], pairs["station"]):
                    if fmisid not in station_names and pd.notna(name):
                        station_names[fmisid] = str(name)
                chunk = chunk.drop(columns=["station"])

            chunk = chunk[chunk["parameter"].isin(needed_params)]
            if not chunk.empty:
                chunks.append(chunk)

        if not chunks:
            raise ValueError(f"No rows matching required parameters found in {file_path}.")

        df = pd.concat(chunks, ignore_index=True)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        logger.info("Pivoting %d filtered observations to wide format...", len(df))
        df = df.pivot_table(
            index=["time_utc", "fmisid", "lat", "lon"],
            columns="parameter",
            values="value",
            aggfunc="mean",
        ).reset_index()

        df = df.rename(
            columns={
                "time_utc": "timestamp",
                "fmisid": "station_id",
                "lat": "latitude",
                "lon": "longitude",
            }
        )
        if station_names:
            df["station_name"] = df["station_id"].map(station_names)
    elif WIDE_FORMAT_REQUIRED.issubset(header_set):
        logger.info("Loading wide-format CSV from %s...", file_path)
        df = pd.read_csv(file_path)
    else:
        raise ValueError(
            f"Unsupported CSV schema in {file_path}. Expected either long format "
            f"({sorted(LONG_FORMAT_REQUIRED)}) or wide format ({sorted(WIDE_FORMAT_REQUIRED)})."
        )

    missing_cols = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required meteorological columns after pivoting: {missing_cols}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _impute_splits_without_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Impute missing values strictly without leaking future or val/test statistics.

    - Train: per-station chronological forward-fill, then backward-fill (inside train only),
      then remaining NaNs filled with training-set column means.
    - Validation: strictly causal per-station forward-fill seeded with the final observed
      training state of each station, then remaining NaNs filled with training-set means.
    - Test: strictly causal per-station forward-fill seeded with the final observed
      validation (or training) state of each station, then remaining NaNs filled with
      training-set means.
    """
    train_df = train_df.sort_values(["station_id", "timestamp"]).copy()
    val_df = val_df.sort_values(["station_id", "timestamp"]).copy()
    test_df = test_df.sort_values(["station_id", "timestamp"]).copy()

    # 1. Train split: ffill -> bfill within train, then train global mean
    train_df[cols] = train_df.groupby("station_id", sort=False)[cols].ffill()
    train_df[cols] = train_df.groupby("station_id", sort=False)[cols].bfill()
    train_means = train_df[cols].mean().fillna(0.0)
    train_df[cols] = train_df[cols].fillna(train_means)

    # Carry forward last known value per station into validation (strictly causal)
    last_train = train_df.groupby("station_id", sort=False)[cols].last()
    val_df = _causal_ffill_from_prior(val_df, last_train, cols, train_means)

    # Carry forward last known value per station (from val if present, else train) into test
    last_val = val_df.groupby("station_id", sort=False)[cols].last()
    last_before_test = last_val.combine_first(last_train)
    test_df = _causal_ffill_from_prior(test_df, last_before_test, cols, train_means)

    # Restore chronological order
    train_df = train_df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    val_df = val_df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    return train_df, val_df, test_df


def _causal_ffill_from_prior(
    split_df: pd.DataFrame,
    prior_last: pd.DataFrame,
    cols: list[str],
    fallback_means: pd.Series,
) -> pd.DataFrame:
    """Forward-fill a split per station, filling leading NaNs from `prior_last` (then `fallback_means`)."""
    if split_df.empty:
        return split_df

    filled = split_df.groupby("station_id", sort=False)[cols].ffill()
    # For rows still NaN (leading NaNs before first observation in this split),
    # map each station's last observed value from the preceding split.
    still_na = filled.isna()
    if still_na.any().any():
        prior_aligned = prior_last.reindex(split_df["station_id"]).reset_index(drop=True)
        prior_aligned.index = filled.index
        filled = filled.fillna(prior_aligned)
    filled = filled.fillna(fallback_means)
    split_df = split_df.copy()
    split_df[cols] = filled
    return split_df


def preprocess_dataframe(
    df: pd.DataFrame,
    splits: SplitRatios = SplitRatios(),
) -> PreprocessedDataset:
    """Chronologically split, impute without leakage, and globally standardize a wide DataFrame."""
    cols = FEATURES + [TARGET]

    # Sort deterministically by timestamp, then station_id
    df = df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    # Extract station metadata in canonical sorted station_id order
    meta_cols = ["latitude", "longitude"] + (["station_name"] if "station_name" in df.columns else [])
    coords = df.groupby("station_id", sort=True)[meta_cols].first()
    stations = coords.index.to_numpy()
    logger.info("Prepared %d observations across %d unique stations.", len(df), len(stations))

    # Chronological split BEFORE imputation and scaling
    n_samples = len(df)
    train_end = int(splits.train * n_samples)
    val_end = int((splits.train + splits.val) * n_samples)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info("Imputing missing values without temporal leakage...")
    train_df, val_df, test_df = _impute_splits_without_leakage(train_df, val_df, test_df, cols)

    # Global standardization fitted strictly on train split so model weights share one physical scale
    logger.info("Standardizing features and target globally using training statistics...")
    scaler = StandardScaler()
    train_df[cols] = scaler.fit_transform(train_df[cols])
    val_df[cols] = scaler.transform(val_df[cols])
    test_df[cols] = scaler.transform(test_df[cols])

    target_idx = cols.index(TARGET)
    target_mean = float(scaler.mean_[target_idx])
    target_std = float(scaler.scale_[target_idx])

    return PreprocessedDataset(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        coords=coords,
        stations=stations,
        scaler=scaler,
        target_mean=target_mean,
        target_std=target_std,
    )


def load_and_preprocess_data(
    file_path: str | Path,
    splits: SplitRatios = SplitRatios(),
    cache_path: str | Path | None = None,
) -> PreprocessedDataset:
    """Load FMI CSV data (or cached wide pickle) and return a preprocessed dataset.

    If `cache_path` is provided and exists, loads the cached wide-format DataFrame directly
    to avoid re-parsing multi-gigabyte raw CSV files on repeated runs.
    """
    file_path = Path(file_path)
    cache = Path(cache_path) if cache_path is not None else None

    if cache is not None and cache.exists():
        logger.info("Loading cached wide-format dataset from %s...", cache)
        wide_df = pd.read_pickle(cache)
    else:
        wide_df = _load_wide_dataframe(file_path)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            wide_df.to_pickle(cache)
            logger.info("Saved wide-format cache to %s.", cache)

    return preprocess_dataframe(wide_df, splits=splits)


def group_station_arrays(
    df: pd.DataFrame,
    stations: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Pre-extract (X, y) numpy arrays per station in a single O(N) pass."""
    grouped: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    empty_x = np.empty((0, len(FEATURES)), dtype=np.float64)
    empty_y = np.empty((0,), dtype=np.float64)

    for station in stations:
        grouped[station] = (empty_x, empty_y)

    for station_id, group in df.groupby("station_id", sort=False):
        if station_id in grouped:
            grouped[station_id] = (
                group[FEATURES].to_numpy(dtype=np.float64),
                group[TARGET].to_numpy(dtype=np.float64),
            )
    return grouped


def extract_station_data(
    df: pd.DataFrame,
    station_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X, y) arrays for a single station."""
    station_df = df[df["station_id"] == station_id]
    return (
        station_df[FEATURES].to_numpy(dtype=np.float64),
        station_df[TARGET].to_numpy(dtype=np.float64),
    )


def verify_station_alignment(coords: pd.DataFrame, stations: np.ndarray) -> None:
    """Assert that station ordering matches the adjacency matrix index ordering."""
    if not np.array_equal(coords.index.to_numpy(), stations):
        raise ValueError("Station array is misaligned with coords.index; adjacency matrix indices would not match.")
