"""Unit tests for data loading, station alignment, and leakage-free preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gtvmin_fl.config import FEATURES, TARGET
from gtvmin_fl.data_loader import (
    extract_station_data,
    group_station_arrays,
    load_and_preprocess_data,
    preprocess_dataframe,
    verify_station_alignment,
)


def _make_synthetic_wide_df(n_stations: int = 5, n_steps: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Intentionally scramble station IDs to test canonical alignment
    station_ids = [105000, 100100, 102500, 100050, 109999][:n_stations]
    timestamps = pd.date_range("2023-10-01", periods=n_steps, freq="h", tz="UTC")

    rows = []
    for t in timestamps:
        for idx, sid in enumerate(station_ids):
            row = {
                "timestamp": t,
                "station_id": sid,
                "latitude": 60.0 + idx * 1.5,
                "longitude": 22.0 + idx * 0.8,
                TARGET: float(rng.normal(5.0, 2.0)),
            }
            for feat in FEATURES:
                row[feat] = float(rng.normal(0.0, 1.0))
            rows.append(row)
    return pd.DataFrame(rows)


def test_station_coords_alignment_always_sorted() -> None:
    df = _make_synthetic_wide_df(n_stations=5, n_steps=20)
    ds = preprocess_dataframe(df)

    verify_station_alignment(ds.coords, ds.stations)
    assert list(ds.stations) == sorted(ds.stations)
    assert np.array_equal(ds.stations, ds.coords.index.to_numpy())


def test_chronological_split_and_no_future_leakage() -> None:
    df = _make_synthetic_wide_df(n_stations=4, n_steps=30, seed=7)
    # Inject NaNs across train, val, and test
    df.loc[df.index[0], FEATURES[0]] = np.nan
    df.loc[df.index[len(df) // 2], FEATURES[1]] = np.nan
    df.loc[df.index[-1], FEATURES[2]] = np.nan

    ds_base = preprocess_dataframe(df.copy())

    # Assert strict chronological ordering across splits
    assert ds_base.train_df["timestamp"].max() <= ds_base.val_df["timestamp"].min()
    assert ds_base.val_df["timestamp"].max() <= ds_base.test_df["timestamp"].min()

    # Assert zero remaining NaNs
    for split_df in (ds_base.train_df, ds_base.val_df, ds_base.test_df):
        assert not split_df[FEATURES + [TARGET]].isna().any().any()

    # Mutate test split dramatically: train and val outputs must remain bit-for-bit identical
    df_mutated = df.copy()
    test_start = int(0.8 * len(df_mutated))
    df_mutated = df_mutated.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    df_mutated.loc[test_start:, FEATURES + [TARGET]] = 9999.0

    ds_mutated = preprocess_dataframe(df_mutated)
    pd.testing.assert_frame_equal(ds_base.train_df, ds_mutated.train_df)
    pd.testing.assert_frame_equal(ds_base.val_df, ds_mutated.val_df)


def test_global_standardization_fit_on_train_only() -> None:
    df = _make_synthetic_wide_df(n_stations=4, n_steps=25, seed=11)
    ds = preprocess_dataframe(df)

    train_means = ds.train_df[FEATURES + [TARGET]].mean()
    train_stds = ds.train_df[FEATURES + [TARGET]].std(ddof=0)
    assert np.allclose(train_means.to_numpy(), 0.0, atol=1e-7)
    assert np.allclose(train_stds.to_numpy(), 1.0, atol=1e-7)
    assert ds.target_std > 0


def test_long_format_csv_loading_and_cache(tmp_path: Path) -> None:
    wide = _make_synthetic_wide_df(n_stations=3, n_steps=10, seed=3)
    long_rows = []
    for _, r in wide.iterrows():
        for param in FEATURES + [TARGET, "Dew-point temperature", "Relative humidity"]:
            val = r[param] if param in r else 42.0
            long_rows.append(
                {
                    "station": f"Station-{int(r['station_id'])}",
                    "fmisid": int(r["station_id"]),
                    "lat": r["latitude"],
                    "lon": r["longitude"],
                    "time_utc": r["timestamp"].isoformat(),
                    "parameter": param,
                    "value": val,
                    "unit": "unit",
                }
            )

    csv_path = tmp_path / "fmi_long.csv"
    cache_path = tmp_path / "fmi_cache.pkl"
    pd.DataFrame(long_rows).to_csv(csv_path, index=False)

    ds1 = load_and_preprocess_data(csv_path, cache_path=cache_path)
    assert cache_path.exists()
    assert "Dew-point temperature" not in ds1.train_df.columns
    assert "Relative humidity" not in ds1.train_df.columns
    assert "station_name" in ds1.coords.columns

    # Reload from cache and verify identical result
    ds2 = load_and_preprocess_data(csv_path, cache_path=cache_path)
    pd.testing.assert_frame_equal(ds1.train_df, ds2.train_df)
    pd.testing.assert_frame_equal(ds1.test_df, ds2.test_df)


def test_group_station_arrays_matches_extract() -> None:
    df = _make_synthetic_wide_df(n_stations=4, n_steps=15, seed=5)
    ds = preprocess_dataframe(df)
    grouped = group_station_arrays(ds.train_df, ds.stations)

    for sid in ds.stations:
        X_g, y_g = grouped[sid]
        X_e, y_e = extract_station_data(ds.train_df, sid)
        np.testing.assert_allclose(X_g, X_e)
        np.testing.assert_allclose(y_g, y_e)
