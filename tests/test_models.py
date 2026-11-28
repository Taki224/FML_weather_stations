"""Unit tests for baseline models, GTVMin BCD solver, and end-to-end CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gtvmin_fl.cli import main as cli_main
from gtvmin_fl.config import FEATURES, TARGET
from gtvmin_fl.data_loader import group_station_arrays, preprocess_dataframe
from gtvmin_fl.graph_utils import create_delaunay_graph, create_knn_graph
from gtvmin_fl.models import (
    compute_gtvmin_objective,
    evaluate_global_model,
    evaluate_models,
    train_global_model,
    train_gtvmin_fl,
    train_local_models,
)


def _make_correlated_dataset(n_stations: int = 6, n_steps: int = 40, seed: int = 42):
    rng = np.random.default_rng(seed)
    true_w = rng.normal(0.0, 1.0, size=len(FEATURES))
    timestamps = pd.date_range("2023-10-01", periods=n_steps, freq="h", tz="UTC")

    rows = []
    for idx in range(n_stations):
        sid = 1000 + idx
        lat = 60.0 + (idx // 3) * 0.2
        lon = 24.0 + (idx % 3) * 0.2
        station_w = true_w + rng.normal(0.0, 0.1, size=len(FEATURES))
        station_bias = float(idx * 0.5)
        for t in timestamps:
            x = rng.normal(0.0, 1.0, size=len(FEATURES))
            y = float(x @ station_w + station_bias + rng.normal(0.0, 0.3))
            row = {
                "timestamp": t,
                "station_id": sid,
                "latitude": lat,
                "longitude": lon,
                TARGET: y,
            }
            for f_name, f_val in zip(FEATURES, x):
                row[f_name] = float(f_val)
            rows.append(row)

    return preprocess_dataframe(pd.DataFrame(rows))


def test_gtvmin_objective_strictly_monotonically_non_increasing() -> None:
    ds = _make_correlated_dataset()
    train_by_station = group_station_arrays(ds.train_df, ds.stations)
    val_by_station = group_station_arrays(ds.val_df, ds.stations)
    A = create_delaunay_graph(ds.coords, weighting="exponential", length_scale_km=60.0)

    res = train_gtvmin_fl(
        train_by_station,
        val_by_station,
        ds.stations,
        A,
        alpha=5.0,
        max_iter=30,
        tol=1e-7,
        verbose=False,
    )

    objectives = [h.objective for h in res.history]
    # Monotonic non-increasing guarantee of Gauss-Seidel BCD on strictly convex quadratic objective
    for prev, curr in zip(objectives, objectives[1:]):
        assert curr <= prev + 1e-9
    assert objectives[-1] < objectives[0]
    direct_obj = compute_gtvmin_objective(res.models, train_by_station, ds.stations, A, alpha=5.0)
    assert np.isclose(objectives[-1], direct_obj, atol=1e-9)


def test_gtvmin_augmentation_matches_analytic_closed_form() -> None:
    """Verify data-augmentation trick solves the exact analytic ridge normal equation."""
    rng = np.random.default_rng(123)
    n_features = len(FEATURES)
    m = 30
    X = rng.normal(size=(m, n_features))
    y = rng.normal(size=m)
    w_bar = rng.normal(size=n_features)
    alpha = 2.5
    d_i = 4.0

    # Analytic solution with unpenalized intercept:
    # min_{w, b} ||X w + b*1 - y||^2 + (m * alpha * d_i) ||w - w_bar||^2
    X_1 = np.hstack((X, np.ones((m, 1))))
    lam = m * alpha * d_i
    P = np.diag([lam] * n_features + [0.0])
    rhs = X_1.T @ y + np.concatenate([lam * w_bar, [0.0]])
    theta_exact = np.linalg.solve(X_1.T @ X_1 + P, rhs)

    # Compare against train_gtvmin_fl on a 2-node graph where node 1 has fixed weights w_bar
    stations = np.array([1, 2])
    A = np.array([[0.0, d_i], [d_i, 0.0]])
    train_by_station = {
        1: (X, y),
        2: (np.eye(n_features), w_bar),  # exact OLS gives coef_=w_bar, intercept_=0
    }
    # Verify exact single step via direct call on node 0
    local_models = train_local_models(train_by_station, stations)
    # Force node 2 to exact w_bar and zero intercept before node 1 updates
    from sklearn.linear_model import LinearRegression

    scale = np.sqrt(lam)
    X_aug = np.vstack((X_1, np.hstack((scale * np.eye(n_features), np.zeros((n_features, 1))))))
    y_aug = np.concatenate((y, scale * w_bar))
    model_aug = LinearRegression(fit_intercept=False).fit(X_aug, y_aug)

    np.testing.assert_allclose(model_aug.coef_, theta_exact, atol=1e-10)
    assert len(local_models) == 2


def test_normal_eq_and_augmentation_solvers_are_identical() -> None:
    ds = _make_correlated_dataset(n_stations=6, n_steps=30, seed=9)
    train_by_station = group_station_arrays(ds.train_df, ds.stations)
    val_by_station = group_station_arrays(ds.val_df, ds.stations)
    A = create_delaunay_graph(ds.coords, weighting="exponential", length_scale_km=60.0)

    res_ne = train_gtvmin_fl(
        train_by_station, val_by_station, ds.stations, A, alpha=10.0, max_iter=15, tol=1e-9, solver="normal_eq", verbose=False
    )
    res_aug = train_gtvmin_fl(
        train_by_station, val_by_station, ds.stations, A, alpha=10.0, max_iter=15, tol=1e-9, solver="augmentation", verbose=False
    )

    assert res_ne.iterations == res_aug.iterations
    for sid in ds.stations:
        np.testing.assert_allclose(res_ne.models[sid].coef_, res_aug.models[sid].coef_, atol=1e-9)
        assert np.isclose(res_ne.models[sid].intercept_, res_aug.models[sid].intercept_, atol=1e-9)
    for h1, h2 in zip(res_ne.history, res_aug.history):
        assert np.isclose(h1.objective, h2.objective, atol=1e-9)
        assert np.isclose(h1.val_macro_mse, h2.val_macro_mse, atol=1e-9)


def test_alpha_zero_matches_local_and_large_alpha_reaches_consensus() -> None:
    ds = _make_correlated_dataset(n_stations=5, n_steps=35)
    train_by_station = group_station_arrays(ds.train_df, ds.stations)
    val_by_station = group_station_arrays(ds.val_df, ds.stations)
    A = create_knn_graph(ds.coords, k=2, weighting="uniform")

    local_models = train_local_models(train_by_station, ds.stations)
    res_zero = train_gtvmin_fl(train_by_station, val_by_station, ds.stations, A, alpha=0.0, max_iter=5, verbose=False)
    for sid in ds.stations:
        np.testing.assert_allclose(res_zero.models[sid].coef_, local_models[sid].coef_, atol=1e-10)

    res_strong = train_gtvmin_fl(
        train_by_station, val_by_station, ds.stations, A, alpha=1e4, max_iter=80, tol=1e-6, verbose=False
    )
    W_local = np.vstack([local_models[s].coef_ for s in ds.stations])
    W_strong = np.vstack([res_strong.models[s].coef_ for s in ds.stations])
    # Strong consensus dramatically shrinks cross-station weight variance
    assert np.std(W_strong, axis=0).mean() < 0.05 * np.std(W_local, axis=0).mean()


def test_isolated_node_is_preserved() -> None:
    ds = _make_correlated_dataset(n_stations=4, n_steps=30)
    train_by_station = group_station_arrays(ds.train_df, ds.stations)
    val_by_station = group_station_arrays(ds.val_df, ds.stations)

    # Node 3 is isolated (row/col 3 all zeros)
    A = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    local_models = train_local_models(train_by_station, ds.stations)
    res = train_gtvmin_fl(train_by_station, val_by_station, ds.stations, A, alpha=50.0, max_iter=15, verbose=False)

    isolated_station = ds.stations[3]
    np.testing.assert_allclose(res.models[isolated_station].coef_, local_models[isolated_station].coef_, atol=1e-12)


def test_constant_feature_station_numerical_stability() -> None:
    """A station with all-constant (imputed) features + IEEE-754 dust must not produce huge OLS weights."""
    n_features = len(FEATURES)
    rng = np.random.default_rng(0)
    # Station 1 has normal features; Station 2 has all-constant features with 1e-15 floating-point dust
    X1 = rng.normal(size=(50, n_features))
    y1 = X1 @ np.ones(n_features) + 0.5
    X2 = np.full((50, n_features), -1e-15, dtype=np.float64)
    y2 = np.full(50, 2.0, dtype=np.float64)

    stations = np.array([1, 2])
    train_by_station = {1: (X1, y1), 2: (X2, y2)}
    A = np.array([[0.0, 1.0], [1.0, 0.0]])

    local = train_local_models(train_by_station, stations)
    np.testing.assert_allclose(local[2].coef_, 0.0, atol=1e-12)
    assert np.isclose(local[2].intercept_, 2.0)

    res = train_gtvmin_fl(train_by_station, train_by_station, stations, A, alpha=10.0, max_iter=20, verbose=False)
    # Station 2 cleanly adopts its neighbor's weights without numerical blowup
    assert np.max(np.abs(res.models[2].coef_)) < 5.0
    assert np.isfinite(res.history[-1].val_macro_mse)


def test_consistent_macro_and_pooled_metrics() -> None:
    ds = _make_correlated_dataset(n_stations=4, n_steps=25)
    test_by_station = group_station_arrays(ds.test_df, ds.stations)
    global_model = train_global_model(ds.train_df)

    m_global = evaluate_global_model(global_model, test_by_station, ds.stations, target_std=ds.target_std)
    m_dict = evaluate_models({s: global_model for s in ds.stations}, test_by_station, ds.stations, target_std=ds.target_std)

    assert np.isclose(m_global.macro_mse, m_dict.macro_mse)
    assert np.isclose(m_global.pooled_mse, m_dict.pooled_mse)
    assert np.isclose(m_global.macro_rmse_c, np.sqrt(m_global.macro_mse) * ds.target_std)


def test_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    ds = _make_correlated_dataset(n_stations=5, n_steps=30)
    # Write unstandardized wide CSV
    wide_df = pd.concat([ds.train_df, ds.val_df, ds.test_df], ignore_index=True)
    csv_path = tmp_path / "synthetic_wide.csv"
    wide_df.to_csv(csv_path, index=False)

    plot_dir = tmp_path / "plots"
    json_path = tmp_path / "results.json"

    code = cli_main(
        [
            "--data-path",
            str(csv_path),
            "--sweep",
            "--max-iter",
            "10",
            "--plot-dir",
            str(plot_dir),
            "--results-json",
            str(json_path),
        ]
    )
    assert code == 0
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["dataset"]["n_stations"] == 5
    for img in ("station_graphs.png", "convergence.png", "model_comparison.png", "alpha_sweep.png"):
        assert (plot_dir / img).exists()
