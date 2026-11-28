"""Baseline and Graph Total Variation Minimization (GTVMin) Federated Learning models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from gtvmin_fl.config import DEFAULT_ALPHA, DEFAULT_MAX_ITER, DEFAULT_TOL, FEATURES, TARGET

logger = logging.getLogger(__name__)

SolverType = Literal["normal_eq", "augmentation"]


@dataclass
class EvaluationMetrics:
    """Consistent evaluation metrics across local, global, and federated models."""

    macro_mse: float  # Unweighted mean of per-station MSEs (standardized units)
    pooled_mse: float  # Sample-weighted MSE across all observations (standardized units)
    macro_rmse_c: float  # sqrt(macro_mse) * target_std in degrees Celsius
    pooled_rmse_c: float  # sqrt(pooled_mse) * target_std in degrees Celsius
    median_station_mse: float  # Median per-station MSE (robust to isolated-node outliers)
    per_station_mse: dict[int, float]


@dataclass
class GTVMinIterationRecord:
    """Metrics tracked after each Block Coordinate Descent sweep."""

    iteration: int
    objective: float
    train_macro_mse: float
    val_macro_mse: float
    val_pooled_mse: float
    max_weight_delta: float


@dataclass
class GTVMinResult:
    """Output of GTVMin Federated Learning training."""

    models: dict[int, LinearRegression]
    history: list[GTVMinIterationRecord]
    converged: bool
    iterations: int


@dataclass
class _StationGramStats:
    """Precomputed Gram sufficient statistics for O(p^2) exact OLS/Ridge & MSE evaluation."""

    m: int
    gram: np.ndarray | None  # (p+1, p+1) = [X, 1]^T [X, 1]
    xty: np.ndarray | None  # (p+1,) = [X, 1]^T y
    yty: float  # scalar = y^T y


def _compute_gram_stats(
    data_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
) -> list[_StationGramStats]:
    stats: list[_StationGramStats] = []
    for station in stations:
        X_i, y_i = data_by_station[station]
        m_i = len(X_i)
        if m_i == 0:
            stats.append(_StationGramStats(m=0, gram=None, xty=None, yty=0.0))
        else:
            X_1 = np.hstack((X_i, np.ones((m_i, 1), dtype=np.float64)))
            stats.append(
                _StationGramStats(
                    m=m_i,
                    gram=X_1.T @ X_1,
                    xty=X_1.T @ y_i,
                    yty=float(y_i @ y_i),
                )
            )
    return stats


def _eval_from_gram(
    W: np.ndarray,
    b: np.ndarray,
    gram_stats: list[_StationGramStats],
) -> tuple[float, float, float]:
    """Return (macro_mse, pooled_mse, sum_station_mse) in O(N * p^2) using Gram stats."""
    station_mses: list[float] = []
    total_sse = 0.0
    total_samples = 0

    for i, st in enumerate(gram_stats):
        if st.m == 0 or st.gram is None or st.xty is None:
            continue
        theta = np.empty(W.shape[1] + 1, dtype=np.float64)
        theta[:-1] = W[i]
        theta[-1] = b[i]
        sse = max(0.0, float(theta @ (st.gram @ theta) - 2.0 * (st.xty @ theta) + st.yty))
        station_mses.append(sse / st.m)
        total_sse += sse
        total_samples += st.m

    if not station_mses:
        return float("nan"), float("nan"), 0.0
    sum_mse = float(np.sum(station_mses))
    return sum_mse / len(station_mses), total_sse / total_samples, sum_mse


def _make_zero_model(n_features: int) -> LinearRegression:
    """Create a fitted LinearRegression stub with zero weights and zero intercept."""
    model = LinearRegression()
    model.coef_ = np.zeros(n_features, dtype=np.float64)
    model.intercept_ = 0.0
    model.n_features_in_ = n_features
    return model


def train_local_models(
    train_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    variance_tol: float = 1e-10,
) -> dict[int, LinearRegression]:
    """Train an independent minimum-norm OLS LinearRegression model for each station.

    Features that are constant within a station (e.g., sensors absent at that station
    and imputed to a constant value) have zero variance and are collinear with the
    intercept. Fitting only on active (non-constant) features avoids IEEE-754
    floating-point noise causing ill-conditioned weights (~1e14) in unregularized OLS.
    """
    n_features = len(FEATURES)
    models: dict[int, LinearRegression] = {}
    for station in stations:
        X_train, y_train = train_by_station[station]
        if len(X_train) == 0:
            models[station] = _make_zero_model(n_features)
            continue

        active = np.std(X_train, axis=0) > variance_tol
        model = _make_zero_model(n_features)
        if not np.any(active):
            model.intercept_ = float(np.mean(y_train))
        else:
            sub_model = LinearRegression()
            sub_model.fit(X_train[:, active], y_train)
            model.coef_[active] = sub_model.coef_
            model.intercept_ = float(sub_model.intercept_)
        models[station] = model
    return models


def train_global_model(train_df: pd.DataFrame) -> LinearRegression:
    """Train a single global OLS LinearRegression model on all pooled training data."""
    X_train = train_df[FEATURES].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET].to_numpy(dtype=np.float64)
    if len(X_train) == 0:
        return _make_zero_model(len(FEATURES))
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_models(
    models: dict[int, LinearRegression],
    eval_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    target_std: float = 1.0,
) -> EvaluationMetrics:
    """Evaluate a per-station model dictionary with both macro-station and pooled metrics."""
    per_station_mse: dict[int, float] = {}
    total_sse = 0.0
    total_samples = 0

    for station in stations:
        model = models.get(station)
        X_eval, y_eval = eval_by_station[station]
        if model is None or len(X_eval) == 0:
            continue
        preds = model.predict(X_eval)
        mse = float(mean_squared_error(y_eval, preds))
        per_station_mse[station] = mse
        total_sse += mse * len(y_eval)
        total_samples += len(y_eval)

    if not per_station_mse:
        nan = float("nan")
        return EvaluationMetrics(nan, nan, nan, nan, nan, {})

    station_mses = np.fromiter(per_station_mse.values(), dtype=np.float64)
    macro_mse = float(np.mean(station_mses))
    pooled_mse = float(total_sse / total_samples)
    median_station_mse = float(np.median(station_mses))

    return EvaluationMetrics(
        macro_mse=macro_mse,
        pooled_mse=pooled_mse,
        macro_rmse_c=float(np.sqrt(macro_mse) * target_std),
        pooled_rmse_c=float(np.sqrt(pooled_mse) * target_std),
        median_station_mse=median_station_mse,
        per_station_mse=per_station_mse,
    )


def evaluate_global_model(
    global_model: LinearRegression,
    eval_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    target_std: float = 1.0,
) -> EvaluationMetrics:
    """Evaluate a global shared model using the exact same per-station and pooled evaluators."""
    shared_models = {station: global_model for station in stations}
    return evaluate_models(shared_models, eval_by_station, stations, target_std=target_std)


def compute_gtvmin_objective(
    models: dict[int, LinearRegression],
    train_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    A: np.ndarray,
    alpha: float,
) -> float:
    """Compute the exact global GTVMin objective:

    F(W) = sum_i L_i(w_i, b_i) + alpha * sum_{{i,j} in E} A_{i,j} * ||w_i - w_j||_2^2
    """
    local_loss_sum = 0.0
    W = np.vstack([models[s].coef_ for s in stations])

    for station in stations:
        X_i, y_i = train_by_station[station]
        if len(X_i) > 0:
            preds = models[station].predict(X_i)
            local_loss_sum += float(mean_squared_error(y_i, preds))

    degrees = A.sum(axis=1)
    laplacian = np.diag(degrees) - A
    tv_penalty = float(np.sum(W * (laplacian @ W)))
    return local_loss_sum + alpha * tv_penalty


def train_gtvmin_fl(
    train_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    val_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    A: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
    solver: SolverType = "normal_eq",
    verbose: bool = True,
) -> GTVMinResult:
    """Train per-station linear models via Graph Total Variation Minimization (GTVMin).

    Uses Gauss-Seidel Block Coordinate Descent solving, for each connected station i:

        min_{w, b}  (1 / m_i) ||X_i w + b*1 - y_i||_2^2 + alpha * d_i * ||w - w_bar_i||_2^2

    Two mathematically identical local solvers are supported:
    - ``normal_eq`` (default): precomputes the ``(p+1)x(p+1)`` Gram matrix ``X_i^T X_i``
      once per station and solves the exact ridge normal equations in O(p^3) per update.
    - ``augmentation``: constructs the augmented design matrix ``[X_i, 1; S*I, 0]`` and
      calls ``sklearn.linear_model.LinearRegression(fit_intercept=False).fit()``.
    """
    n_nodes = len(stations)
    if A.shape != (n_nodes, n_nodes):
        raise ValueError(f"Adjacency matrix shape {A.shape} does not match {n_nodes} stations.")
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}.")
    if solver not in ("normal_eq", "augmentation"):
        raise ValueError(f"Unknown solver: {solver!r}")

    n_features = len(FEATURES)
    models = train_local_models(train_by_station, stations)

    W = np.vstack([models[s].coef_ for s in stations]).astype(np.float64)
    b = np.array([float(models[s].intercept_) for s in stations], dtype=np.float64)
    degrees = A.sum(axis=1)
    laplacian = np.diag(degrees) - A

    train_stats = _compute_gram_stats(train_by_station, stations)
    val_stats = _compute_gram_stats(val_by_station, stations)

    # Pre-build augmented helpers only if augmentation solver requested
    X_with_ones: list[np.ndarray | None] = []
    y_list: list[np.ndarray] = []
    if solver == "augmentation":
        for station in stations:
            X_i, y_i = train_by_station[station]
            y_list.append(y_i)
            X_with_ones.append(np.hstack((X_i, np.ones((len(X_i), 1), dtype=np.float64))) if len(X_i) > 0 else None)

    eye_features = np.eye(n_features, dtype=np.float64)
    zero_intercept_col = np.zeros((n_features, 1), dtype=np.float64)
    penalty_mask = np.diag([1.0] * n_features + [0.0])

    init_train_mse, _, init_train_sum = _eval_from_gram(W, b, train_stats)
    init_val_mse, init_val_pooled, _ = _eval_from_gram(W, b, val_stats)
    init_obj = init_train_sum + alpha * float(np.sum(W * (laplacian @ W)))

    history: list[GTVMinIterationRecord] = [
        GTVMinIterationRecord(
            iteration=0,
            objective=init_obj,
            train_macro_mse=init_train_mse,
            val_macro_mse=init_val_mse,
            val_pooled_mse=init_val_pooled,
            max_weight_delta=float("inf"),
        )
    ]

    if verbose:
        logger.info(
            "Iter 0/%d | Obj: %.4f | Train MSE: %.4f | Val Macro MSE: %.4f",
            max_iter,
            init_obj,
            init_train_mse,
            init_val_mse,
        )

    converged = False
    completed_iters = 0

    for t in range(1, max_iter + 1):
        W_prev = W.copy()

        for i in range(n_nodes):
            st = train_stats[i]
            d_i = degrees[i]
            if st.m == 0 or d_i <= 0.0 or alpha == 0.0:
                continue

            w_bar = (A[i] @ W) / d_i
            lam = st.m * alpha * d_i

            if solver == "normal_eq":
                assert st.gram is not None and st.xty is not None
                H = st.gram + lam * penalty_mask
                rhs = st.xty.copy()
                rhs[:-1] += lam * w_bar
                try:
                    theta = np.linalg.solve(H, rhs)
                except np.linalg.LinAlgError:
                    theta, *_ = np.linalg.lstsq(H, rhs, rcond=None)
                W[i] = theta[:-1]
                b[i] = float(theta[-1])
            else:
                scale = np.sqrt(lam)
                penalty_block = np.hstack((scale * eye_features, zero_intercept_col))
                X_aug = np.vstack((X_with_ones[i], penalty_block))
                y_aug = np.concatenate((y_list[i], scale * w_bar))
                model_aug = LinearRegression(fit_intercept=False)
                model_aug.fit(X_aug, y_aug)
                W[i] = model_aug.coef_[:-1]
                b[i] = float(model_aug.coef_[-1])

        max_delta = float(np.max(np.abs(W - W_prev)))
        train_mse, _, train_sum = _eval_from_gram(W, b, train_stats)
        val_mse, val_pooled, _ = _eval_from_gram(W, b, val_stats)
        obj = train_sum + alpha * float(np.sum(W * (laplacian @ W)))

        history.append(
            GTVMinIterationRecord(
                iteration=t,
                objective=obj,
                train_macro_mse=train_mse,
                val_macro_mse=val_mse,
                val_pooled_mse=val_pooled,
                max_weight_delta=max_delta,
            )
        )
        completed_iters = t

        if verbose:
            logger.info(
                "Iter %d/%d | Obj: %.4f | Train MSE: %.4f | Val Macro MSE: %.4f | max_delta: %.6f",
                t,
                max_iter,
                obj,
                train_mse,
                val_mse,
                max_delta,
            )

        if max_delta < tol:
            converged = True
            if verbose:
                logger.info("Converged at iteration %d (max_weight_delta=%.2e < %.2e).", t, max_delta, tol)
            break

    # Sync final weights back to scikit-learn LinearRegression objects
    for i, station in enumerate(stations):
        models[station].coef_ = W[i].copy()
        models[station].intercept_ = float(b[i])

    return GTVMinResult(
        models=models,
        history=history,
        converged=converged,
        iterations=completed_iters,
    )


def run_alpha_sweep(
    train_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    val_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    test_by_station: dict[int, tuple[np.ndarray, np.ndarray]],
    stations: np.ndarray,
    A: np.ndarray,
    alphas: list[float],
    target_std: float = 1.0,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
    solver: SolverType = "normal_eq",
) -> tuple[list[dict[str, float | int | bool]], float, GTVMinResult]:
    """Sweep regularization parameter alpha and return results plus the validation-optimal run."""
    records: list[dict[str, float | int | bool]] = []
    best_alpha = alphas[0]
    best_val_mse = float("inf")
    best_result: GTVMinResult | None = None

    for alpha in alphas:
        res = train_gtvmin_fl(
            train_by_station=train_by_station,
            val_by_station=val_by_station,
            stations=stations,
            A=A,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
            solver=solver,
            verbose=False,
        )
        train_m = evaluate_models(res.models, train_by_station, stations, target_std=target_std)
        val_m = evaluate_models(res.models, val_by_station, stations, target_std=target_std)
        test_m = evaluate_models(res.models, test_by_station, stations, target_std=target_std)

        records.append(
            {
                "alpha": float(alpha),
                "iterations": res.iterations,
                "converged": res.converged,
                "train_macro_mse": train_m.macro_mse,
                "val_macro_mse": val_m.macro_mse,
                "test_macro_mse": test_m.macro_mse,
                "test_pooled_mse": test_m.pooled_mse,
                "test_median_mse": test_m.median_station_mse,
                "test_macro_rmse_c": test_m.macro_rmse_c,
                "test_pooled_rmse_c": test_m.pooled_rmse_c,
            }
        )

        if val_m.macro_mse < best_val_mse:
            best_val_mse = val_m.macro_mse
            best_alpha = alpha
            best_result = res

    assert best_result is not None
    return records, best_alpha, best_result
