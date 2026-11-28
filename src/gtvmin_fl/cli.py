"""Command-line interface for running GTVMin Federated Learning weather experiments."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from gtvmin_fl.config import (
    DEFAULT_ALPHA,
    DEFAULT_CUTOFF_KM,
    DEFAULT_EXP_SCALE_KM,
    DEFAULT_K_NEIGHBORS,
    DEFAULT_MAX_ITER,
    DEFAULT_SEED,
    DEFAULT_TOL,
)
from gtvmin_fl.data_loader import (
    group_station_arrays,
    load_and_preprocess_data,
    verify_station_alignment,
)
from gtvmin_fl.graph_utils import create_delaunay_graph, create_knn_graph, graph_summary
from gtvmin_fl.models import (
    EvaluationMetrics,
    evaluate_global_model,
    evaluate_models,
    run_alpha_sweep,
    train_global_model,
    train_gtvmin_fl,
    train_local_models,
)
from gtvmin_fl.visualization import (
    plot_alpha_sweep,
    plot_convergence,
    plot_model_comparison,
    plot_station_graphs,
)

DEFAULT_SWEEP_ALPHAS = [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0]


def _metrics_to_dict(m: EvaluationMetrics) -> dict[str, float]:
    return {
        "macro_mse": m.macro_mse,
        "pooled_mse": m.pooled_mse,
        "median_station_mse": m.median_station_mse,
        "macro_rmse_c": m.macro_rmse_c,
        "pooled_rmse_c": m.pooled_rmse_c,
    }


def _format_row(name: str, train_m: EvaluationMetrics, val_m: EvaluationMetrics, test_m: EvaluationMetrics) -> str:
    return (
        f"{name:<32} | "
        f"{train_m.macro_mse:8.4f} | {val_m.macro_mse:8.4f} | {test_m.macro_mse:8.4f} | "
        f"{test_m.pooled_mse:8.4f} | {test_m.median_station_mse:8.4f} | {test_m.macro_rmse_c:6.2f}°C"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gtvmin-fl",
        description="Spatial Regularization in Federated Learning (GTVMin) on FMI Weather Stations.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/data.csv"),
        help="Path to FMI weather observations CSV (long or wide format). Default: data/data.csv",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional path to cache/load the pivoted wide-format DataFrame (.pkl) for fast reruns.",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help=f"GTVMin regularization weight (default: {DEFAULT_ALPHA}).")
    parser.add_argument("--cutoff-km", type=float, default=DEFAULT_CUTOFF_KM, help=f"Linear cutoff radius in km for Delaunay graph (default: {DEFAULT_CUTOFF_KM}).")
    parser.add_argument("--exp-scale-km", type=float, default=DEFAULT_EXP_SCALE_KM, help=f"Length scale in km for exponential Delaunay graph (default: {DEFAULT_EXP_SCALE_KM}).")
    parser.add_argument("--k-neighbors", type=int, default=DEFAULT_K_NEIGHBORS, help=f"Number of nearest neighbors k (default: {DEFAULT_K_NEIGHBORS}).")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER, help=f"Max BCD iterations (default: {DEFAULT_MAX_ITER}).")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL, help=f"Max parameter delta convergence tolerance (default: {DEFAULT_TOL}).")
    parser.add_argument(
        "--solver",
        choices=("normal_eq", "augmentation"),
        default="normal_eq",
        help="Local GTVMin block solver: fast precomputed normal equations or explicit sklearn data augmentation (default: normal_eq).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED}).")
    parser.add_argument("--sweep", action="store_true", help="Run a hyperparameter sweep over alpha and select best per topology by validation MSE.")
    parser.add_argument("--plot-dir", type=Path, default=None, help="Directory to save publication-quality PNG figures.")
    parser.add_argument("--results-json", type=Path, default=None, help="Optional path to export structured experiment results as JSON.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose iteration logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s | %(message)s",
    )
    np.random.seed(args.seed)

    if not args.data_path.exists() and not (args.cache_path and args.cache_path.exists()):
        print(f"Error: Data file '{args.data_path}' not found.", file=sys.stderr)
        print("Download FMI weather data first using scripts/download_fmi_data.py.", file=sys.stderr)
        return 1

    print("=== 1. Data Loading & Leakage-Free Preprocessing ===")
    dataset = load_and_preprocess_data(args.data_path, cache_path=args.cache_path)
    verify_station_alignment(dataset.coords, dataset.stations)

    train_by_station = group_station_arrays(dataset.train_df, dataset.stations)
    val_by_station = group_station_arrays(dataset.val_df, dataset.stations)
    test_by_station = group_station_arrays(dataset.test_df, dataset.stations)

    print(
        f"Loaded {len(dataset.stations)} stations | "
        f"Train: {len(dataset.train_df):,} | Val: {len(dataset.val_df):,} | Test: {len(dataset.test_df):,}"
    )
    print(
        f"Target (Air temperature) train mean = {dataset.target_mean:.2f}°C, "
        f"std = {dataset.target_std:.2f}°C"
    )
    print(
        f"Chronological spans:\n"
        f"  Train: {dataset.train_df['timestamp'].min()} -> {dataset.train_df['timestamp'].max()}\n"
        f"  Val:   {dataset.val_df['timestamp'].min()} -> {dataset.val_df['timestamp'].max()}\n"
        f"  Test:  {dataset.test_df['timestamp'].min()} -> {dataset.test_df['timestamp'].max()}"
    )

    print("\n=== 2. Spatial Graph Construction ===")
    A_delaunay_cutoff = create_delaunay_graph(dataset.coords, weighting="linear_cutoff", cutoff_km=args.cutoff_km)
    A_delaunay_exp = create_delaunay_graph(dataset.coords, weighting="exponential", length_scale_km=args.exp_scale_km)
    A_knn = create_knn_graph(dataset.coords, k=args.k_neighbors, weighting="uniform")

    graphs = {
        f"Delaunay ({args.cutoff_km:.0f} km cutoff)": A_delaunay_cutoff,
        f"Delaunay (Exp. decay, σ={args.exp_scale_km:.0f} km)": A_delaunay_exp,
        f"k-NN (k={args.k_neighbors}, uniform)": A_knn,
    }
    graph_stats = {}
    for gname, A in graphs.items():
        stats = graph_summary(A)
        graph_stats[gname] = stats
        print(
            f"  {gname:<36} -> {stats['n_edges']:3d} edges | "
            f"avg deg {stats['avg_degree']:.2f} | isolated {stats['isolated_nodes']} | "
            f"components {stats['connected_components']}"
        )

    print("\n=== 3. Baselines (Local-Only & Global Shared) ===")
    local_models = train_local_models(train_by_station, dataset.stations)
    local_train = evaluate_models(local_models, train_by_station, dataset.stations, dataset.target_std)
    local_val = evaluate_models(local_models, val_by_station, dataset.stations, dataset.target_std)
    local_test = evaluate_models(local_models, test_by_station, dataset.stations, dataset.target_std)

    global_model = train_global_model(dataset.train_df)
    global_train = evaluate_global_model(global_model, train_by_station, dataset.stations, dataset.target_std)
    global_val = evaluate_global_model(global_model, val_by_station, dataset.stations, dataset.target_std)
    global_test = evaluate_global_model(global_model, test_by_station, dataset.stations, dataset.target_std)

    print("\n=== 4. GTVMin Federated Learning ===")
    fl_configs = [
        ("FL Delaunay (60 km cutoff)", A_delaunay_cutoff),
        ("FL Delaunay (Exp. decay)", A_delaunay_exp),
        ("FL k-NN (k=3, uniform)", A_knn),
    ]

    sweep_records: dict[str, list[dict[str, float | int | bool]]] = {}
    fl_results = {}
    fl_evals: dict[str, tuple[EvaluationMetrics, EvaluationMetrics, EvaluationMetrics]] = {}
    selected_alphas: dict[str, float] = {}

    for name, A in fl_configs:
        if args.sweep:
            records, best_alpha, res = run_alpha_sweep(
                train_by_station=train_by_station,
                val_by_station=val_by_station,
                test_by_station=test_by_station,
                stations=dataset.stations,
                A=A,
                alphas=DEFAULT_SWEEP_ALPHAS,
                target_std=dataset.target_std,
                max_iter=args.max_iter,
                tol=args.tol,
                solver=args.solver,
            )
            sweep_records[name] = records
            selected_alphas[name] = best_alpha
            print(f"  {name:<30} -> best alpha={best_alpha:g} (converged={res.converged} in {res.iterations} iters)")
        else:
            res = train_gtvmin_fl(
                train_by_station=train_by_station,
                val_by_station=val_by_station,
                stations=dataset.stations,
                A=A,
                alpha=args.alpha,
                max_iter=args.max_iter,
                tol=args.tol,
                solver=args.solver,
                verbose=args.verbose,
            )
            selected_alphas[name] = args.alpha
            print(f"  {name:<30} -> alpha={args.alpha:g} (converged={res.converged} in {res.iterations} iters)")

        fl_results[name] = res
        fl_evals[name] = (
            evaluate_models(res.models, train_by_station, dataset.stations, dataset.target_std),
            evaluate_models(res.models, val_by_station, dataset.stations, dataset.target_std),
            evaluate_models(res.models, test_by_station, dataset.stations, dataset.target_std),
        )

    all_evals = {
        "Local-only Baseline": (local_train, local_val, local_test),
        "Global Shared Model": (global_train, global_val, global_test),
        **fl_evals,
    }

    print("\n=== 5. Summary of Results (Standardized MSE & Physical °C RMSE) ===")
    header = (
        f"{'System':<32} | {'TrainMSE':>8} | {'Val MSE':>8} | {'Test MSE':>8} | "
        f"{'Pooled':>8} | {'Med.MSE':>8} | {'TestRMSE':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, (tr, va, te) in all_evals.items():
        print(_format_row(name, tr, va, te))

    # Diagnostic breakdown of connected vs isolated stations for 60 km cutoff Delaunay
    cutoff_degrees = (A_delaunay_cutoff > 0).sum(axis=1)
    isolated_ids = dataset.stations[cutoff_degrees == 0]
    connected_ids = dataset.stations[cutoff_degrees > 0]
    cutoff_test_per_station = fl_evals["FL Delaunay (60 km cutoff)"][2].per_station_mse
    iso_mses = [cutoff_test_per_station[s] for s in isolated_ids if s in cutoff_test_per_station]
    conn_mses = [cutoff_test_per_station[s] for s in connected_ids if s in cutoff_test_per_station]
    if iso_mses:
        print(
            f"\nDelaunay 60 km cutoff diagnostic: "
            f"{len(connected_ids)} connected stations mean Test MSE = {np.mean(conn_mses):.4f} vs. "
            f"{len(isolated_ids)} isolated stations mean Test MSE = {np.mean(iso_mses):.4f}"
        )

    if args.plot_dir is not None:
        print(f"\n=== 6. Saving Visualizations to {args.plot_dir} ===")
        p1 = plot_station_graphs(dataset.coords, graphs, args.plot_dir / "station_graphs.png")
        p2 = plot_convergence(fl_results, args.plot_dir / "convergence.png")
        p3 = plot_model_comparison(all_evals, args.plot_dir / "model_comparison.png")
        print(f"  Saved {p1}, {p2}, {p3}")
        if sweep_records:
            p4 = plot_alpha_sweep(
                sweep_records,
                local_val.macro_mse,
                local_test.macro_mse,
                global_val.macro_mse,
                global_test.macro_mse,
                args.plot_dir / "alpha_sweep.png",
            )
            print(f"  Saved {p4}")

    if args.results_json is not None:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": {
                "n_stations": int(len(dataset.stations)),
                "train_rows": int(len(dataset.train_df)),
                "val_rows": int(len(dataset.val_df)),
                "test_rows": int(len(dataset.test_df)),
                "target_mean_c": dataset.target_mean,
                "target_std_c": dataset.target_std,
                "train_range": [str(dataset.train_df["timestamp"].min()), str(dataset.train_df["timestamp"].max())],
                "val_range": [str(dataset.val_df["timestamp"].min()), str(dataset.val_df["timestamp"].max())],
                "test_range": [str(dataset.test_df["timestamp"].min()), str(dataset.test_df["timestamp"].max())],
            },
            "graphs": graph_stats,
            "selected_alphas": selected_alphas,
            "models": {
                name: {
                    "train": _metrics_to_dict(tr),
                    "val": _metrics_to_dict(va),
                    "test": _metrics_to_dict(te),
                }
                for name, (tr, va, te) in all_evals.items()
            },
            "delaunay_cutoff_diagnostic": {
                "connected_count": int(len(connected_ids)),
                "isolated_count": int(len(isolated_ids)),
                "connected_test_mse": float(np.mean(conn_mses)) if conn_mses else None,
                "isolated_test_mse": float(np.mean(iso_mses)) if iso_mses else None,
            },
            "sweeps": sweep_records,
        }
        args.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Exported JSON summary to {args.results_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
