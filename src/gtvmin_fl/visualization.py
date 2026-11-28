"""Publication-quality visualization utilities for GTVMin Federated Learning experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from gtvmin_fl.graph_utils import graph_summary
from gtvmin_fl.models import EvaluationMetrics, GTVMinResult

# Clean, colorblind-friendly palette (Okabe-Ito inspired)
PALETTE = {
    "local": "#D55E00",
    "global": "#4D4D4D",
    "delaunay_cutoff": "#0072B2",
    "delaunay_exp": "#009E73",
    "knn": "#CC79A7",
    "isolated": "#E63946",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#E5E5E5",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def plot_station_graphs(
    coords: pd.DataFrame,
    graphs: Mapping[str, np.ndarray],
    out_path: str | Path,
) -> Path:
    """Plot geographic topologies of the 203 FMI weather stations side by side."""
    _apply_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_panels = len(graphs)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 7.0), sharex=True, sharey=True)
    if n_panels == 1:
        axes = [axes]

    lons = coords["longitude"].to_numpy()
    lats = coords["latitude"].to_numpy()
    # Approximate cos(lat) aspect ratio for Finland (~64 deg N)
    aspect = 1.0 / np.cos(np.radians(np.mean(lats)))

    for ax, (title, A) in zip(axes, graphs.items()):
        summary = graph_summary(A)
        rows, cols = np.where(np.triu(A, k=1) > 0)
        weights = A[rows, cols]

        if len(weights) > 0:
            w_min, w_max = float(weights.min()), float(weights.max())
            segments = np.stack(
                [
                    np.column_stack([lons[rows], lats[rows]]),
                    np.column_stack([lons[cols], lats[cols]]),
                ],
                axis=1,
            )
            if w_max == w_min:
                edge_colors = "#3B82A6"
                edge_widths = 1.15
            else:
                norm_w = (weights - w_min) / (w_max - w_min)
                edge_colors = plt.cm.viridis(0.15 + 0.72 * norm_w)
                edge_widths = 0.65 + 1.5 * norm_w
            lc = LineCollection(
                segments,
                colors=edge_colors,
                linewidths=edge_widths,
                alpha=0.78,
                zorder=1,
            )
            ax.add_collection(lc)

        degrees = (A > 0).sum(axis=1)
        connected = degrees > 0
        isolated = ~connected

        ax.scatter(
            lons[connected],
            lats[connected],
            s=18,
            color="#1D3557",
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
            label=f"Connected ({int(connected.sum())})",
        )
        if np.any(isolated):
            ax.scatter(
                lons[isolated],
                lats[isolated],
                s=46,
                marker="D",
                color=PALETTE["isolated"],
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
                label=f"Isolated ({int(isolated.sum())})",
            )

        ax.set_title(
            f"{title}\n"
            f"Edges: {summary['n_edges']} | Avg Deg: {summary['avg_degree']:.1f} | "
            f"Isolated: {summary['isolated_nodes']}",
            pad=10,
        )
        ax.set_xlabel("Longitude (°E)")
        ax.set_aspect(aspect)
        ax.legend(loc="lower right", fontsize=8.8)

    axes[0].set_ylabel("Latitude (°N)")
    fig.suptitle("FMI Weather Station Spatial Graph Topologies (203 Stations across Finland)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_alpha_sweep(
    sweeps: Mapping[str, list[dict[str, float | int | bool]]],
    local_val_mse: float,
    local_test_mse: float,
    global_val_mse: float,
    global_test_mse: float,
    out_path: str | Path,
) -> Path:
    """Plot Validation and Test Macro MSE across regularization parameter alpha."""
    _apply_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_val, ax_test) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharex=True)

    style_map = {
        "FL Delaunay (60 km cutoff)": (PALETTE["delaunay_cutoff"], "o", "-"),
        "FL Delaunay (Exp. decay)": (PALETTE["delaunay_exp"], "s", "-"),
        "FL k-NN (k=3, uniform)": (PALETTE["knn"], "^", "-"),
    }

    for name, records in sweeps.items():
        alphas = [r["alpha"] for r in records]
        val_mses = [r["val_macro_mse"] for r in records]
        test_mses = [r["test_macro_mse"] for r in records]
        color, marker, ls = style_map.get(name, ("#333333", "o", "-"))

        ax_val.plot(alphas, val_mses, marker=marker, linestyle=ls, color=color, linewidth=2.0, markersize=6, label=name)
        ax_test.plot(alphas, test_mses, marker=marker, linestyle=ls, color=color, linewidth=2.0, markersize=6, label=name)

    ax_val.axhline(local_val_mse, color=PALETTE["local"], linestyle=":", linewidth=1.8, label=f"Local-only Baseline ({local_val_mse:.2f})")
    ax_val.axhline(global_val_mse, color=PALETTE["global"], linestyle="--", linewidth=1.8, label=f"Global Shared Model ({global_val_mse:.2f})")

    ax_test.axhline(local_test_mse, color=PALETTE["local"], linestyle=":", linewidth=1.8, label=f"Local-only Baseline ({local_test_mse:.2f})")
    ax_test.axhline(global_test_mse, color=PALETTE["global"], linestyle="--", linewidth=1.8, label=f"Global Shared Model ({global_test_mse:.2f})")

    for ax, split_label in ((ax_val, "Validation"), (ax_test, "Test")):
        ax.set_xscale("log")
        ax.set_xlabel(r"Spatial Regularization Strength $\alpha$ (log scale)")
        ax.set_ylabel(f"{split_label} Macro MSE (standardized)")
        ax.set_title(f"{split_label} Performance vs. Regularization Strength")
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("GTVMin Hyperparameter Sweep Across Graph Topologies", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_convergence(
    fl_results: Mapping[str, GTVMinResult],
    out_path: str | Path,
) -> Path:
    """Plot monotonic GTVMin objective convergence and validation MSE trajectories."""
    _apply_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_obj, ax_val) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    style_map = {
        "FL Delaunay (60 km cutoff)": (PALETTE["delaunay_cutoff"], "o"),
        "FL Delaunay (Exp. decay)": (PALETTE["delaunay_exp"], "s"),
        "FL k-NN (k=3, uniform)": (PALETTE["knn"], "^"),
    }

    for name, res in fl_results.items():
        # Show the first 50 iterations where the consensus dynamics occur
        hist = [h for h in res.history if h.iteration <= 50]
        iters = [h.iteration for h in hist]
        objs = [h.objective for h in hist]
        vals = [h.val_macro_mse for h in hist]
        color, marker = style_map.get(name, ("#333333", "o"))
        markevery = max(1, len(iters) // 10)

        norm_objs = [o / objs[0] if objs[0] > 0 else o for o in objs]
        ax_obj.plot(
            iters,
            norm_objs,
            marker=marker,
            markevery=markevery,
            markersize=5.5,
            linewidth=2.1,
            color=color,
            label=name,
        )
        ax_val.plot(
            iters,
            vals,
            marker=marker,
            markevery=markevery,
            markersize=5.5,
            linewidth=2.1,
            color=color,
            label=name,
        )

    ax_obj.set_yscale("log")
    ax_obj.set_xlabel("Block Coordinate Descent Iteration")
    ax_obj.set_ylabel(r"Normalized Global Objective $F(W^{(t)}) / F(W^{(0)})$ (log)")
    ax_obj.set_title("Monotonic Global Objective Convergence")
    ax_obj.legend(fontsize=8.8)

    ax_val.set_xlabel("Block Coordinate Descent Iteration")
    ax_val.set_ylabel("Validation Macro MSE (standardized)")
    ax_val.set_title("Validation Error Reduction During Consensus")
    ax_val.legend(fontsize=8.8)

    fig.suptitle("Gauss-Seidel Block Coordinate Descent Convergence Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    model_metrics: Mapping[str, tuple[EvaluationMetrics, EvaluationMetrics, EvaluationMetrics]],
    out_path: str | Path,
) -> Path:
    """Plot summary MSE comparison and per-station Test MSE distributions."""
    _apply_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    names = list(model_metrics.keys())
    train_mses = [model_metrics[n][0].macro_mse for n in names]
    val_mses = [model_metrics[n][1].macro_mse for n in names]
    test_mses = [model_metrics[n][2].macro_mse for n in names]
    test_rmses_c = [model_metrics[n][2].macro_rmse_c for n in names]

    fig, (ax_bar, ax_box) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(names))
    width = 0.25
    b1 = ax_bar.bar(x - width, train_mses, width, label="Train MSE", color="#8ECAE6")
    b2 = ax_bar.bar(x, val_mses, width, label="Val MSE", color="#219EBC")
    b3 = ax_bar.bar(x + width, test_mses, width, label="Test MSE", color="#023047")

    for rect, rmse_c in zip(b3, test_rmses_c):
        h = rect.get_height()
        ax_bar.annotate(
            f"{h:.2f}\n({rmse_c:.1f}°C)",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#023047",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, rotation=16, ha="right", fontsize=9.2)
    ax_bar.set_ylabel("Macro-Averaged Station MSE (standardized)")
    ax_bar.set_title("Train / Validation / Test MSE & Test RMSE (°C)")
    ax_bar.set_ylim(0, max(test_mses) * 1.22)
    ax_bar.legend(loc="upper right")

    # Right panel: Per-station Test MSE distribution (log scale)
    station_dists = [list(model_metrics[n][2].per_station_mse.values()) for n in names]
    bp = ax_box.boxplot(
        station_dists,
        tick_labels=names,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": "#666666", "markeredgecolor": "none"},
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    box_colors = ["#F4A261", "#A8DADC", "#457B9D", "#2A9D8F", "#B5838D"]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax_box.set_yscale("log")
    ax_box.set_ylim(0.05, 500.0)
    ax_box.set_xticklabels(names, rotation=16, ha="right", fontsize=9.2)
    ax_box.set_ylabel("Per-Station Test MSE (log scale)")
    ax_box.set_title("Per-Station Generalization Error Distribution (203 Stations)")

    fig.suptitle("End-to-End Evaluation: Baselines vs. GTVMin Federated Learning", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
